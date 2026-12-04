"""
pcm_drift_aihwkit.py -- a port of AIHWKit's PCMLikeNoiseModel (N7b drift
anchor; Buechel et al. 2025 ref. [73]).

Source ported: aihwkit 1.1.0 (PyPI sdist aihwkit-1.1.0.tar.gz, sha256
10315a8bfde7e35772a3ae0082fc0340f69b8ab61854dee7b81b1f0e82da0544),
files src/aihwkit/inference/noise/{base,pcm}.py,
src/aihwkit/inference/converter/conductance.py (SinglePairConductanceConverter)
and src/aihwkit/inference/compensation/drift.py (GlobalDriftCompensation).
aihwkit-lightning (our .venv_aihwkl) does NOT contain this model -- it has
training-time weight noise only -- so the reference is the full aihwkit's
pure-Python source, run unmodified in .venv_aihwkl to make the fixture of
gate test_pcm_drift_aihwkit.py.

What the model does (Nandakumar et al. ICECS 2019 fit), per weight tile W:

  conductance mapping (single pair):  s = (g_max - g_min) / max|W|,
      G+ = clamp(W s, 0, g_max) + g_min,  G- = clamp(-W s, 0, g_max) + g_min
  programming (once, per device of the pair, in the order G+, then G-):
      sigma_p(G) = [c0 + c1 (G/g_max) + c2 (G/g_max)^2] * g_max / g_ref
      G_p = max(G + prog_noise_scale * sigma_p * z, 0)
      nu  = |mu_nu(G) + sigma_nu(G) z'| * drift_scale     (drawn right
            after G's programming noise: z(G+), z'(G+), z(G-), z'(G-))
      mu_nu = clamp(-0.0155 ln(G/g_max) + 0.0244, 0.049, 0.1)
      sigma_nu = clamp(-0.0125 ln(G/g_max) - 0.0059, 0.008, 0.045)
  back to weights: W_p = ((G+_p - g_min) - (G-_p - g_min)) / s
  at inference time t (seconds after programming):  the PROGRAMMED
      weights are mapped to conductances AGAIN (new s from max|W_p|, so the
      pair is re-split from the net weight, not the noisy device values),
      then per device (G+ then G-):
      G_d = G (t+t0)/t0)^(-nu)                    if t > 0
      q_s = clamp(0.0088 / clamp((|G|/g_max)^0.65, min 1e-3), max 0.2)
      G_t = max(G_d + |G_d| read_noise_scale q_s sqrt(ln((t+t0+t_read)/(2 t_read))) z'', 0)
      (the 1/f term is applied at t = 0 as well)
  global drift compensation (ideal readout with the identity):
      alpha = max(mean|W_p|, 1e-4) / max(mean|W_t|, 1e-4)

Every random draw is a standard normal of the conductance's shape, in the
order above; given the same generator state the port reproduces the
reference bit for bit in float32 on CPU (gate test_pcm_drift_aihwkit.py).

Deliberate differences from upstream (none changes a result the upstream
code can produce):
  * an explicit torch.Generator may be passed (None = the global RNG, which
    is what upstream's randn_like uses);
  * `prog_coeff_g_max_reference` given explicitly is stored (upstream never
    assigns it in that case and raises AttributeError at programming);
  * the functions work on one tensor = one tile; the caller tiles.
Upstream quirk kept: apply_noise(W, t=0) raises ValueError (its loop skips
t <= 0 and the converter then receives no conductances).

NOT WIRED into noisy_linear.py / primitives.py (see paper/pretag_status.md
for what the wiring needs).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

_ZERO_CLIP = 1e-7
DEFAULT_PROG_COEFF = (0.26348, 1.9650, -1.1731)
DEFAULT_PROG_COEFF_G_REF = 25.0

# Table 17 of Buechel et al. (1 min, 1 h, 1 d, 1 month, 1 year), seconds.
# "1 month" as 30 days and "1 year" as 365 days -- to be confirmed against
# their script before the anchor run.
TABLE17_T_INFERENCE = {"1m": 60.0, "1h": 3600.0, "1d": 86400.0,
                       "1mo": 30 * 86400.0, "1y": 365 * 86400.0}


def _randn_like(x: torch.Tensor, gen: Optional[torch.Generator]) -> torch.Tensor:
    if gen is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, generator=gen, dtype=x.dtype, device=x.device)


class PCMLikeNoise:
    """aihwkit.inference.noise.pcm.PCMLikeNoiseModel with the default
    SinglePairConductanceConverter(g_max, g_min)."""

    def __init__(self, prog_coeff: Optional[Sequence[float]] = None,
                 g_max: Optional[float] = None, g_min: Optional[float] = None,
                 t_read: float = 250.0e-9, t_0: float = 20.0,
                 prog_noise_scale: float = 1.0, read_noise_scale: float = 1.0,
                 drift_scale: float = 1.0,
                 prog_coeff_g_max_reference: Optional[float] = None):
        self.g_max = 25.0 if g_max is None else float(g_max)
        self.g_min = 0.0 if g_min is None else float(g_min)
        if self.g_max < 0.0 or self.g_min < 0.0:
            raise ValueError("g_max and g_min must be positive")
        if self.g_min >= self.g_max:
            raise ValueError("g_min should be smaller than g_max")
        if prog_coeff is None:
            self.prog_coeff = list(DEFAULT_PROG_COEFF)
            self.prog_coeff_g_max_reference = DEFAULT_PROG_COEFF_G_REF
        else:
            self.prog_coeff = list(prog_coeff)
            self.prog_coeff_g_max_reference = (
                self.g_max if prog_coeff_g_max_reference is None
                else float(prog_coeff_g_max_reference))
        self.t_0 = t_0
        self.t_read = t_read
        self.prog_noise_scale = prog_noise_scale
        self.read_noise_scale = read_noise_scale
        self.drift_scale = drift_scale

    # ---- SinglePairConductanceConverter ---------------------------------
    @torch.no_grad()
    def to_conductances(self, weights: torch.Tensor
                        ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        abs_max = torch.abs(weights).max()
        scale_ratio = (self.g_max - self.g_min) / abs_max.clamp(min=_ZERO_CLIP)
        scaled = weights * scale_ratio
        return ([scaled.clamp(min=0.0, max=self.g_max) + self.g_min,
                 (-scaled).clamp(min=0.0, max=self.g_max) + self.g_min],
                scale_ratio)

    @torch.no_grad()
    def to_weights(self, conductances: List[torch.Tensor],
                   scale_ratio: torch.Tensor) -> torch.Tensor:
        if len(conductances) != 2:
            raise ValueError("conductances must contain exactly two elements")
        return ((conductances[0] - self.g_min)
                - (conductances[1] - self.g_min)) / scale_ratio

    # ---- per-conductance laws -------------------------------------------
    @torch.no_grad()
    def programming_noise_g(self, g_target: torch.Tensor,
                            gen: Optional[torch.Generator] = None) -> torch.Tensor:
        mat = 1
        sig_prog = self.prog_coeff[0]
        for coeff in self.prog_coeff[1:]:
            mat *= g_target / self.g_max
            sig_prog += mat * coeff
        sig_prog *= self.g_max / self.prog_coeff_g_max_reference
        g_prog = g_target + self.prog_noise_scale * sig_prog * _randn_like(g_target, gen)
        g_prog.clamp_(min=0.0)
        return g_prog

    @torch.no_grad()
    def drift_coefficients(self, g_target: torch.Tensor,
                           gen: Optional[torch.Generator] = None) -> torch.Tensor:
        g_relative = torch.clamp(torch.abs(g_target / self.g_max), min=_ZERO_CLIP)
        mu_drift = (-0.0155 * torch.log(g_relative) + 0.0244).clamp(min=0.049, max=0.1)
        sig_drift = (-0.0125 * torch.log(g_relative) - 0.0059).clamp(min=0.008, max=0.045)
        nu_drift = torch.abs(mu_drift + sig_drift * _randn_like(g_relative, gen)).clamp(min=0.0)
        return nu_drift * self.drift_scale

    @torch.no_grad()
    def drift_noise_g(self, g_prog: torch.Tensor, nu: torch.Tensor,
                      t_inference: float,
                      gen: Optional[torch.Generator] = None) -> torch.Tensor:
        t = t_inference + self.t_0
        if t > self.t_0:
            g_drift = g_prog * ((t / self.t_0) ** (-nu))
        else:
            g_drift = g_prog
        if t > 0:
            q_s = (0.0088 / ((torch.abs(g_prog) / self.g_max) ** 0.65)
                   .clamp(min=1e-3)).clamp(max=0.2)
            # numpy float64 scalar, as upstream (numpy.sqrt(numpy.log(.)))
            sig_noise = q_s * np.sqrt(np.log((t + self.t_read) / (2 * self.t_read)))
            g_final = g_drift + torch.abs(g_drift) * self.read_noise_scale \
                * sig_noise * _randn_like(g_prog, gen)
        else:
            g_final = g_prog
        return g_final.clamp(min=0.0)

    # ---- weight-level API (BaseNoiseModel) ------------------------------
    @torch.no_grad()
    def program(self, weights: torch.Tensor,
                gen: Optional[torch.Generator] = None
                ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """apply_programming_noise: (programmed weights, [nu+, nu-])."""
        gs, sr = self.to_conductances(weights)
        noisy, nus = [], []
        for g in gs:
            noisy.append(self.programming_noise_g(g, gen))
            nus.append(self.drift_coefficients(g, gen))
        return self.to_weights(noisy, sr), nus

    @torch.no_grad()
    def drift(self, programmed: torch.Tensor, nus: List[torch.Tensor],
              t_inference: float,
              gen: Optional[torch.Generator] = None) -> torch.Tensor:
        """apply_drift_noise on the programmed weights (re-mapped)."""
        gs, sr = self.to_conductances(programmed)
        out = [self.drift_noise_g(g, nu, t_inference, gen)
               for g, nu in zip(gs, nus)]
        return self.to_weights(out, sr)

    @torch.no_grad()
    def apply_noise(self, weights: torch.Tensor, t_inference: float,
                    gen: Optional[torch.Generator] = None) -> torch.Tensor:
        """One-shot program + drift (BaseNoiseModel.apply_noise): draws
        z(G+), z'(G+), z''(G+), then the same for G-."""
        gs, sr = self.to_conductances(weights)
        out = []
        for g in gs:
            g_prog = self.programming_noise_g(g, gen)
            if t_inference > 0:
                nu = self.drift_coefficients(g, gen)
                out.append(self.drift_noise_g(g_prog, nu, t_inference, gen))
        return self.to_weights(out, sr)


@torch.no_grad()
def global_drift_alpha(programmed: torch.Tensor, drifted: torch.Tensor) -> torch.Tensor:
    """GlobalDriftCompensation with an ideal read-out (identity inputs, no
    periphery): alpha = readout(programmed) / readout(drifted), readout =
    max(mean|W^T|, 1e-4).  In aihwkit the read-out passes the tile's
    forward (its periphery); with an ideal forward this is exact."""
    ref = torch.clamp(torch.abs(programmed).mean(), min=0.0001)
    cur = torch.clamp(torch.abs(drifted).mean(), min=0.0001)
    return ref / cur


def age_label_seconds(label: str) -> float:
    return TABLE17_T_INFERENCE[label]


__all__ = ["PCMLikeNoise", "global_drift_alpha", "TABLE17_T_INFERENCE",
           "age_label_seconds"]
