"""
primitives.py -- the five noise primitives of MAS Doc 2, §2.0-2.5.

This module is a direct transcription of Doc 2.  Where Doc 2 gives a
formula, the formula appears here with the same symbols, and the docstring
quotes the clause it implements.  That is deliberate: the manual (§0.2)
forbids tuning the simulator to obtain a desired result, and the cheapest
defence is that every constant here is traceable to a line of the spec
rather than to someone's judgement.

The one thing worth reading before the code
───────────────────────────────────────────
All sigmas are relative to the TILE RMS, R_p (Doc 2 §2.0):

    R_p = sqrt( mean_ij (B_p,ij)^2 )

not to per-weight magnitude.  Doc 2 is explicit about why: write-verify
targets absolute conductance precision, so additive-RMS is the physical
error geometry, and per-weight-relative error "explodes for small weights".
Getting this wrong does not produce an obviously broken simulator -- it
produces one that is quietly wrong in a weight-magnitude-dependent way, so
it is asserted in gate G2 rather than trusted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

# Doc 2 §2.0: "W is partitioned into tiles B_p of size 256x256
# (ablation: 512)."
DEFAULT_TILE = 256

# Doc 2 §2.2 / §2.6: "t0 = 10 s post-programming".
DEFAULT_T0_S = 10.0

# Chip ages swept for drift presets (manual §2.4).
AGE_SECONDS = {
    "fresh": 10.0,            # t0 itself
    # Added 2026-09-29 for the AIHWKit drift anchor (Buechel et al. Table 17,
    # "t = 1min"); no study preset uses it, and no existing run_id changes.
    "1min": 60.0,
    "1h": 3600.0,
    "1day": 86400.0,
    "1month": 2592000.0,      # 30 days
    "1year": 31536000.0,      # 365 days
}


# =====================================================================
# §2.0 Tiling and the weight -> conductance mapping
# =====================================================================

def tile_rms(W: torch.Tensor, tile: int = DEFAULT_TILE) -> torch.Tensor:
    """
    R_p per tile, broadcast back to W's shape.

    Doc 2 §2.0:  R_p = sqrt( mean_ij (B_p,ij)^2 ),  all sigma relative to it.

    Returned expanded rather than as a [n_tiles] vector so every primitive
    can write `sigma * R * eps` without re-deriving the tile layout.  Edge
    tiles are partial when the layer is not a multiple of the tile size;
    each is normalised by its own element count, which is what "mean over
    the tile" means for a partial tile.
    """
    m, n = W.shape
    out = torch.empty_like(W)
    for i0 in range(0, m, tile):
        i1 = min(i0 + tile, m)
        for j0 in range(0, n, tile):
            j1 = min(j0 + tile, n)
            block = W[i0:i1, j0:j1]
            r = block.pow(2).mean().clamp(min=1e-12).sqrt()
            out[i0:i1, j0:j1] = r
    return out


def tile_max(W: torch.Tensor, tile: int = DEFAULT_TILE) -> torch.Tensor:
    """
    Per-tile max|B_p,ij|, broadcast back to W's shape.

    Doc 2 §2.0 defines the per-tile range fit as

        alpha_p = 2 * G_max / max_ij |B_p,ij|

    so the quantizer's full scale is the tile's own MAXIMUM, not a
    multiple of its RMS.  On Gaussian test matrices the two are
    interchangeable (max ~ 4 sigma), which is why a fixed 4*R_p passes
    every synthetic gate.  On real LLM weights they are not: attention
    projections are heavy-tailed (kurtosis ~32, max/RMS ~43 measured on
    SmolLM2 layer 0), so a 4*R_p full scale CLIPS the outliers and puts
    8-bit quantization error at 24% instead of 4.7%.

    Those outliers are the weights that matter most, so clipping them
    does not merely add error -- it removes exactly the structure the
    model relies on, and every preset would have inherited the damage.
    """
    m, n = W.shape
    out = torch.empty_like(W)
    for i0 in range(0, m, tile):
        i1 = min(i0 + tile, m)
        for j0 in range(0, n, tile):
            j1 = min(j0 + tile, n)
            block = W[i0:i1, j0:j1]
            out[i0:i1, j0:j1] = block.abs().max().clamp(min=1e-12)
    return out


def n_tiles(shape: tuple[int, int], tile: int = DEFAULT_TILE) -> tuple[int, int]:
    m, n = shape
    return (math.ceil(m / tile), math.ceil(n / tile))


def differential_pair_sigma(per_cell_sigma: float) -> float:
    """
    Doc 2 §2.0: "each effective weight is realized as a differential pair:
    w ∝ G+ − G−.  Because both cells carry independent programming error,
    per-effective-weight sigma = sqrt(2) x per-cell sigma -- always quote
    which one you mean."

    Doc 1 §1.1 quotes its table relative to tile RMS for the EFFECTIVE
    weight, and the manual §2.3 says the sqrt(2) is "already folded into
    the preset values in Doc 1".  So presets are used as-is and this
    helper exists for the ablation direction (going from a per-cell
    characterisation to an effective sigma), not for the default path.
    """
    return math.sqrt(2.0) * per_cell_sigma


# =====================================================================
# §2.4 P4 -- Quantization
# =====================================================================

def quantize_uniform(x: torch.Tensor, bits: int,
                     full_scale: torch.Tensor) -> torch.Tensor:
    """
    Uniform mid-tread quantizer over +/- full_scale (Doc 2 §2.4).

    Mid-tread means zero is a representable level, which matters because
    stuck-at-zero cells and pruned weights must survive quantization as
    exact zeros.
    """
    if bits is None or bits >= 32:
        return x
    levels = 2 ** (bits - 1)
    fs = (full_scale.clamp(min=1e-12) if torch.is_tensor(full_scale)
          else max(float(full_scale), 1e-12))
    step = fs / levels
    return torch.round(x / step).clamp(-levels, levels - 1) * step


def quantize_slice(W: torch.Tensor, b_cell: int, slices: int,
                   full_scale: torch.Tensor) -> torch.Tensor:
    """
    Bit-sliced weight quantization (Doc 2 §2.4).

    "Multi-bit effective weights via bit-slicing: W = sum_s 2^(-s) W_s,
    each slice on separate cells, each slice independently corrupted by
    P1/P2/P5, sums recombined digitally.  Default: 2-bit cells x 4 slices
    = 8-bit effective."

    This function returns the QUANTIZED weight only; the per-slice
    corruption lives in `program_chip`, which needs the slice
    decomposition to apply independent noise per slice.  Here the
    effective precision is b_cell * slices bits over a tile full-scale
    fixed at programming time.
    """
    eff_bits = b_cell * slices
    # Doc 2 §2.4 freezes FS at programming time; §2.0's alpha_p makes it
    # the per-tile max.  Passed in rather than recomputed so that the
    # frozen value is used everywhere (program_chip computes it once).
    return quantize_uniform(W, eff_bits, full_scale=full_scale)


def slice_decompose(W: torch.Tensor, b_cell: int, slices: int,
                    full_scale: torch.Tensor) -> list[torch.Tensor]:
    """
    Split W into `slices` bit-planes, most significant first (Doc 2 §2.4:
    W = sum_s 2^(-s) W_s, each slice on separate cells).

    The decomposition is on the INTEGER CODE, not on a residual: quantize
    once to the effective precision b_cell*slices, then split that integer
    into base-2^b_cell digits.  Each returned slice already carries its
    positional weight, so recombination is a plain sum and is EXACT --
    `sum(slices) == quantize_uniform(W, b_cell*slices)` bit for bit.

    The residual formulation (quantize, subtract, re-quantize the
    remainder) looks equivalent and is not: with only 2^(b_cell-1) levels
    per cell, each pass can barely refine the previous one, and four
    2-bit slices land at ~14% error instead of 8-bit's ~0.9%.  Every NVM
    preset in Doc 1 reaches 8-bit effective precision this way, so that
    error would have made ReRAM/PCM/FeFET far noisier than specified.
    """
    eff_bits = b_cell * slices
    levels = 2 ** (eff_bits - 1)
    fs = full_scale.clamp(min=1e-12)
    step = fs / levels
    code = torch.round(W / step).clamp(-levels, levels - 1)

    mag = code.abs().to(torch.int64)
    sign = torch.sign(code)
    base = 2 ** b_cell
    out: list[torch.Tensor] = []
    for s in range(slices):
        shift = b_cell * (slices - 1 - s)
        digit = (mag >> shift) % base
        weight = float(base ** (slices - 1 - s))
        out.append(sign * digit.to(W.dtype) * weight * step)
    return out


# =====================================================================
# Preset -> runtime parameters
# =====================================================================

@dataclass
class Preset:
    """A device preset, loaded from configs/presets/*.yaml."""
    preset_id: str
    sigma_prog: float
    sigma_read: float
    b_cell: int
    slices: int
    b_dac: int
    b_adc: int
    kappa: float
    rho_stuck: float
    drift_law: str = "none"           # none | power | log_decade
    # Programming-error law.  "tile_rms" (every preset before 2026-09-24):
    # additive N(0, (sigma_prog * R_p)^2).  "hermes_pcm": Buechel et al.
    # 2025's conductance-dependent HERMES PCM model (see hermes_pcm_noise);
    # sigma_prog is unused under it.
    prog_law: str = "tile_rms"
    nu_bar: float = 0.0
    sigma_nu: float = 0.0
    drift_r: float = 0.0              # log-decade fractional change
    t0_s: float = DEFAULT_T0_S
    sigma_read_growth: bool = False   # PCM sqrt(G0/G(t))
    default_cadence: Optional[int] = None
    default_age: str = "fresh"
    tile: int = DEFAULT_TILE
    # Crest factor max|W|/R_p assumed by the ANALYTIC rho_W prediction.
    # 4.0 is the Gaussian value, which is what Doc 1 §1.4's honesty table
    # implicitly assumes.  Real LLM weights run far higher (see
    # docs/DISCREPANCIES.md D5); measured rho_W is the authority, this is
    # only the prediction the §6.1 assertion compares against.
    crest_factor: float = 4.0
    # AIHWKit PCMLikeNoiseModel parameters (prog_law = drift_law =
    # "aihwkit_pcm", N7b drift anchor, 2026-09-29); None for every other
    # preset.  Keys: g_max, g_min, t_read, t_0, prog_noise_scale,
    # read_noise_scale, drift_scale, prog_coeff (optional), tile_in,
    # tile_out (aihwkit mapping max_input_size / max_output_size; 0 = the
    # whole layer), compensation ("global" | "none").
    aihwkit_pcm: Optional[dict] = None
    raw: dict = field(default_factory=dict)

    @staticmethod
    def _val(node, default=None):
        """Preset YAML nodes are {value, source, confidence} or bare scalars."""
        if isinstance(node, dict):
            return node.get("value", default)
        return node if node is not None else default

    @classmethod
    def from_yaml(cls, path: str) -> "Preset":
        import yaml
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)

        drift = d.get("drift", {}) or {}
        law = drift.get("law", "none")
        quant = d.get("quant", {}) or {}
        spatial = d.get("spatial", {}) or {}
        renorm = d.get("renorm", {}) or {}
        sr = d.get("sigma_read", {}) or {}

        cadence = renorm.get("default_cadence", "never")
        cadence = None if cadence in ("never", None) else int(cadence)
        prog_law = (d["sigma_prog"].get("law", "tile_rms")
                    if isinstance(d.get("sigma_prog"), dict) else "tile_rms")
        aihw = None
        if prog_law == "aihwkit_pcm" or law == "aihwkit_pcm":
            if not (prog_law == law == "aihwkit_pcm"):
                raise ValueError("aihwkit_pcm must be both sigma_prog.law and "
                                 "drift.law (one noise model, N7b)")
            aihw = aihwkit_pcm_params(d.get("aihwkit_pcm") or {})

        return cls(
            preset_id=d["preset_id"],
            sigma_prog=float(cls._val(d.get("sigma_prog"), 0.0)),
            sigma_read=float(cls._val(sr, 0.0)),
            b_cell=int(quant.get("b_cell", 8)),
            slices=int(quant.get("slices", 1)),
            b_dac=int(quant.get("b_dac", 8)),
            b_adc=int(quant.get("b_adc", 8)),
            kappa=float(cls._val(spatial.get("kappa"), 0.0)),
            rho_stuck=float(cls._val(spatial.get("rho_stuck"), 0.0)),
            drift_law=law,
            prog_law=prog_law,
            nu_bar=float(cls._val(drift.get("nu_bar"), 0.0)),
            sigma_nu=float(cls._val(drift.get("sigma_nu"), 0.0)),
            drift_r=float(cls._val(drift.get("r"), 0.0)),
            t0_s=float(drift.get("t0_s", DEFAULT_T0_S)),
            sigma_read_growth=(sr.get("growth") == "sqrt_G0_over_G"
                               if isinstance(sr, dict) else False),
            default_cadence=cadence,
            default_age=d.get("default_age", "fresh"),
            aihwkit_pcm=aihw,
            raw=d,
        )


# =====================================================================
# §2.1 P1, §2.2 P2, §2.5 P5 -- programming-time state
# =====================================================================

@dataclass
class ChipState:
    """
    Everything sampled once per chip seed (Doc 2 §2.6 "Programming time").

    Held separately from the module so that `program()` can be re-run for a
    new seed without touching the pristine weights, which is what the
    manual's idempotency rule (§3.1) means by "re-program() between seeds".
    """
    W_chip: torch.Tensor          # quantized + stuck + P1, pre-drift
    R: torch.Tensor               # tile RMS of the ORIGINAL weights
    nu: Optional[torch.Tensor]    # per-cell drift exponent (PCM)
    gamma: torch.Tensor           # per-tile gain, broadcast to W's shape
    stuck_mask: Optional[torch.Tensor]   # not retained (baked into W_chip)
    full_scale: torch.Tensor      # per-tile FS frozen at programming time
    # aihwkit_pcm law only (None otherwise): per tile (r0, r1, c0, c1,
    # W_prog float32, [nu+, nu-], row scale or None) -- what AIHWKit keeps per tile to drift
    # it at any t_inference (programmed_weights, drift_noise_parameters).
    pcm_tiles: Optional[list] = None


def sample_stuck(shape, rho_stuck: float, gen: torch.Generator,
                 device, dtype) -> torch.Tensor:
    """
    §2.5 stuck-at: "mask M in {0, 1, inf} with P(0)=rho_LO, P(inf)=rho_HI,
    applied at programming: w <- M * w".

    Doc 1 quotes a single rho per preset, so it is split evenly between
    stuck-low and stuck-high.  Stuck-HIGH is materialised as a saturation
    to the tile full scale rather than a literal infinity: an inf weight
    would produce NaN logits on the first forward pass and the §6.1 sanity
    assertion ("no NaN logits") would fire on every run, masking every
    other effect.  Saturating is the physically meaningful reading -- a
    cell stuck at maximum conductance.
    """
    u = torch.rand(shape, generator=gen, device=device, dtype=torch.float32)
    half = rho_stuck / 2.0
    mask = torch.ones(shape, device=device, dtype=dtype)
    mask[u < half] = 0.0                      # stuck LO
    mask[(u >= half) & (u < rho_stuck)] = float("nan")   # marker for stuck HI
    return mask


# Buechel et al. 2025 (NeurIPS, "Analog Foundation Models"), App. E.1, as
# implemented in IBM/analog-foundation-models apply_noise_model.py
# (commit 4f4c505b9d9a, add_PCM_noise).  Coefficients copied verbatim.
HERMES_GMAX = 180
HERMES_OD_TD_DIVERGENCE = 52.5
HERMES_ZERO_BELOW = 0.6
HERMES_POLY_OD = (2.939751381126213e-05, -0.00371581208142707,
                  0.22419685954327148, 2.5797410660159494)
HERMES_POLY_TD = (1.2329755395573392e-05, -0.003054993405157235,
                  0.2453487119885723, 2.110295720240385)


def _hermes_polyval(p, x: torch.Tensor) -> torch.Tensor:
    """Their `polyval`: Horner in x's dtype, then rounded to float16."""
    y = torch.zeros_like(x)
    for pv in torch.as_tensor(p, dtype=torch.float64):
        y = y * x + pv
    return y.to(torch.float16)


def hermes_pcm_noise(W: torch.Tensor, z_od: torch.Tensor,
                     z_td: torch.Tensor) -> torch.Tensor:
    """
    The HERMES PCM programming-noise model of Buechel et al. 2025, untiled.

    Each output row is scaled so max|w| maps to G_MAX = 180 (uS).  A weight
    at conductance |G| gets Gaussian error with std = cubic(|G|): the
    one-device fit (OD) up to 52.5, the two-device fit (TD, the one printed
    in the paper) above; |G| < 0.6 is programmed as exactly 0.  z_od, z_td
    are the two independent standard-normal draws their code makes with
    randn_like, in that order.

    Arithmetic follows the reference line by line.  In float32 and float16
    it is bit-identical to it (gate G20).  bfloat16 weights are computed in
    float32 and rounded back: the reference itself cannot run in bf16 (its
    float16 sigma promotes the result to float32).
    """
    out_dtype = W.dtype
    if out_dtype == torch.bfloat16:
        W = W.float()
    z_od, z_td = z_od.to(W.dtype), z_td.to(W.dtype)
    eps = torch.finfo(torch.float16).tiny
    scale = 1 / (W.abs().amax(1).view(-1, 1) + eps)
    G = W * scale * HERMES_GMAX
    noisy = G + z_od * _hermes_polyval(HERMES_POLY_OD, G.abs())
    noisy[torch.abs(G) < HERMES_ZERO_BELOW] = 0
    replace = G + z_td * _hermes_polyval(HERMES_POLY_TD, G.abs())
    sel = G.abs() > HERMES_OD_TD_DIVERGENCE
    noisy[sel] = replace[sel]
    noisy = noisy / HERMES_GMAX / scale
    return noisy.to(out_dtype)


def _chunked_rows(n_rows: int, n_cols: int,
                  max_elems: int = 64_000_000):
    """
    Row ranges that keep each programming step under `max_elems` elements.

    Every step of program_chip materialises a handful of tensors the size
    of the slab it is working on.  Qwen3.5-9B's lm_head is 248320x4096 =
    1.02B parameters (2 GB in bf16), so a whole-tensor pass needs ~8 GB of
    temporaries for that layer alone and OOMs an 80 GB card even when the
    rest of the model has already been collapsed.  Chunking bounds the
    peak without changing any result: every primitive here is elementwise
    or per-tile, and tiles do not span rows once the chunk is a multiple
    of the tile height.
    """
    if n_rows * n_cols <= max_elems:
        yield 0, n_rows
        return
    rows_per = max(DEFAULT_TILE, (max_elems // max(n_cols, 1)))
    rows_per = (rows_per // DEFAULT_TILE) * DEFAULT_TILE or DEFAULT_TILE
    for i in range(0, n_rows, rows_per):
        yield i, min(i + rows_per, n_rows)


def program_chip(
    W: torch.Tensor,
    preset: Preset,
    seed: int,
    tile: Optional[int] = None,
) -> ChipState:
    """
    Doc 2 §2.6 "Programming time (once per chip seed)", in the contractual
    order:

        1. compute alpha_p per tile
        2. weight quantization + slicing        (P4)
        3. stuck-at mask                        (P5)
        4. programming error P1
        5. sample nu_ij, gamma_p, freeze FS ranges

    The order is not cosmetic.  Quantizing BEFORE adding programming noise
    means the noise is not itself quantized -- which is right, because
    programming error is the failure of the write-verify loop to land on
    the intended level, not a rounding of that error.  Applying stuck-at
    before P1 means a stuck cell stays stuck rather than being nudged off
    its rail by noise.  Both would be silently wrong in the other order.
    """
    tile = tile or preset.tile
    device, dtype = W.device, W.dtype
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    if preset.prog_law == "aihwkit_pcm":
        return _program_aihwkit_pcm(W, preset, gen)

    # 1. per-tile range fit (Doc 2 §2.0: alpha_p from max|B_p,ij|).
    #    R_p is the RMS that every sigma is relative to; full_scale is the
    #    quantizer range, and they are NOT the same quantity.
    R = tile_rms(W, tile)
    full_scale = tile_max(W, tile)

    # Steps 2-4 run in row chunks and write into one preallocated output,
    # so the peak is bounded by the chunk rather than by the layer.  See
    # _chunked_rows: Qwen3.5-9B's 248320x4096 lm_head needs ~8 GB of
    # whole-tensor temporaries by itself.
    W_chip = torch.empty_like(W)
    stuck_mask = None
    for r0, r1 in _chunked_rows(W.shape[0], W.shape[1]):
        Wc = W[r0:r1]
        Rc, fsc = R[r0:r1], full_scale[r0:r1]

        # 2. quantization + bit slicing (P4).  Summed in place rather than
        # via torch.stack, which would hold all `slices` copies at once.
        if preset.slices > 1:
            sl = slice_decompose(Wc, preset.b_cell, preset.slices, fsc)
            W_q = sl[0]
            for s in sl[1:]:
                W_q = W_q + s
            del sl
        else:
            W_q = quantize_uniform(Wc, preset.b_cell * preset.slices,
                                   full_scale=fsc)

        # 3. stuck-at mask (P5)
        if preset.rho_stuck > 0:
            mask = sample_stuck(Wc.shape, preset.rho_stuck, gen, device, dtype)
            stuck_hi = torch.isnan(mask)
        # A cell stuck at maximum conductance saturates to the largest
        # weight the tile can represent.  In a DIFFERENTIAL pair (Doc 2
        # §2.0, w ∝ G+ − G−) that is the tile RMS scale, NOT the ±4·R_p
        # full scale of the quantizer: full scale is the range spanned by
        # the difference of two cells, so one cell railing moves the
        # effective weight by about R_p, not by the whole range.
        #
        # This is worth stating because the alternative is not a rounding
        # difference.  Saturating to 4·R_p made ReRAM's rho_W come out at
        # 0.20 against Doc 1 §1.4's 0.035, and Doc 2 §2.7's decomposition
        # (rho_stuck enters SQUARED) only reconciles with the honesty
        # table if a stuck cell's error is of order R_p.
        # The rail must NOT depend on the intended weight.  A cell railed
        # at maximum conductance holds no information about what was meant
        # to be written to it; using sign(W) here would preserve the sign
        # of every stuck weight, and a fully-stuck layer would still
        # correlate ~0.6 with the ideal output -- G5 would fail, correctly.
            # +R_p for every stuck-high cell is what "railed" means.
            W_q = torch.where(stuck_hi, Rc, W_q * torch.nan_to_num(mask))
            del mask, stuck_hi

        # 4. programming error P1 -- sigma relative to TILE RMS, additive
        if preset.prog_law == "hermes_pcm":
            # Per-ROW scale (Buechel's untiled mode), so row chunks are exact.
            z_od = torch.randn(Wc.shape, generator=gen, device=device,
                               dtype=torch.float32)
            z_td = torch.randn(Wc.shape, generator=gen, device=device,
                               dtype=torch.float32)
            W_q = hermes_pcm_noise(W_q, z_od, z_td)
            del z_od, z_td
        elif preset.prog_law != "tile_rms":
            raise ValueError(f"unknown prog_law {preset.prog_law!r}")
        elif preset.sigma_prog > 0:
            eps = torch.randn(Wc.shape, generator=gen, device=device,
                              dtype=dtype)
            W_q = W_q + preset.sigma_prog * Rc * eps
            del eps

        W_chip[r0:r1] = W_q
        del W_q

    # 5. sample nu (per cell, PCM), gamma (per tile)
    nu = None
    if preset.drift_law == "power":
        nu = torch.normal(preset.nu_bar, preset.sigma_nu,
                          size=W.shape, generator=gen,
                          device=device, dtype=dtype).clamp(min=0.0)

    tm, tn = n_tiles(tuple(W.shape), tile)
    if preset.kappa > 0:
        g = torch.normal(1.0, preset.kappa, size=(tm, tn), generator=gen,
                         device=device, dtype=dtype)
    else:
        g = torch.ones((tm, tn), device=device, dtype=dtype)
    gamma = g.repeat_interleave(tile, 0).repeat_interleave(tile, 1)
    gamma = gamma[:W.shape[0], :W.shape[1]].contiguous()

    # stuck_mask is not retained: it is another weight-sized tensor and
    # nothing downstream reads it (the stuck cells are already baked into
    # W_chip).  The realised stuck fraction is recoverable from W_chip if
    # a diagnostic ever needs it -- G5 measures it that way.
    return ChipState(W_chip=W_chip, R=R, nu=nu, gamma=gamma,
                     stuck_mask=None, full_scale=full_scale)


# =====================================================================
# AIHWKit PCMLikeNoiseModel as a noise law (N7b drift anchor, 2026-09-29)
# =====================================================================
#
# Buechel et al. 2025 Table 17 (Phi-3 ARC-C / MedQA, 1 min - 1 year) used
# "a publicly available comprehensive noise model [73]", i.e. AIHWKit's
# PCMLikeNoiseModel.  The model is ported bit for bit in pcm_drift_aihwkit.py;
# this is the wiring.  What AIHWKit does, per analog tile, and what is
# reproduced here:
#
#   * a layer [out, in] is split into tiles by its mapping (max_input_size /
#     max_output_size, default 512 x 512 in InferenceRPUConfig) with
#     TileModuleArray.get_split_sizes (EQUAL splits: 32064 -> 60 x 509 +
#     3 x 508), tiles programmed input-block outer, output-block inner;
#   * each tile is mapped to conductances with ITS OWN max|W| (single pair),
#     programmed once (program_weights: W_prog and nu per device kept);
#   * at inference time t the programmed tile is re-mapped, drifted per
#     device and given one 1/f read-noise draw (drift_weights);
#   * GlobalDriftCompensation: the tile output is multiplied by
#     alpha = mean|W_prog| / mean|W_t| from an identity read-out.  With an
#     ideal read-out this is exact, and it is folded into the weights here
#     (tile output * alpha == x (alpha W_t)^T up to float rounding).
#
# Everything else of the study's pipeline is bypassed by the preset
# (b_cell 32, converters at 16 bits, no stuck cells, no kappa, no sigma_read),
# as for the HERMES anchor (G20): weight noise only.
#
# Random streams: programming (z and nu for G+, then G-, per tile, in tile
# order) uses the chip's per-layer generator, as every other law does.  The
# drift/1f draws at age t use a SEPARATE generator seeded from (layer seed,
# t) (aihwkit_age_seed), so a chip is the same chip at every age and each
# age is reproducible regardless of which ages were visited before.

def aihwkit_pcm_params(node: dict) -> dict:
    """Canonical aihwkit_pcm preset block, with AIHWKit's defaults."""
    out = {"g_max": 25.0, "g_min": 0.0, "t_read": 250.0e-9, "t_0": 20.0,
           "prog_noise_scale": 1.0, "read_noise_scale": 1.0,
           "drift_scale": 1.0, "prog_coeff": None,
           "tile_in": 512, "tile_out": 512, "compensation": "global",
           "weight_scaling": "none"}
    unknown = set(node) - set(out)
    if unknown:
        raise ValueError(f"unknown aihwkit_pcm keys {sorted(unknown)}")
    for k, v in node.items():
        out[k] = Preset._val(v)
    for k in ("g_max", "g_min", "t_read", "t_0", "prog_noise_scale",
              "read_noise_scale", "drift_scale"):
        out[k] = float(out[k])
    out["tile_in"], out["tile_out"] = int(out["tile_in"]), int(out["tile_out"])
    if out["prog_coeff"] is not None:
        out["prog_coeff"] = [float(c) for c in out["prog_coeff"]]
    if out["compensation"] not in ("global", "none"):
        raise ValueError("aihwkit_pcm.compensation must be global|none")
    if out["weight_scaling"] not in ("none", "row"):
        raise ValueError("aihwkit_pcm.weight_scaling must be none|row")
    return out


def aihwkit_split_sizes(size: int, split_max_size: int) -> list[int]:
    """aihwkit TileModuleArray.get_split_sizes (verbatim rule)."""
    if split_max_size <= 0:
        return [size]
    n_splits = (size + split_max_size - 1) // split_max_size
    base, extra = divmod(size, n_splits)
    return [base + (i < extra) for i in range(n_splits)]


def aihwkit_tiles(shape: tuple[int, int], tile_in: int,
                  tile_out: int) -> list[tuple[int, int, int, int]]:
    """(r0, r1, c0, c1) of every tile of a [out, in] weight, in AIHWKit's
    programming order (input block outer, output block inner)."""
    out_size, in_size = shape
    rows = aihwkit_split_sizes(out_size, tile_out)
    cols = aihwkit_split_sizes(in_size, tile_in)
    tiles, c0 = [], 0
    for cw in cols:
        r0 = 0
        for rh in rows:
            tiles.append((r0, r0 + rh, c0, c0 + cw))
            r0 += rh
        c0 += cw
    return tiles


def _aihwkit_model(preset: Preset):
    from .pcm_drift_aihwkit import PCMLikeNoise
    q = preset.aihwkit_pcm
    return PCMLikeNoise(prog_coeff=q["prog_coeff"], g_max=q["g_max"],
                        g_min=q["g_min"], t_read=q["t_read"], t_0=q["t_0"],
                        prog_noise_scale=q["prog_noise_scale"],
                        read_noise_scale=q["read_noise_scale"],
                        drift_scale=q["drift_scale"])


def _program_aihwkit_pcm(W: torch.Tensor, preset: Preset,
                         gen: torch.Generator) -> ChipState:
    """program_weights for every tile; W_chip = the programmed weights."""
    if preset.aihwkit_pcm is None:
        raise ValueError("prog_law aihwkit_pcm needs an aihwkit_pcm block")
    m = _aihwkit_model(preset)
    q = preset.aihwkit_pcm
    W_chip = torch.empty_like(W)
    tiles = []
    for r0, r1, c0, c1 in aihwkit_tiles(tuple(W.shape), q["tile_in"],
                                        q["tile_out"]):
        w = W[r0:r1, c0:c1].float()
        # weight_scaling "row": AIHWKit's weight remapping with
        # weight_scaling_omega = 1, weight_scaling_columnwise = True -- each
        # output channel is divided by its own max|W| before the conductance
        # mapping and multiplied back digitally at the output, so every
        # channel uses the full conductance range (Buechel et al.'s HERMES
        # mapping is per output row too).  "none" (aihwkit's default, omega 0)
        # maps the tile with one scale.
        sc = (w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
              if q["weight_scaling"] == "row" else None)
        Wp, nus = m.program(w / sc if sc is not None else w, gen)
        W_chip[r0:r1, c0:c1] = (Wp * sc if sc is not None else Wp).to(W.dtype)
        tiles.append((r0, r1, c0, c1, Wp, nus, sc))
    ones = torch.ones((1, 1), device=W.device, dtype=W.dtype)
    return ChipState(W_chip=W_chip, R=None, nu=None, gamma=ones,
                     stuck_mask=None, full_scale=None, pcm_tiles=tiles)


def aihwkit_age_seed(layer_seed: int, t_inference: float) -> int:
    """Seed of the drift / 1f stream at age t for one layer of one chip."""
    import hashlib
    h = hashlib.sha256(f"{int(layer_seed)}:aihwkit_t:{float(t_inference)!r}"
                       .encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


def aihwkit_pcm_weight(state: ChipState, preset: Preset,
                       age_s: Optional[float], layer_seed: int
                       ) -> torch.Tensor:
    """
    drift_weights(t) for every tile (+ global drift compensation), as the
    effective weight at age `age_s` seconds after programming (None = 0 s:
    no drift, but AIHWKit still adds the 1/f term).
    """
    from .pcm_drift_aihwkit import global_drift_alpha
    if state.pcm_tiles is None:
        raise RuntimeError("aihwkit_pcm: the programmed tiles were released; "
                           "re-program the chip")
    t = 0.0 if age_s is None else float(age_s)
    m = _aihwkit_model(preset)
    comp = preset.aihwkit_pcm["compensation"] == "global"
    W0 = state.W_chip
    gen = torch.Generator(device=W0.device)
    gen.manual_seed(aihwkit_age_seed(layer_seed, t))
    out = torch.empty_like(W0)
    for r0, r1, c0, c1, Wp, nus, sc in state.pcm_tiles:
        Wt = m.drift(Wp, nus, t, gen)
        if comp:
            Wt = Wt * global_drift_alpha(Wp, Wt)
        if sc is not None:
            Wt = Wt * sc
        out[r0:r1, c0:c1] = Wt.to(W0.dtype)
    return out


# =====================================================================
# §2.2 P2 -- drift at inference time
# =====================================================================

def drift_factor(state: ChipState, preset: Preset,
                 age_s: Optional[float]) -> Optional[torch.Tensor]:
    """
    Doc 2 §2.2.  Returns the multiplicative factor to apply to W_chip, or
    None when the preset does not drift.

    PCM power law, per cell:
        G_ij(t) = G_ij(t0) * (t/t0)^(-nu_ij),  nu ~ N(nu_bar, sigma_nu^2)

    FeFET/CMOS/memristor log-decade retention:
        w(t) = w * (1 - r*log10(t/t0))
    """
    if preset.drift_law in ("none", "aihwkit_pcm") or age_s is None:
        # aihwkit_pcm is not a multiplicative factor: the programmed weights
        # are re-mapped and drifted per device (aihwkit_pcm_weight).
        return None
    ratio = max(age_s / preset.t0_s, 1.0)
    if preset.drift_law == "power":
        if state.nu is None:
            return None
        return torch.pow(torch.tensor(ratio, device=state.W_chip.device,
                                      dtype=state.W_chip.dtype), -state.nu)
    if preset.drift_law == "log_decade":
        # A SCALAR, not a full tensor.  Log-decade retention (Doc 2 §2.2,
        # w(t) = w * (1 - r*log10(t/t0))) is identical for every weight --
        # unlike the PCM power law, whose exponent nu is sampled per cell.
        # Materialising it weight-sized allocated 1.89 GB for Qwen's
        # 248320x4096 lm_head and OOM'd an 80 GB card on the fefet preset.
        # Broadcasting is arithmetically identical and allocates nothing.
        f = 1.0 - preset.drift_r * math.log10(ratio)
        return torch.tensor(max(f, 0.0), device=state.W_chip.device,
                            dtype=state.W_chip.dtype)
    raise ValueError(f"unknown drift law {preset.drift_law!r}")


def read_sigma(preset: Preset, age_s: Optional[float]) -> float:
    """
    §2.3 PCM growth law: sigma_read(t) = sigma_read,0 * sqrt(G0/G(t)).

    With mean conductance decaying as (t/t0)^(-nu_bar), G0/G(t) is
    (t/t0)^(+nu_bar), so the factor is (t/t0)^(nu_bar/2).
    """
    if not preset.sigma_read_growth or age_s is None:
        return preset.sigma_read
    ratio = max(age_s / preset.t0_s, 1.0)
    return preset.sigma_read * (ratio ** (preset.nu_bar / 2.0))


# =====================================================================
# §2.6 Renormalisation
# =====================================================================

def renorm_scale(state: ChipState, preset: Preset,
                 age_s: Optional[float]) -> Optional[torch.Tensor]:
    """
    Doc 2 §2.6:  c_p(t) = R_hat_p(t0) / R_hat_p(t),  applied per tile,
    DATA-FREE.

    "Model assumes reference cells track tile-mean conductance (standard
    hardware technique in PCM inference demos -- state the assumption).
    Renorm cancels mean drift only; sigma_nu dispersion and gamma_p
    survive.  This is exactly what makes the H4 interaction test clean:
    renorm has a mechanism-specific target."

    That last sentence is the whole design: this function must NOT look at
    activations, and must NOT correct gamma.  A renorm that also fixed the
    tile gain would make H4 untestable by removing the thing H4 predicts
    renorm cannot fix.
    """
    f = drift_factor(state, preset, age_s)
    if f is None:
        return None

    # `f` is per-cell for the PCM power law (nu is sampled per cell) but a
    # 0-dim SCALAR for log-decade retention, where every weight drifts by
    # the same factor -- see drift_factor.  A scalar cannot be sliced per
    # tile, and every tile mean would be that same scalar anyway, so the
    # renorm reduces to its reciprocal.  Returning it as a scalar keeps
    # the broadcast (and allocates nothing, which is the point of the
    # scalar representation).
    if f.dim() == 0:
        return (1.0 / f.clamp(min=1e-12))

    tile = preset.tile
    m, n = state.W_chip.shape
    c = torch.ones_like(state.W_chip)
    for i0 in range(0, m, tile):
        i1 = min(i0 + tile, m)
        for j0 in range(0, n, tile):
            j1 = min(j0 + tile, n)
            mean_f = f[i0:i1, j0:j1].mean().clamp(min=1e-12)
            c[i0:i1, j0:j1] = 1.0 / mean_f
    return c


# =====================================================================
# §2.7 Common-currency metric
# =====================================================================

def rho_W(W_ideal: torch.Tensor, W_effective: torch.Tensor) -> float:
    """
    Doc 2 §2.7:  rho_W = ||W_chip(t) - W||_F / ||W||_F

    The common currency every survival curve is plotted against, so that
    "device physicists and ML reviewers read the same figure".
    """
    num = torch.linalg.norm((W_effective - W_ideal).float())
    den = torch.linalg.norm(W_ideal.float()).clamp(min=1e-12)
    return float(num / den)


def rho_W_predicted(preset: Preset, age_s: Optional[float]) -> float:
    """
    The analytic decomposition of §2.7, used by the §6.1 sanity assertion
    (manual: rho_W_global within +/-30% of the Doc 1 §1.4 prediction):

        rho_W^2 ~ sigma_prog^2 + (sigma_nu*ln(t/t0))^2 + rho_stuck^2 + quant^2

    Structured kappa is deliberately NOT included -- §2.7: "reported
    separately (it's not RMS-comparable -- that's the point of H8)".
    """
    terms = [preset.sigma_prog ** 2]
    if preset.drift_law == "power" and age_s:
        ratio = max(age_s / preset.t0_s, 1.0)
        terms.append((preset.sigma_nu * math.log(ratio)) ** 2)
    if preset.rho_stuck > 0:
        # KNOWN SPEC TENSION -- see docs/DISCREPANCIES.md.
        #
        # Doc 2 §2.7 writes the decomposition with rho_stuck SQUARED:
        #   rho_W^2 ~ sigma_prog^2 + (sigma_nu ln(t/t0))^2 + rho_stuck^2 + quant^2
        # but the simulated quantity does not behave that way.  A stuck-LO
        # cell loses its entire weight, so its squared error is w^2 ~ R_p^2;
        # averaged over a fraction rho of cells that is rho * R_p^2, giving
        # a RELATIVE RMS of sqrt(rho) -- 7.1% at rho = 0.005, not 0.5%.
        # Measurement confirms 4.8%, close to sqrt(rho) and far from rho.
        #
        # The two readings cannot both hold.  This function follows Doc 2's
        # written formula so the PREDICTION stays traceable to the spec,
        # and the simulator keeps the physics; the gap is reported rather
        # than papered over, because silently switching either one would
        # make the §6.1 +/-30% check meaningless for stuck-at presets.
        terms.append(preset.rho_stuck ** 2)
    eff_bits = preset.b_cell * preset.slices
    if eff_bits < 16:
        # Uniform quantizer over the per-tile full scale (Doc 2 §2.0
        # alpha_p = max|B_p|).  Error is uniform on +/-step/2, so relative
        # RMS = (2*FS/2^b)/sqrt(12) / R_p = (FS/R_p) * 2^(1-b)/sqrt(12).
        #
        # FS/R_p is the tile's crest factor and is a property of the
        # WEIGHTS, not of the device: ~4 for Gaussian, but ~40 for real
        # attention projections.  `crest` below is the Gaussian value, so
        # this prediction is a floor for real models -- see
        # docs/DISCREPANCIES.md D5.
        crest = preset.crest_factor
        step_rel = crest * (2.0 ** (1 - eff_bits))
        terms.append((step_rel / math.sqrt(12.0)) ** 2)
    return math.sqrt(sum(terms))
