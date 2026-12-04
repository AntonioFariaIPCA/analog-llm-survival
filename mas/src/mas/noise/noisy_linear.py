"""
noisy_linear.py -- the NoisyLinear contract of manual Appendix B.

    program(seed, preset)   once per chip
    set_age(t_seconds)
    set_cadence(R)
    forward(x)              implements Doc 2 steps 6-11
    property rho_W
    apply_calibration(probe_outs)   (Phase 5 ladder step 2)

Doc 2 §2.6 fixes the inference-time order and calls it contractual:

    6.  apply drift factor at current chip age t
    7.  apply tile gain gamma_p
    8.  analog MAC
    9.  read noise P3
    10. ADC quantize
    11. digital: bias add, slice/bit-pass recombination

Two consequences of that ordering are easy to get wrong and are worth
naming, because both change results rather than just style:

* Read noise (step 9) is added to the MAC OUTPUT, after the tile gain,
  and its scale is sigma_read * ||x||_2 -- a property of the INPUT, not of
  the output distribution.  Scaling it by the output's own standard
  deviation instead makes the noise self-normalising, which suppresses
  exactly the signal-dependent behaviour the analytic gate G2 checks for.

* The bias is added at step 11, in the DIGITAL domain, so it is neither
  gain-scaled nor ADC-quantized.  A bias folded into the analog MAC would
  drift with the tile, which is not how an IMC accelerator works.
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn

from . import fused as _fused
from .primitives import (
    DEFAULT_TILE,
    ChipState,
    Preset,
    aihwkit_pcm_weight,
    drift_factor,
    program_chip,
    quantize_uniform,
    read_sigma,
    renorm_scale,
    rho_W,
)


# --- Decode-step CUDA graphs (LAB_RECORD E22) ---------------------------
#
# At decode shapes (a handful of rows) a realistic-periphery layer issues
# ~4 small launches per 256-row K-tile -- matmul, read-noise draw, L2 norm,
# converter stage -- ~6 500 per Qwen3.5-0.8B token, and the GPU waits for
# the CPU (37-39 % utilisation in Phase C).  A CUDA graph records exactly
# those launches once and replays them: the SAME kernels, with the same
# arguments, on the same data, in the same order.  Nothing numeric changes:
#
#   * the read-noise draws stay in the graph, from this layer's own
#     generator (registered with the graph): at each replay the generator's
#     current Philox offset is written to the device and advanced by the
#     whole graph's increment, so draw t of a replay uses exactly the offset
#     eager draw t would have used, and the stream position afterwards is
#     the eager one (gate G34 checks values and generator state);
#   * the input is copied into a static buffer and the output cloned out:
#     pure copies; both buffers are fresh caching-allocator blocks, so every
#     pointer the kernels see has the alignment eager execution would give
#     them (x itself must be 512-byte aligned, else eager);
#   * a graph is bound to the very tensors it read (effective weight,
#     frozen ADC table, bias, generator, preset, age) and re-captured if
#     any of them is replaced (renorm cadence on non-collapsed layers).
#
# Prefill, calibration, teacher-forced and diffusion shapes (more than
# _GRAPH_MAX_ROWS rows) run eagerly, as before.  MAS_DECODE_GRAPHS=0
# disables graphs (the eager path is unchanged).
_GRAPH_MAX_ROWS = 64
_GRAPH_ALIGN = 512
_graph_infra: dict = {}


def decode_graphs_wanted() -> bool:
    return os.environ.get("MAS_DECODE_GRAPHS", "1") != "0"


def _graph_stream_pool(device):
    """One capture stream and one shared memory pool per device.  Layers
    replay strictly one after another on one stream, so sharing the pool
    is safe; a warm-up matmul on the capture stream gives cuBLAS its
    workspace for that stream outside any capture."""
    st = _graph_infra.get(device)
    if st is None:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for dt in (torch.float32, torch.bfloat16):
                a = torch.zeros(8, 8, device=device, dtype=dt)
                torch.nn.functional.linear(a, a)
            # A pool lives only while a graph uses it: this one-op graph is
            # kept for the process so the shared pool is never released
            # between a layer's re-captures.
            keeper = torch.cuda.CUDAGraph()
            keeper.capture_begin()
            keeper_out = torch.zeros(1, device=device)
            keeper.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)
        st = _graph_infra[device] = (stream, keeper.pool(), keeper,
                                     keeper_out)
    return st[0], st[1]


class _DecodeGraph:
    __slots__ = ("graph", "xs", "ys", "deps")

    def __init__(self, graph, xs, ys, deps):
        self.graph, self.xs, self.ys, self.deps = graph, xs, ys, deps


class NoisyLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that computes on simulated
    analog hardware.

    The original weight is retained untouched (`weight_ideal`) so that
    rho_W is measurable and so a new chip seed can be programmed without
    reloading the model -- the manual's idempotency rule (§3.1): "Re-
    program() for a new seed on an already-loaded model; never reload
    weights unnecessarily."

    Two implementations of forward() exist and are BIT-IDENTICAL (gate
    G15, LAB_RECORD E9): the reference chain of PyTorch ops below, and the
    fused converter kernel (fused.py / csrc/convert.cu), which does each
    converter stage in one launch.  The fused one is used wherever it
    applies (fp32/bf16 on CUDA, contiguous input, no calibration pass in
    progress); everything else takes the reference path.  `impl` selects:
    "fused" (default) or "reference" (also MAS_SIM_IMPL=reference).
    """

    impl = "fused" if _fused.wanted() else "reference"

    def __init__(self, base: nn.Linear, name: str = "",
                 clone_ideal: bool = True, periphery: str = "ideal",
                 rotate: str = "none", k_tile: int = DEFAULT_TILE) -> None:
        super().__init__()
        self.name = name
        self.in_features = base.in_features
        self.out_features = base.out_features
        # Converter topology (see forward):
        #   "ideal"      one ADC over the full dot product, the historical
        #                model every run before 2026-09-23 used.
        #   "realistic"  one ADC per 256-row K-tile partial sum, per column,
        #                accumulated digitally, as on HERMES-class arrays.
        self.periphery = periphery
        self.k_tile = k_tile
        # Block-diagonal Hadamard rotation (WP4).  The block is the largest
        # power of two dividing in_features, capped at the tile size so a
        # block never straddles two tiles.  Below 16 the rotation spreads
        # outliers over too few channels to matter, so it is disabled for
        # that layer and the fact is recorded rather than hidden.
        self.rotate = rotate
        self.rot_block = 0
        if rotate == "hadamard":
            b = self.in_features & (-self.in_features)
            b = min(b, k_tile)
            self.rot_block = b if b >= 16 else 0
        self._H: Optional[torch.Tensor] = None
        # NORA rescaling (Hou et al., DATE 2025; WP4 baseline): a per-input-
        # channel vector s folded into the array, W diag(s) programmed and
        # x / s applied digitally before the DAC -- SmoothQuant's migration,
        # s_k = max|x_k|^lam / max|w_k|^(1-lam), calibrated offline.  Exact
        # without noise.  Set by calibrate_rescale(); None = off.
        self._s: Optional[torch.Tensor] = None
        self._xmax: Optional[torch.Tensor] = None
        self._observing = False
        # Realistic-periphery ADC calibration state (per K-tile, per column).
        self._cal_k = 16
        self._cal_buf: Optional[list] = None
        self._cal_rows = 0
        self.cal_clamped = False
        # Read-noise random stream (LAB_RECORD E8).  Until 2026-09-23 read
        # noise was drawn from torch's GLOBAL generator, which nothing ever
        # seeded, so no run was reproducible and the chip seed was NOT the
        # only source of run-to-run variation.  Each layer now draws from
        # its own generator, seeded from its programming seed and
        # `read_seed`: the same (chip, read_seed) reproduces exactly, and a
        # different read_seed re-reads the SAME chip under fresh noise --
        # which is what separates read-noise variance from chip variance.
        self.read_seed = 0
        self._prog_seed: Optional[int] = None
        self._read_gen: Optional[torch.Generator] = None
        # `clone_ideal=False` BORROWS the base module's weight instead of
        # copying it, for models where two full copies do not fit.  The
        # clone exists so that (a) rho_W is measurable against a pristine
        # reference and (b) program() can be re-run for a new chip without
        # reloading (§3.1).  Borrowing keeps both properties right up until
        # the chip weight is materialised -- program_chip() reads the
        # source and never writes it -- and after that the caller must
        # reload the model for the next chip, exactly as drop_ideal=True
        # already requires (§9.3 permits trading reload cost for memory).
        #
        # Measured on LLaDA-8B: the clone is a second 14.9 GB, taking a
        # 40 GB card from 14.9 to 28.9 GB before programming allocates
        # anything, which then OOMs.  Borrowing keeps the peak at one
        # model's weights plus one layer's chunked temporaries.
        #
        # The borrowed tensor stays alive because the original module is
        # held in AnalogModel._originals for restore(), so this does not
        # depend on the caller keeping a separate reference.
        self._borrowed_ideal = not clone_ideal
        if clone_ideal:
            # Kept as a buffer, not a Parameter: nothing here is trained.
            self.register_buffer("weight_ideal", base.weight.detach().clone())
            self._weight_src = None
        else:
            self.weight_ideal = None
            self._weight_src = base.weight.detach()
        if base.bias is not None:
            self.register_buffer("bias_ideal", base.bias.detach().clone())
        else:
            self.bias_ideal = None

        self.preset: Optional[Preset] = None
        self.state: Optional[ChipState] = None
        self._rho_W_cached: Optional[float] = None
        self._ideal_dropped = False
        # Set by free_transient(): state.W_chip now HOLDS the effective
        # weight (drift, renorm and gain already applied), so it must never
        # be passed through drift/renorm again (LAB_RECORD E10).
        self._collapsed = False
        self._fs_dac: Optional[torch.Tensor] = None
        self._fs_adc: Optional[torch.Tensor] = None
        # Set per forward when adc_fs="static" (AIHWKit's rule, N3).
        # adc_fs_static: False (off), True / "column" (max|W| per output
        # column, --adc_fs static) or "tensor" (per tensor, their default
        # clip, --adc_fs static_tensor).  See static_adc_fs.
        self._fs_static: Optional[torch.Tensor] = None
        self._adc_fs_static = False      # via the property below
        self.adc_fs_static = False
        self._fs_dac_n = 0
        self._fs_adc_n = 0
        # Set only between begin_fs_calibration() and freeze_adc_fs().
        self._fs_calibrating = False
        self._fs_accum: Optional[torch.Tensor] = None
        self.age_s: Optional[float] = None
        self.cadence: Optional[int] = None
        self._calibration: Optional[torch.Tensor] = None

        # Cached effective weight, rebuilt whenever age/cadence/chip change.
        self._W_eff: Optional[torch.Tensor] = None
        # Decode-step CUDA graphs (E22): {(shape, dtype): _DecodeGraph}.
        self._graphs: dict = {}
        self.n_graph_captures = 0
        self.n_graph_fallbacks = 0
        self._access_count = 0
        self._last_renorm_at = 0

    # --- Read noise (E8) --------------------------------------------

    def _read_noise(self, like: torch.Tensor) -> torch.Tensor:
        """Standard-normal draws shaped like `like`, from this layer's own
        seeded stream (see __init__)."""
        if self._read_gen is None or self._read_gen.device != like.device:
            import hashlib
            h = hashlib.sha256(
                f"read:{self._prog_seed}:{self.read_seed}".encode()).digest()
            self._read_gen = torch.Generator(device=like.device)
            self._read_gen.manual_seed(int.from_bytes(h[:8], "big") >> 1)
        return torch.randn(like.shape, generator=self._read_gen,
                           device=like.device, dtype=like.dtype)

    # --- Hadamard rotation (WP4) ------------------------------------

    def _hadamard(self, device, dtype) -> torch.Tensor:
        """Orthonormal Sylvester Hadamard matrix of size rot_block."""
        if (self._H is None or self._H.device != device
                or self._H.dtype != dtype):
            H = torch.ones(1, 1, dtype=torch.float64)
            while H.shape[0] < self.rot_block:
                H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
            H = H / (self.rot_block ** 0.5)
            self._H = H.to(device=device, dtype=dtype)
        return self._H

    def _rot(self, M: torch.Tensor) -> torch.Tensor:
        """
        Right-multiply the last dimension by the block-diagonal Hadamard.

        The same operation rotates both operands: the programmed weight is
        W Hᵀ and the input is x Hᵀ, so (x Hᵀ)(W Hᵀ)ᵀ = x Wᵀ exactly
        (H is orthonormal).  Sylvester H is symmetric, so Hᵀ = H.
        """
        if not self.rot_block:
            return M
        b = self.rot_block
        H = self._hadamard(M.device, M.dtype)
        shp = M.shape
        return (M.reshape(*shp[:-1], shp[-1] // b, b) @ H).reshape(shp)

    def _ideal_programmed(self) -> Optional[torch.Tensor]:
        """The ideal weight in the basis the array is programmed in."""
        ref = (self.weight_ideal if self.weight_ideal is not None
               else self._weight_src)
        if ref is None:
            return None
        ref = self._rot(ref) if self.rot_block else ref
        if self._s is not None:
            ref = ref * self._s.to(ref.dtype)
        return ref

    # --- NORA rescaling (WP4 baseline) -------------------------------

    def begin_rescale_observation(self) -> None:
        """Record per-input-channel max|x| (in the programmed basis, i.e.
        after any rotation) on the digital path, before programming."""
        self._observing = True
        self._xmax = None

    def finish_rescale(self, lam: float) -> None:
        """s_k = max|x_k|^lam / max|w_k|^(1-lam), SmoothQuant's rule as
        NORA uses it; max|w_k| over the programmed-basis weight's column k."""
        self._observing = False
        if self._xmax is None:
            raise RuntimeError(f"{self.name}: no calibration input observed")
        ref = self.weight_ideal if self.weight_ideal is not None \
            else self._weight_src
        W = self._rot(ref) if self.rot_block else ref
        wmax = W.detach().abs().amax(dim=0).float().clamp(min=1e-5)
        xmax = self._xmax.clamp(min=1e-5)
        self._s = (xmax.pow(lam) / wmax.pow(1.0 - lam)).clamp(min=1e-5)
        self._xmax = None

    # --- Appendix B contract ----------------------------------------

    def program(self, seed: int, preset: Preset) -> None:
        """Sample one chip: P1, P4, P5 and the per-cell drift exponents."""
        self.preset = preset
        # Under rotation the array holds W Hᵀ, so the device error, the
        # per-tile full scales and rho_W are all taken in that basis --
        # which is what hardware programmed with a rotated model would see.
        src = self._ideal_programmed()
        self.state = program_chip(src, preset, seed)
        # R (tile RMS) and full_scale (tile max) are per-tile statistics
        # stored broadcast to the weight's full shape, and only
        # program_chip itself reads them.  Kept, they made every programmed
        # layer hold THREE weight-sized tensors for the whole cell --
        # ~45 GB for a 7B model, and the reason Qwen3.5-9B filled an 80 GB
        # card at batch 2.  Nothing downstream reads them, so dropping them
        # changes no result (LAB_RECORD E9, gate G16).
        self.state.R = None
        self.state.full_scale = None
        self._prog_seed = int(seed)
        self._read_gen = None
        self._graphs = {}
        self._cal_buf = None
        self._cal_rows = 0
        self.cal_clamped = False
        self.age_s = None
        self._calibration = None
        self._access_count = 0
        self._last_renorm_at = 0
        self._W_eff = None
        self._collapsed = False
        self._rho_W_cached: Optional[float] = None
        # A frozen ADC reference belongs to the chip it was measured on --
        # a new chip has a different output swing.  Dropping it here means
        # a caller who re-programs without re-calibrating falls back to the
        # dynamic path rather than silently using a stale reference.
        self._fs_adc = None
        self._fs_adc_tiles = None
        self._fs_accum = None
        self._fs_calibrating = False

    def finalize(self, drop_ideal: bool = False) -> None:
        """
        Materialise the effective weight and release what is no longer
        needed, optionally including the pristine copy.

        `drop_ideal=True` is for large models, where holding both copies
        does not fit: rho_W is computed and cached as a float first, so
        the §2.7 metric survives even though the tensor it was defined
        against is gone.  The cost is that program() cannot be called
        again on this layer afterwards -- the caller must reload the model
        for the next chip, which is why this is opt-in rather than the
        default (§3.1 prefers re-program() over reloading).
        """
        self._effective_weight()
        if self._rho_W_cached is None and self.state is not None:
            ref = self._ideal_programmed()
            if ref is not None:
                self._rho_W_cached = rho_W(ref, self._effective_weight())
        self.free_transient()
        if drop_ideal:
            self.weight_ideal = None
            # Release the borrowed reference too, so the base module's
            # weight can be freed once AnalogModel drops the original.
            self._weight_src = None
            self._ideal_dropped = True

    def set_age(self, t_seconds: Optional[float]) -> None:
        if self._collapsed and t_seconds != self.age_s:
            raise RuntimeError(f"{self.name}: age cannot change after the "
                               "effective weight was collapsed (finalize); "
                               "re-program the chip")
        self.age_s = t_seconds
        self._W_eff = None

    def set_cadence(self, R: Optional[int]) -> None:
        """R tokens (or denoising steps) between renormalisation events."""
        self.cadence = R
        self._last_renorm_at = 0
        self._W_eff = None

    @property
    def rho_W(self) -> float:
        """Doc 2 §2.7 composite error for this layer, at the current age."""
        if self.state is None:
            return 0.0
        if getattr(self, "_rho_W_cached", None) is not None:
            return self._rho_W_cached
        ref = self._ideal_programmed()
        if ref is None:
            return float("nan")       # ideal dropped before rho_W was taken
        self._rho_W_cached = rho_W(ref, self._effective_weight())
        return self._rho_W_cached

    def apply_calibration(self, probe_outs: torch.Tensor,
                          reference_outs: torch.Tensor) -> None:
        """
        Phase 5 ladder step 2 (manual §4, Phase 5): estimate a per-tile
        gain correction by least squares on tile outputs from 32 fixed
        probe inputs, and apply it as a DIGITAL scale.

        Least squares on a pure gain reduces to the ratio of inner
        products, per output row.
        """
        num = (probe_outs * reference_outs).sum(dim=0)
        den = (probe_outs * probe_outs).sum(dim=0).clamp(min=1e-12)
        self._calibration = (num / den).detach()

    # --- Doc 2 §2.6 steps 6-7 ---------------------------------------

    def _effective_weight(self) -> torch.Tensor:
        """
        Steps 6 and 7: drift at the current age, then tile gain.

        Materialised ONCE per (chip, age, cadence) and then held as the
        only weight-shaped tensor this layer needs at inference: the
        intermediates (drift factor, renorm scale, gamma) are folded in
        and released.  Memory is the reason.  A 9B model has ~18 GB of
        weights, and keeping weight_ideal + W_chip + nu + gamma + a cached
        product simultaneously is ~5 copies -- 90 GB, which OOMs an 80 GB
        card before the first token.  Folding leaves 2 (ideal + effective)
        plus the small per-tile tensors.

        `weight_ideal` stays because rho_W (Doc 2 §2.7) is defined against
        it and §3.1 requires re-program() without reloading weights.
        """
        if self._W_eff is not None:
            return self._W_eff
        assert self.state is not None and self.preset is not None
        if self._collapsed:
            # Age and cadence are fixed once collapsed, so a renorm event
            # has nothing to recompute.  Re-applying the scalar log-decade
            # drift and its 1/f renorm to the already-drifted weight was a
            # no-op in exact arithmetic but a bf16 rounding random walk:
            # 0.17 % relative change after ~1000 events (E10).
            self._W_eff = self.state.W_chip
            return self._W_eff

        if self.preset.drift_law == "aihwkit_pcm":
            # AIHWKit PCMLikeNoiseModel (N7b): re-map, drift and 1/f per
            # device at this age, global drift compensation per tile.
            # Not a multiplicative factor, so no renorm; gamma is ones.
            W = aihwkit_pcm_weight(self.state, self.preset, self.age_s,
                                   self._prog_seed) * self.state.gamma
            self._W_eff = W
            return W

        W = self.state.W_chip
        f = drift_factor(self.state, self.preset, self.age_s)
        if f is not None:
            W = W * f
            # Renormalisation (§2.6): data-free per-tile rescale.  Cancels
            # MEAN drift only; sigma_nu dispersion and gamma survive.
            if self.cadence is not None:
                c = renorm_scale(self.state, self.preset, self.age_s)
                if c is not None:
                    W = W * c
                del c
            del f
        W = W * self.state.gamma                      # step 7
        self._W_eff = W
        return W

    def free_transient(self) -> None:
        """
        Release everything that can be regenerated from (seed, preset).

        Called after the effective weight is materialised: `nu` is a
        full-size per-cell tensor used only to build the drift factor, and
        `W_chip` is only needed to rebuild `_W_eff` when age or cadence
        changes.  Both are dropped for a run that never changes age
        mid-flight, which is every Layer-A cell.

        `R` (tile RMS) and `full_scale` (tile maximum) go too.  program_chip
        returns both broadcast back to the WEIGHT'S SHAPE, and nothing reads
        either after programming -- so until 2026-09-23 every layer carried
        two dead weight-sized copies, 32 GB on an 8B model, which is what
        kept the 7-9B models off the 40 GB cards (LAB_RECORD E9).
        """
        if self.state is not None and self._W_eff is not None:
            self.state.nu = None
            self.state.pcm_tiles = None       # aihwkit_pcm law only
            self.state.W_chip = self._W_eff
            self.state.gamma = torch.ones(1, device=self._W_eff.device,
                                          dtype=self._W_eff.dtype)
            self.state.R = None
            self.state.full_scale = None
            self._collapsed = True

    # --- Converter full scales -------------------------------------
    #
    # The two converters are NOT symmetric, and this section used to claim
    # they were.  Read the two docstrings below together.
    #
    # The INPUT side may legitimately set its range per vector: the scale is
    # computed in the digital domain, from a vector the hardware already
    # holds, before anything is converted.  That is exactly what per-token
    # dynamic activation scaling does in digital INT8 inference.
    #
    # The OUTPUT side may not.  An ADC's reference is a physical voltage
    # fixed in advance; it cannot be derived from the analog value being
    # digitised, because that value is not known until after conversion.
    # Doc 2 §2.4 specifies a frozen per-tile FS calibrated from a fixed
    # 32-probe-input set, and `freeze_adc_fs` implements it.  When no
    # calibration has been performed the running max is used instead --
    # which is an ORACLE, is more forgiving than any real converter, and
    # makes any threshold measured under it a LOWER BOUND on the resolution
    # real hardware would need.  See LAB_RECORD §E5.

    def _dac_fs(self, x: torch.Tensor) -> torch.Tensor:
        """
        DAC full scale, PER INPUT VECTOR (last dim), not per tensor.

        A DAC drives one input vector into the crossbar at a time, so its
        range is naturally set per vector -- the same choice real INT8
        inference makes for activations, and for the same reason.

        Activations are far more heavy-tailed than weights (measured crest
        factor 35-84 on SmolLM2 MLP inputs, against ~4 for a Gaussian), and
        a single per-TENSOR scale hands most of the 8-bit range to one
        outlier token.  Measured on next-token logits: per-tensor 8-bit
        gives KL 1.51 and flips the argmax; per-row gives KL 0.034 and
        preserves it.  Compounded over 225 layers the per-tensor version
        collapsed the SRAM control -- a preset with NO analog weight error
        -- to 1.6% accuracy, which would have been reported as a result.
        """
        return x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)

    # E20 item 4: `_forward_realistic` never sets the static bound, so
    # static / static_tensor under the realistic periphery would silently
    # run the frozen/dynamic reference while being labelled static.  Refuse
    # the combination at configuration time (every other one is untouched).
    @property
    def adc_fs_static(self):
        return self._adc_fs_static

    @adc_fs_static.setter
    def adc_fs_static(self, v) -> None:
        if v and self.periphery == "realistic":
            raise ValueError(
                "--adc_fs static / static_tensor is not implemented for "
                "periphery='realistic' (the per-K-tile ADC never applies "
                "the static bound, so the run would silently use the "
                "frozen/dynamic reference); use the ideal periphery or "
                "adc_fs dynamic|frozen")
        self._adc_fs_static = v

    def static_adc_fs(self, x: torch.Tensor) -> torch.Tensor:
        """
        AIHWKit-Lightning's ADC bound, for the cross-check (LAB_RECORD N3).

        Their rule (aihwkit_lightning torch_linear.py v1.0.1, `out_bound`):
        the converter range is a STATIC worst case computed from the
        operands, `input_range * out_bound * max|W|`, with out_bound = 1
        here (our choice; their default 0 is rejected once output
        quantisation is on).  Nothing is calibrated and nothing is observed:
        the reference follows the DAC range of the current vector, so it is
        neither our frozen reference nor our dynamic oracle -- it cannot
        see the output it is about to digitise, which is what made the
        dynamic fallback physically unrealisable (E5).

        GRANULARITY (correction of 2026-09-29, C-R15 / N3).  `--adc_fs
        static` (adc_fs_static True or "column") takes max|W| PER OUTPUT
        COLUMN.  That matches aihwkit-lightning only under their
        per-channel weight clipping; their DEFAULT (clip.type NONE) takes
        max|W| over the WHOLE weight tensor, a looser bound (at out_bound 1
        on Qwen2.5-7B: 39.1 % of outputs clipped per column vs 0.33 % per
        tensor, C-R15 iv).  The column rule is therefore NOT "their rule"
        in its default configuration.  The per-tensor default is available
        as `--adc_fs static_tensor` (adc_fs_static "tensor"), opt-in; the
        column rule is unchanged, bit for bit (gate G29).

        Returned per output column (a scalar per vector under "tensor"),
        broadcast over the vector dimension.
        """
        w = self.state.W_chip if self.state is not None else self.weight_ideal
        if self.adc_fs_static == "tensor":
            wmax = w.detach().abs().amax().clamp(min=1e-12)        # per tensor
        else:
            wmax = w.detach().abs().amax(dim=1).clamp(min=1e-12)   # per column
        return (self._dac_fs(x) * wmax).clamp(min=1e-12)

    def _adc_fs(self, y: torch.Tensor) -> torch.Tensor:
        """
        ADC full scale.

        Frozen per tile when `freeze_adc_fs` has run (Doc 2 §2.4), in which
        case over-range outputs CLIP -- `quantize_uniform` clamps to the
        representable band, which is what a real converter does.

        Falls back to the per-output-vector running max otherwise.  That
        fallback is the historical behaviour and is retained so every run
        produced before this change reproduces bit-for-bit, but it is not
        physically realisable; see the section comment above.
        """
        if self._fs_static is not None:
            return self._fs_static
        if self._fs_adc is not None:
            return self._fs_adc
        return y.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)

    # --- Doc 2 §2.4 fab-time ADC calibration ------------------------

    def begin_fs_calibration(self, pct: Optional[float] = None) -> None:
        """
        Observe the analog output swing instead of digitising it.

        `pct` decides what is observed, and it must be fixed HERE rather than
        at freeze time: the statistic is taken over the output distribution
        as it streams past, which is not recoverable from a running maximum.

          None  -- per-column maximum.  Nothing ever clips, but one outlier
                   output sets that column's reference permanently.
          99.9  -- per-column 99.9th percentile over the probe outputs.  A
                   small fraction clips in exchange for spending the range
                   where the mass actually is.
        """
        self._fs_calibrating = True
        self._fs_accum = None
        self._fs_adc = None
        self._fs_pct = pct
        # Realistic periphery: per (K-tile, column) streaming top-k.
        self._fs_adc_tiles = None
        self._cal_buf = None
        self._cal_rows = 0
        self.cal_clamped = False

    def freeze_adc_fs(self, tile: int = DEFAULT_TILE) -> None:
        """
        Collapse the observed swing to one reference per tile and freeze it.

        Doc 2 §2.4 puts the full scale per TILE, not per column and not per
        layer: one ADC serves a tile's columns, so the tile's worst-case
        output sets the reference its columns share.  A per-column reference
        would be a finer calibration than the hardware has; a single
        per-layer scalar would be coarser.

        The columns of a tile share one ADC, so the tile takes the MAX of
        its columns' references: anything less and the hottest column clips
        against a reference calibrated for a quieter neighbour.  Outliers in
        TIME are handled by `pct` in begin_fs_calibration; outliers in SPACE
        are a physical constraint and cannot be.
        """
        self._fs_calibrating = False
        if self.periphery == "realistic":
            self._freeze_realistic()
            return
        if self._fs_accum is None:
            return
        per_col = self._fs_accum
        fs = torch.empty_like(per_col)
        for j0 in range(0, per_col.shape[0], tile):
            j1 = min(j0 + tile, per_col.shape[0])
            fs[j0:j1] = per_col[j0:j1].max()
        self._fs_adc = fs.clamp(min=1e-12)
        self._fs_accum = None

    # --- Doc 2 §2.6 steps 8-11 --------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.state is None or self.preset is None:
            # Un-programmed: exact digital path.  Gate G1 requires this to
            # be bit-identical to nn.Linear.  Under clone_ideal=False the
            # borrowed source IS the base module's weight, so this stays
            # bit-identical rather than merely close.
            W0 = (self.weight_ideal if self.weight_ideal is not None
                  else self._weight_src)
            if self._observing:
                xo = self._rot(x) if self.rot_block else x
                m = xo.detach().abs().reshape(-1, xo.shape[-1]).amax(0).float()
                self._xmax = m if self._xmax is None else \
                    torch.maximum(self._xmax, m)
            return nn.functional.linear(x, W0, self.bias_ideal)

        p = self.preset
        self._access_count += 1
        if (self.cadence is not None
                and self._access_count - self._last_renorm_at >= self.cadence):
            self._last_renorm_at = self._access_count
            self._W_eff = None

        W = self._effective_weight()

        # WP4 rotation: the digital periphery applies H to the input before
        # the DAC; the array already holds W Hᵀ (see program()).
        if self.rot_block:
            x = self._rot(x)
        if self._s is not None:
            # NORA: the digital periphery divides by s before the DAC; the
            # array holds W diag(s), so the product is unchanged.
            x = (x / self._s.to(x.dtype)).contiguous()

        if self._fused_applies(x, W):
            fn = (self._forward_realistic_fused
                  if self.periphery == "realistic" else self._forward_fused)
            if self._graph_applies(x, p):
                return self._forward_graphed(x, W, p, fn)
            return fn(x, W, p)

        if self.periphery == "realistic":
            return self._forward_realistic(x, W, p)

        # Input DAC (part of step 8's analog interface).
        #
        # Doc 2 §2.4: "per-tile full-scale FS frozen at programming time
        # (FS calibrated from a fixed 32-probe-input set -- fab-time
        # calibration, not training)".  The full scale is therefore a
        # CALIBRATED CONSTANT, not this tensor's own max.
        #
        # The distinction is not academic.  Activations are far more
        # heavy-tailed than weights (measured crest factor 35-84 on
        # SmolLM2 MLP inputs, against ~4 for a Gaussian), so setting FS
        # from the running max spends almost the whole 8-bit range on one
        # outlier and leaves typical activations under 2 effective bits.
        # Compounded over 225 layers that alone collapsed the SRAM control
        # to 1.6% accuracy -- a "no analog weight error" row producing
        # garbage, which would have been read as a real result.
        # AIHWKit's static ADC bound is computed from the operands, before
        # the DAC quantises (their order); "static" therefore never sees y.
        self._fs_static = (self.static_adc_fs(x) if self.adc_fs_static
                           else None)
        if p.b_dac and p.b_dac < 16:
            x = quantize_uniform(x, p.b_dac, full_scale=self._dac_fs(x))

        y = nn.functional.linear(x, W, None)          # step 8: analog MAC

        # step 9: read noise.  sigma_read * ||x||_2, per output row, per
        # access -- a property of the INPUT (Doc 2 §2.3).
        sr = read_sigma(p, self.age_s)
        if sr > 0:
            xnorm = x.detach().flatten(0, -2).norm(dim=-1, keepdim=True) \
                if x.dim() > 1 else x.detach().norm()
            if x.dim() > 1:
                xnorm = xnorm.reshape(*x.shape[:-1], 1)
            y = y + self._read_noise(y) * (sr * xnorm)

        # Fab-time ADC calibration (Doc 2 §2.4): record the analog output
        # swing these probes produce and pass it through undigitised.  The
        # reference cannot be derived from the value being converted, so it
        # has to be measured once, beforehand, on the programmed array.
        if self._fs_calibrating:
            flat = y.detach().abs().reshape(-1, y.shape[-1])
            if getattr(self, "_fs_pct", None) is None:
                obs = flat.amax(dim=0)
            else:
                # Per-column quantile over this pass's outputs.  Taken here,
                # not at freeze time: a running maximum cannot be turned back
                # into a percentile of the distribution it summarised.
                obs = torch.quantile(flat.float(), self._fs_pct / 100.0,
                                     dim=0).to(flat.dtype)
            self._fs_accum = (obs if self._fs_accum is None
                              else torch.maximum(self._fs_accum, obs))
        # step 10: ADC quantize over the tile full scale.
        elif p.b_adc and p.b_adc < 16:
            y = quantize_uniform(y, p.b_adc, full_scale=self._adc_fs(y))

        # step 11: digital -- calibration scale, then bias
        if self._calibration is not None:
            y = y * self._calibration
        if self.bias_ideal is not None:
            y = y + self.bias_ideal
        return y

    # --- Fused implementation (LAB_RECORD E9) ------------------------
    #
    # The same computation as forward() / _forward_realistic(), with each
    # converter stage done by one kernel.  What stays in PyTorch is exactly
    # what the kernel could not reproduce bit for bit: the matmul, the
    # L2 norm that scales the read noise (its summation order matters),
    # and the random draws (same generator, same shapes, same order).

    def _fused_applies(self, x: torch.Tensor, W: torch.Tensor) -> bool:
        if NoisyLinear.impl == "reference":
            return False
        dt = x.dtype
        if not (x.is_cuda and x.dim() >= 2 and x.is_contiguous()
                and dt in (torch.float32, torch.bfloat16) and W.dtype == dt):
            return False
        if self._fs_calibrating or self._calibration is not None:
            return False
        # The fused kernel takes one reference per output ROW; the static
        # bound (N3) is per output COLUMN, so that path stays on the
        # reference implementation.
        if self.adc_fs_static:
            return False
        for t in (self.bias_ideal, self._fs_adc,
                  getattr(self, "_fs_adc_tiles", None)):
            if t is not None and t.dtype != dt:
                return False
        return _fused.available()

    # --- Decode-step CUDA graphs (E22; see the module-level note) -------

    def _graph_applies(self, x: torch.Tensor, p: Preset) -> bool:
        if not decode_graphs_wanted() or torch.is_grad_enabled():
            return False
        if x.numel() // x.shape[-1] > _GRAPH_MAX_ROWS:
            return False
        if x.data_ptr() % _GRAPH_ALIGN:
            return False
        if read_sigma(p, self.age_s) > 0 and (
                self._read_gen is None or self._read_gen.device != x.device):
            return False           # first draw creates the generator eagerly
        return not torch.cuda.is_current_stream_capturing()

    def _graph_deps(self, W: torch.Tensor, p: Preset) -> tuple:
        """Everything a captured forward read on the host side.  Tensors
        and objects are compared by identity (and kept alive by the entry,
        so an identical address cannot be reused by a different tensor);
        scalars by value."""
        return (W, getattr(self, "_fs_adc_tiles", None), self._fs_adc,
                self.bias_ideal, self._read_gen, p, self.age_s,
                self.k_tile, self.periphery,
                os.environ.get("MAS_STAGE_LAYOUT", ""),
                os.environ.get("MAS_TILE_STAGE", ""))

    @staticmethod
    def _same_deps(a: tuple, b: tuple) -> bool:
        return len(a) == len(b) and all(
            (x is y) if (isinstance(x, (torch.Tensor, torch.Generator, Preset))
                         or isinstance(y, (torch.Tensor, torch.Generator,
                                           Preset)))
            else (x == y) for x, y in zip(a, b))

    def _forward_graphed(self, x: torch.Tensor, W: torch.Tensor, p: Preset,
                         fn) -> torch.Tensor:
        key = (tuple(x.shape), x.dtype)
        deps = self._graph_deps(W, p)
        e = self._graphs.get(key)
        if e is None or not self._same_deps(e.deps, deps):
            self._graphs = {}                      # one live graph per layer
            for attempt in (0, 1):
                try:
                    e = self._capture(x, W, p, fn, deps)
                    break
                except torch.OutOfMemoryError:
                    # The allocator cannot release cached blocks while a
                    # capture is underway, so under a memory cap a cache
                    # left full by calibration or a prefill can fail a
                    # capture.  A failed capture executed nothing and moved
                    # no generator (its draws only advance the graph-local
                    # offset), so release the cache and retry once, then
                    # run this call eagerly -- the same result (G34e).
                    e = None
                    torch.cuda.empty_cache()
            if e is None:
                self.n_graph_fallbacks += 1
                return fn(x, W, p)
            self._graphs[key] = e
            self.n_graph_captures += 1
        e.xs.copy_(x)
        e.graph.replay()
        return e.ys.clone()

    def _capture(self, x: torch.Tensor, W: torch.Tensor, p: Preset, fn,
                 deps: tuple) -> "_DecodeGraph":
        stream, pool = _graph_stream_pool(x.device)
        xs = torch.empty_like(x, memory_format=torch.contiguous_format)
        g = torch.cuda.CUDAGraph()
        if self._read_gen is not None:
            g.register_generator_state(self._read_gen)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            g.capture_begin(pool=pool)
            try:
                ys = fn(xs, W, p)
            finally:
                g.capture_end()
        torch.cuda.current_stream(x.device).wait_stream(stream)
        return _DecodeGraph(g, xs, ys, deps)

    def _forward_fused(self, x: torch.Tensor, W: torch.Tensor,
                       p: Preset) -> torch.Tensor:
        if p.b_dac and p.b_dac < 16:                      # DAC, per vector
            x = _fused.row_stage(x, bits=p.b_dac)
        y = nn.functional.linear(x, W, None)              # step 8
        sr = read_sigma(p, self.age_s)
        noise = xnorm = None
        if sr > 0:                                        # step 9
            xnorm = x.detach().flatten(0, -2).norm(dim=-1, keepdim=True)
            noise = self._read_noise(y)
        bits = p.b_adc if (p.b_adc and p.b_adc < 16) else 0
        # steps 9-11 in one launch: noise, ADC (frozen per column, or the
        # per-vector oracle), bias.
        return _fused.row_stage(y, noise, xnorm, sr, bits, self._fs_adc,
                                None, self.bias_ideal)

    def _forward_realistic_fused(self, x: torch.Tensor, W: torch.Tensor,
                                 p: Preset) -> torch.Tensor:
        if p.b_dac and p.b_dac < 16:
            x = _fused.row_stage(x, bits=p.b_dac)
        sr = read_sigma(p, self.age_s)
        bits = p.b_adc if (p.b_adc and p.b_adc < 16) else 0
        K = x.shape[-1]
        kt = self.k_tile
        n_t = (K + kt - 1) // kt
        frozen = getattr(self, "_fs_adc_tiles", None)
        if (1 < n_t <= _fused.MAX_TILES and (bits == 0 or frozen is not None)
                and x.numel() // K <= _GRAPH_MAX_ROWS
                and os.environ.get("MAS_STAGE_LAYOUT", "") != "row"
                and _fused.tiles_wanted()):
            # Decode shapes (E22): the same products, draws (same generator,
            # same order) and norms, then every tile's converter stage and
            # the digital accumulation in ONE launch instead of n_t
            # (convert.cu tiles_stage; bit-identical, gate G15f).
            ys, ns, xn = [], [], []
            for t in range(n_t):
                k0, k1 = t * kt, min((t + 1) * kt, K)
                xt = x[..., k0:k1]
                ys.append(nn.functional.linear(xt, W[:, k0:k1], None))
                if sr > 0:
                    ns.append(self._read_noise(ys[-1]))
                    xn.append(xt.detach().norm(dim=-1, keepdim=True))
            return _fused.tiles_stage(ys, ns if sr > 0 else None,
                                      xn if sr > 0 else None, sr, bits,
                                      frozen if bits else None,
                                      self.bias_ideal)
        y = None
        for t in range(n_t):
            k0, k1 = t * kt, min((t + 1) * kt, K)
            xt = x[..., k0:k1]
            yt = nn.functional.linear(xt, W[:, k0:k1], None)
            noise = xnorm = None
            if sr > 0:
                noise = self._read_noise(yt)
                xnorm = xt.detach().norm(dim=-1, keepdim=True)
            # Noise, this tile's ADC, digital accumulation into y, and --
            # after the last tile -- the bias, in one launch.
            y = _fused.row_stage(
                yt, noise, xnorm, sr, bits,
                frozen[t] if frozen is not None else None, y,
                self.bias_ideal if t == n_t - 1 else None)
        return y

    # --- Realistic periphery (WP1) ----------------------------------
    #
    # The ideal path above computes the whole dot product and digitises it
    # with ONE converter.  An analog array cannot: a crossbar holds at most
    # k_tile (256) input rows, so a layer with K inputs occupies ceil(K/256)
    # tiles in the input dimension, each tile's column currents are
    # digitised by that tile's own ADCs, and the partial sums are added in
    # the digital domain.  Three things change as a result:
    #
    #   * quantisation error enters once per K-tile, not once per layer;
    #   * each partial sum spans a smaller range than the full sum, so a
    #     fixed-width ADC resolves it more finely;
    #   * read noise scales with the norm of the tile's own input slice.
    #
    # The ADC reference is per (K-tile, column), matching arrays with one
    # ADC per column (HERMES).  It is frozen from a calibration pass
    # (begin_fs_calibration / freeze_adc_fs).  Without calibration the
    # reference falls back to the per-vector, per-tile maximum -- still an
    # oracle, and recorded as adc_fs=dynamic in the registry.

    def _forward_realistic(self, x: torch.Tensor, W: torch.Tensor,
                           p: Preset) -> torch.Tensor:
        if p.b_dac and p.b_dac < 16:
            x = quantize_uniform(x, p.b_dac, full_scale=self._dac_fs(x))
        sr = read_sigma(p, self.age_s)
        K = x.shape[-1]
        kt = self.k_tile
        n_t = (K + kt - 1) // kt
        frozen = getattr(self, "_fs_adc_tiles", None)
        y = None
        for t in range(n_t):
            k0, k1 = t * kt, min((t + 1) * kt, K)
            xt = x[..., k0:k1]
            yt = nn.functional.linear(xt, W[:, k0:k1], None)
            if self._fs_calibrating:
                # Calibration pass (E22, memory only): the same operations
                # IN PLACE -- noise * scale into the noise buffer, the sum
                # into yt, the tile into y.  An in-place elementwise op is
                # the same kernel with the same rounding as its out-of-place
                # form; it only skips the temporaries, which at the LM head
                # are each tokens x vocabulary (2.6 GiB on Qwen3.5-0.8B).
                if sr > 0:
                    yt.add_(self._read_noise(yt).mul_(
                        sr * xt.detach().norm(dim=-1, keepdim=True)))
                self._cal_observe(t, n_t, yt)
                y = yt if y is None else y.add_(yt)
                continue
            if sr > 0:
                yt = yt + self._read_noise(yt) * (
                    sr * xt.detach().norm(dim=-1, keepdim=True))
            if p.b_adc and p.b_adc < 16:
                fs = (frozen[t] if frozen is not None else
                      yt.detach().abs().amax(dim=-1, keepdim=True)
                      .clamp(min=1e-12))
                yt = quantize_uniform(yt, p.b_adc, full_scale=fs)
            y = yt if y is None else y + yt
        if self._calibration is not None:
            y = y * self._calibration
        if self.bias_ideal is not None:
            y = y + self.bias_ideal
        return y

    # Elements per column chunk of the calibration top-k (E22).
    _CAL_CHUNK = 1 << 25

    def _cal_observe(self, t: int, n_t: int, yt: torch.Tensor) -> None:
        """
        Keep, per (K-tile, column), the largest `_cal_k` |outputs` seen.

        A percentile of the calibration outputs is then read off these at
        freeze time, exactly, as long as the percentile's rank from the top
        is at most `_cal_k`.  Streaming top-k rather than storing every
        output: the LM head alone would otherwise hold tokens x vocabulary
        values per tile.
        """
        flat = yt.detach().reshape(-1, yt.shape[-1])
        rows, cols = flat.shape
        if self._cal_buf is None:
            self._cal_buf = [None] * n_t
        if t == 0:
            self._cal_rows += rows
        k = min(self._cal_k, rows)
        # Top-k per column, in column chunks, in the tensor's own dtype, and
        # only then widened to fp32 (E22).  Exactly the values the former
        # `abs().float().topk(k, dim=0)` returned: the columns are
        # independent, |.| is exact, and bf16 -> fp32 is exact and
        # order-preserving, so the k largest values (sorted) are the same
        # numbers.  It avoids an fp32 copy of the whole tile output --
        # 5.2 GiB at Qwen3.5-0.8B's LM head, the C1q08 OOM.
        step = max(1, self._CAL_CHUNK // max(rows, 1))
        if step >= cols:
            top = flat.abs().topk(k, dim=0).values.float()
        else:
            top = torch.cat([flat[:, c0:c0 + step].abs().topk(k, dim=0)
                             .values.float()
                             for c0 in range(0, cols, step)], 1)
        buf = self._cal_buf[t]
        if buf is not None:
            top = torch.cat([buf, top], 0)
            top = top.topk(min(self._cal_k, top.shape[0]), dim=0).values
        self._cal_buf[t] = top

    def _freeze_realistic(self) -> None:
        """Per (K-tile, column) reference at the requested percentile."""
        import math
        if not self._cal_buf or self._cal_rows == 0:
            return
        pct = getattr(self, "_fs_pct", None)
        # round() before ceil(): (1 - 99/100) * 1000 is 10.000000000000009
        # in floating point, and a bare ceil() would read the 11th value.
        rank = 1 if pct is None else max(
            1, math.ceil(round((1.0 - pct / 100.0) * self._cal_rows, 6)))
        if rank > self._cal_k:
            # The exact percentile lies below the retained top-k; use the
            # smallest retained value, which OVERestimates the reference
            # (clips less).  Recorded, not silent.
            self.cal_clamped = True
        tiles = []
        for buf in self._cal_buf:
            idx = min(rank, buf.shape[0]) - 1
            tiles.append(buf[idx].clamp(min=1e-12))
        dt = self._W_eff.dtype if self._W_eff is not None else torch.float32
        self._fs_adc_tiles = torch.stack(tiles).to(dt)
        self._cal_buf = None

    def extra_repr(self) -> str:
        pid = self.preset.preset_id if self.preset else "unprogrammed"
        return (f"in={self.in_features}, out={self.out_features}, "
                f"preset={pid}, age={self.age_s}, cadence={self.cadence}")
