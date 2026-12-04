"""
wrapper.py -- map a HuggingFace model onto NoisyLinear.

Manual Appendix B: "Model wrapper must map: all block nn.Linear +
embeddings + LM head; LayerNorm/RoPE untouched."

Manual §2.3: "Noise applied to all nn.Linear in transformer blocks, plus
embeddings and LM head (policy ablation excluding head = P2-tier extra)."

Scoping caveat carried over from the existing study
───────────────────────────────────────────────────
Qwen3.5-9B is a vision-language model: its text decoder lives under
`model.language_model.*` beside a ViT tower (`model.visual.*`) and a
multi-token-prediction head (`mtp.*`).  Neither takes part in a text-only
GSM8K workload, and `mtp.layers.0.mlp.down_proj` would be misread as
transformer block 0.  `is_language_tower` keeps injection inside the
decoder that actually runs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .noisy_linear import NoisyLinear
from .primitives import AGE_SECONDS, Preset, rho_W

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def is_language_tower(name: str) -> bool:
    """Exclude vision towers and MTP heads from the text-only workload."""
    if name.startswith("model.visual.") or ".visual." in name:
        return False
    if name.startswith("mtp.") or ".mtp." in name:
        return False
    return True


def block_index_from_name(name: str) -> int:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else -1


def is_lm_head(name: str) -> bool:
    return name.endswith("lm_head") or name.endswith("output_projection")


# Placement classes for the digital/analog partition (--digital_modules).
MODULE_CLASSES = ("head", "attn_full", "attn_linear", "linear_gates", "mlp")


def module_class(name: str) -> str:
    """
    Which placement class a linear layer belongs to.

      head          the output projection to the vocabulary
      linear_gates  a linear-attention layer's decay/write-strength gate
                    projections (Qwen3.5 Gated DeltaNet: in_proj_a,
                    in_proj_b).  They are tiny (16-32 outputs) but set how
                    the recurrent state is updated at every token, so they
                    get their own class: analog error there feeds the state
                    directly.
      attn_linear   every other projection of a linear-attention layer
      attn_full     q/k/v/o of a softmax attention layer
      mlp           the feed-forward block

    The head is identified structurally -- a linear layer outside any
    numbered block -- not by suffix.  LLaDA names its head
    `model.transformer.ff_out`, the same suffix as the feed-forward output
    of every block, so a suffix test (is_lm_head) never matches it; the
    older exclude_head option was therefore a silent no-op on LLaDA.
    """
    if block_index_from_name(name) < 0 and not re.search(r"\.blocks\.\d+\.",
                                                           name):
        return "head"
    if ".linear_attn." in name:
        if name.endswith(("in_proj_a", "in_proj_b")):
            return "linear_gates"
        return "attn_linear"
    if (".self_attn." in name or ".attention." in name
            or name.endswith(("q_proj", "k_proj", "v_proj", "o_proj",
                              "attn_out"))):
        return "attn_full"
    return "mlp"


@dataclass
class WrapReport:
    n_linear: int
    n_embedding: int
    n_head: int
    blocks: list[int]
    skipped: list[str]


class AnalogModel:
    """
    Installs NoisyLinear over a loaded model, and drives the chip contract
    across every injected layer at once.

    Used as a context manager so the original modules are always restored,
    including on exception -- a half-noised model left behind would
    silently contaminate every subsequent condition in the same process.
    """

    def __init__(self, model: nn.Module, exclude_head: bool = False,
                 exclude_embeddings: bool = False,
                 clone_ideal: bool = True,
                 digital_modules: str = "",
                 periphery: str = "ideal",
                 rotate: str = "none",
                 read_seed: int = 0,
                 rescale: str = "none",
                 adc_fs_static: bool = False) -> None:
        self.model = model
        self.exclude_head = exclude_head
        self.exclude_embeddings = exclude_embeddings
        # Module classes that stay digital (see module_class).  Validated
        # here so a typo fails loudly instead of silently keeping every
        # layer analog.
        self.digital_modules = {m for m in digital_modules.split(",") if m}
        bad = self.digital_modules - set(MODULE_CLASSES)
        if bad:
            raise ValueError(f"unknown module class(es) {sorted(bad)}; "
                             f"expected a subset of {MODULE_CLASSES}")
        if periphery not in ("ideal", "realistic"):
            raise ValueError(f"periphery must be ideal|realistic, "
                             f"not {periphery!r}")
        if rotate not in ("none", "hadamard"):
            raise ValueError(f"rotate must be none|hadamard, not {rotate!r}")
        self.periphery = periphery
        if adc_fs_static and periphery == "realistic":
            raise ValueError(
                "adc_fs static / static_tensor is not implemented for "
                "periphery='realistic' (it would silently use the "
                "frozen/dynamic reference); see E20 item 4")
        # N3: AIHWKit's static ADC bound instead of our calibrated/dynamic
        # reference (cross-check only).
        self.adc_fs_static = adc_fs_static
        self.rotate = rotate
        # NORA rescaling: "none" or "smooth<lambda>", e.g. "smooth0.5".
        if rescale != "none" and not re.fullmatch(r"smooth(0(\.\d+)?|1(\.0+)?)", rescale):
            raise ValueError(f"rescale must be none|smooth<lambda in [0,1]>, not {rescale!r}")
        self.rescale = rescale
        self.read_seed = int(read_seed)
        # See NoisyLinear.__init__: False borrows the base weights instead
        # of copying them, halving the standing footprint.  Required for
        # the 8-9B models on a 40 GB card; pair it with streaming=True.
        self.clone_ideal = clone_ideal
        self.layers: dict[str, NoisyLinear] = {}
        self._originals: dict[str, nn.Module] = {}
        self.report: Optional[WrapReport] = None

    # --- install / restore ------------------------------------------

    def __enter__(self) -> "AnalogModel":
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.restore()

    def _set_module(self, name: str, new: nn.Module) -> None:
        parts = name.split(".")
        parent = self.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new)

    def install(self) -> WrapReport:
        n_lin = n_emb = n_head = 0
        blocks: set[int] = set()
        skipped: list[str] = []

        targets: list[tuple[str, nn.Module]] = []
        for name, mod in self.model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if not is_language_tower(name):
                skipped.append(name)
                continue
            if is_lm_head(name) and self.exclude_head:
                skipped.append(name)
                continue
            if module_class(name) in self.digital_modules:
                skipped.append(name)
                continue
            targets.append((name, mod))

        for name, mod in targets:
            self._originals[name] = mod
            nl = NoisyLinear(mod, name=name, clone_ideal=self.clone_ideal,
                             periphery=self.periphery, rotate=self.rotate)
            nl.read_seed = self.read_seed
            nl.adc_fs_static = self.adc_fs_static
            nl.to(mod.weight.device)
            self._set_module(name, nl)
            self.layers[name] = nl
            if is_lm_head(name):
                n_head += 1
            else:
                n_lin += 1
            b = block_index_from_name(name)
            if b >= 0:
                blocks.add(b)

        self.report = WrapReport(n_linear=n_lin, n_embedding=n_emb,
                                 n_head=n_head, blocks=sorted(blocks),
                                 skipped=skipped)
        return self.report

    def restore(self) -> None:
        for name, mod in self._originals.items():
            self._set_module(name, mod)
        self._originals.clear()
        self.layers.clear()
        if getattr(self, "consumed", False):
            # The original weights were freed (program(consume_originals)):
            # the modules are back in place but empty, so the model must
            # be reloaded before any further use.
            self.model._mas_consumed = True

    # --- chip contract, fanned out ----------------------------------

    def program(self, seed: int, preset: Preset,
                streaming: bool = False,
                age=None, cadence: Optional[int] = None,
                consume_originals: bool = False) -> None:
        """
        One chip.  Every layer gets a DISTINCT stream derived from the chip
        seed and the layer name, so two layers of the same shape do not
        receive identical programming noise -- which they would if the seed
        alone were reused, producing an unphysical correlation across the
        whole network.

        `streaming` programs and finalizes ONE LAYER AT A TIME, and is
        required for the 8-9B models.  program_chip() allocates several
        weight-sized temporaries (tile RMS, tile max, bit slices, the
        noise draw); doing that for every layer before any is collapsed
        needs several times the model's own footprint, which OOMs an 80 GB
        card on an 18 GB model.  Streaming keeps the peak at one layer's
        worth of temporaries.

        In streaming mode age and cadence must be supplied here, because
        the effective weight is materialised immediately and cannot be
        rebuilt afterwards.

        `consume_originals` (streaming, clone_ideal=False only) also frees
        each ORIGINAL weight as soon as its layer is programmed and its
        rho_W taken.  Without it the originals stay alive in
        `_originals` for restore(), so an 8B model holds two full weight
        sets (originals + programmed) for the whole cell -- 32 GB for
        LLaDA-8B, which does not fit a 40 GB card.  With it the standing
        footprint is ONE weight set.  The programmed weights, rho_W and
        every output are bit-identical either way (LAB_RECORD E9); the
        price is that the model cannot be restored afterwards, which the
        drop_ideal flow never does (it reloads the model per chip).
        A weight that shares storage with anything still in the model
        (a tied LM head) is left alone.
        """
        import hashlib
        import torch as _t

        from .primitives import AGE_SECONDS as _AGES
        secs = (_AGES.get(age, age) if isinstance(age, str) else age)

        if consume_originals and not (streaming and not self.clone_ideal):
            raise ValueError("consume_originals needs streaming=True and "
                             "clone_ideal=False")
        keep: set = set()
        if consume_originals:
            # Storage still referenced from inside the model (e.g. the
            # embedding a tied LM head shares) must survive.
            for t in list(self.model.parameters()) + list(self.model.buffers()):
                keep.add(t.untyped_storage().data_ptr())
        self.n_consumed = 0

        for name, layer in self.layers.items():
            h = hashlib.sha256(f"{seed}:{name}".encode()).digest()
            layer.program(int.from_bytes(h[:4], "big"), preset)
            if streaming:
                layer.set_age(secs)
                layer.set_cadence(cadence)
                # Collapse to the effective weight now and release the
                # per-cell drift tensor and the pristine copy.
                layer.finalize(drop_ideal=True)
                if consume_originals:
                    w = self._originals[name].weight
                    if w.untyped_storage().data_ptr() not in keep:
                        w.data = w.data.new_empty(0)
                        self.n_consumed += 1
        if consume_originals:
            self.consumed = True
        if streaming:
            _t.cuda.empty_cache()

    def calibrate_rescale(self, probe_fn) -> int:
        """
        NORA (Hou et al., DATE 2025): observe per-input-channel max|x| on
        the DIGITAL path over a calibration set, then set every layer's
        s = max|x|^lam / max|w|^(1-lam).  Must run BEFORE program(), which
        folds s into the programmed weights.  Returns layers calibrated.
        """
        lam = float(self.rescale[len("smooth"):])
        for layer in self.layers.values():
            layer.begin_rescale_observation()
        try:
            probe_fn()
        finally:
            for layer in self.layers.values():
                layer._observing = False
        for layer in self.layers.values():
            layer.finish_rescale(lam)
        return sum(1 for l in self.layers.values() if l._s is not None)

    def set_age(self, age) -> None:
        secs = AGE_SECONDS.get(age, age) if isinstance(age, str) else age
        for layer in self.layers.values():
            layer.set_age(secs)

    def finalize(self, drop_ideal: bool = False) -> None:
        """
        Materialise every layer's effective weight and free the rest.

        `drop_ideal` releases the pristine weights too, which is required
        for the 8-9B models: holding ideal + chip + gamma + nu + effective
        is ~5 weight-sized copies, and 18 GB of weights becomes ~90 GB.
        rho_W is cached per layer before the drop, so §2.7 reporting is
        unaffected.  After a drop the model must be reloaded for the next
        chip rather than re-program()ed (§9.3's OOM contingency, which
        explicitly allows trading reload cost for memory).
        """
        import torch as _t
        for layer in self.layers.values():
            layer.finalize(drop_ideal=drop_ideal)
        _t.cuda.empty_cache()

    def set_cadence(self, R: Optional[int]) -> None:
        for layer in self.layers.values():
            layer.set_cadence(R)

    # --- Doc 2 §2.4 fab-time ADC calibration ------------------------

    def calibrate_adc_fs(self, probe_fn, pct=None) -> int:
        """
        Freeze every layer's ADC reference from a probe forward pass.

        `probe_fn` runs the model once on the fixed probe set; Doc 2 §2.4
        specifies 32 probe inputs, chosen once and not trained on.  During
        the pass each layer observes the analog output swing its programmed
        array produces and passes it through undigitised; afterwards each
        collapses that observation to one reference per tile and freezes it.

        This has to happen AFTER programming and BEFORE generation: the
        swing depends on the chip, so a reference measured on one chip does
        not describe another.  `NoisyLinear.program` therefore drops any
        frozen reference it finds.

        Returns the number of layers calibrated, so the caller can assert
        the pass actually reached them rather than silently touching none.
        """
        for layer in self.layers.values():
            layer.begin_fs_calibration(pct=pct)
        try:
            probe_fn()
        finally:
            # Leaving a layer stuck in calibration mode would silently
            # disable its ADC for the whole run, so clear on failure too.
            for layer in self.layers.values():
                layer.freeze_adc_fs()
        return sum(1 for l in self.layers.values()
                   if l._fs_adc is not None
                   or getattr(l, "_fs_adc_tiles", None) is not None)

    # --- §2.7 reporting ---------------------------------------------

    def rho_W_global(self) -> float:
        """
        Energy-weighted composite over layers (Doc 2 §2.7).

        Weighted by ||W||_F^2 so a large projection counts for more than a
        small one -- "energy-weighted across layers" in the spec.
        """
        num = den = 0.0
        for layer in self.layers.values():
            if layer.state is None:
                continue
            r = layer.rho_W
            if r != r:                       # NaN: rho_W was never taken
                continue
            # Weight by the layer's energy.  After a streaming program the
            # pristine tensor is gone, so the effective weight stands in --
            # the two differ by rho_W itself (a few percent), which is far
            # below the resolution this weighting needs.
            ref = (layer.weight_ideal
                   if layer.weight_ideal is not None
                   else (getattr(layer, "_weight_src", None)
                         if getattr(layer, "_weight_src", None) is not None
                         else layer.state.W_chip))
            w = float(torch.linalg.norm(ref.float()) ** 2)
            num += (r ** 2) * w
            den += w
        return (num / den) ** 0.5 if den else 0.0

    def rho_W_perlayer(self) -> dict[str, float]:
        out = {}
        for n, l in self.layers.items():
            if l.state is None:
                continue
            r = l.rho_W
            if r == r:                       # skip NaN
                out[n] = r
        return out
