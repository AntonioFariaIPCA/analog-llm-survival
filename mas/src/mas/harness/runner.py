"""
runner.py -- Phase 2/3 harness: loader -> generate -> extract -> metrics.


"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from mas.noise.primitives import AGE_SECONDS, Preset          # noqa: E402
from mas.noise.wrapper import AnalogModel                     # noqa: E402

# The AM-01 termination protocol and the extraction cascade already exist
# in the study root and are shared verbatim -- two implementations of a
# frozen rule is how they drift apart.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                     "..", "..", "..", ".."))
sys.path.insert(0, _ROOT)

from analog_core import (                                     # noqa: E402
    AmendmentT2Criteria,
    completion_length,
    format_valid,
    normalize_termination,
)

AGE_TAGS = {"fresh": "fresh", "1h": "1h", "1day": "1d",
            "1month": "1mo", "1year": "1yr"}


def run_id_for(layer: str, model: str, preset: str, age: str,
               cadence: Optional[int], seed: int, variant: str = "") -> str:
    """
    Manual §3.1 run-ID scheme, plus an optional variant tag.

    `variant` is the tag from `variant_tag()`: empty for every run made
    under default settings, so every legacy run_id is reproduced byte for
    byte, and `v` + 8 hex digits otherwise.
    """
    a = AGE_TAGS.get(age, age)
    r = "never" if cadence in (None, "never") else str(cadence)
    rid = f"MAS-{layer}-{model}-{preset}-a{a}-r{r}-s{seed:04d}"
    return f"{rid}-{variant}" if variant else rid


# Settings that change results but were never part of the run_id.  The
# study worked around that by giving each variant its own layer letter
# (F, G, H, I, P7, S64 ...), which only works while someone remembers to do
# it.  Every setting introduced from 2026-09-23 on is hashed into a variant
# tag instead, so it can never collide with another cell.
#
# A setting at its default contributes nothing, so a run with every field
# at its default gets no tag and keeps its legacy run_id.  The older
# adc_fs / adc_fs_pct fields stay OUT of the hash under the ideal periphery,
# because runs that used them already carry their own layers (F-I).  Under
# the realistic periphery they are part of the hash.
VARIANT_DEFAULTS = {
    "periphery": "ideal",
    "digital_modules": "",
    "rotate": "none",
    "thinking": "default",
    "calib_subset": "",
    "read_seed": 0,
    "lin_attn": "torch",
    "rescale": "none",
    "prompt": "chat0",
    "task": "gsm8k",
}


def variant_fields(periphery: str = "ideal", digital_modules: str = "",
                   rotate: str = "none", thinking: str = "default",
                   calib_subset: str = "", adc_fs: str = "dynamic",
                   adc_fs_pct: Optional[float] = None,
                   read_seed: int = 0, lin_attn: str = "torch",
                   rescale: str = "none", prompt: str = "chat0",
                   task: str = "gsm8k", subset: str = "",
                   incoherence: str = "") -> dict:
    """The non-default settings that define a variant, canonicalised."""
    dm = ",".join(sorted(m for m in digital_modules.split(",") if m))
    v = {"periphery": periphery, "digital_modules": dm, "rotate": rotate,
         "thinking": thinking, "calib_subset": calib_subset,
         "read_seed": int(read_seed), "lin_attn": lin_attn,
         "rescale": rescale, "prompt": prompt, "task": task}
    out = {k: x for k, x in v.items() if x != VARIANT_DEFAULTS[k]}
    # The battery task spans several frozen sets; the set is part of the
    # condition (2026-09-26).  No other task hashes its subset, so every
    # earlier run_id is unchanged.
    if task == "battery":
        out["subset"] = subset
    # T5 gibberish stop (N7e, 2026-09-26): changes how aborted answers are
    # scored, so it is part of the condition.  Empty (off) for every
    # earlier run, so no earlier run_id changes.
    if incoherence:
        out["incoherence"] = incoherence
    if periphery != "ideal":
        out["adc_fs"] = adc_fs
        if adc_fs_pct is not None:
            out["adc_fs_pct"] = float(adc_fs_pct)
    return out


def variant_tag(**kw) -> str:
    """`v` + 8 hex digits of a hash of the non-default settings, or ""."""
    import hashlib
    fields = variant_fields(**kw)
    if not fields:
        return ""
    canon = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return "v" + hashlib.sha1(canon.encode()).hexdigest()[:8]


# =====================================================================
# Extraction cascade -- manual Appendix C (order fixed)
# =====================================================================

_C1 = re.compile(r"####\s*\$?(-?[0-9][0-9,]*(?:\.[0-9]+)?)")
_C2 = re.compile(r"[Aa]nswer is[:\s]*\$?(-?[0-9][0-9,]*(?:\.[0-9]+)?)")
_C3 = re.compile(r"\$?(-?[0-9][0-9,]*(?:\.[0-9]+)?)%?")
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")


def extract_answer(text: str, allow_fallback: bool = True):
    """
    Appendix C: (1) ####n -> (2) "answer is n" -> (3) last numeric token.
    Returns (value, method, format_valid).

    \\boxed{} is accepted at stage 1 alongside ####, because the frozen
    prompt (§2.2) asks every model for \\boxed{} and the manual's ####
    pattern is GSM8K's gold format rather than anything the models emit.
    Treating an explicit \\boxed{} as invalid format would call the
    prompt's own answer channel malformed.
    """
    for m in _BOXED.finditer(text):
        v = _parse(m.group(1))
        if v is not None:
            return v, "boxed", True
    m = _C1.search(text)
    if m:
        v = _parse(m.group(1))
        if v is not None:
            return v, "hash", True
    m = None
    for m in _C2.finditer(text):
        pass
    if m:
        v = _parse(m.group(1))
        if v is not None:
            return v, "answer_is", True
    if not allow_fallback:
        return None, "none", False
    hits = _C3.findall(text)
    for h in reversed(hits):
        v = _parse(h)
        if v is not None:
            return v, "last_number", False
    return None, "none", False


def _parse(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "").replace("$", "").replace("%", ""))
    except (ValueError, AttributeError):
        return None


def score(value: Optional[float], gold: str, tol: float = 1e-4) -> bool:
    if value is None:
        return False
    try:
        return abs(value - float(gold)) < tol
    except ValueError:
        return False


# =====================================================================
# Run configuration
# =====================================================================

@dataclass
class RunConfig:
    model_id: str
    model_short: str
    preset: Preset
    seed: int
    age: str = "fresh"
    cadence: Optional[int] = None
    layer: str = "A"
    n_questions: int = 500
    batch_size: int = 8
    budget_tokens: int = 512          # AM-01 T4 B_m
    assistant_prefix: str = ""
    exclude_head: bool = False
    out_root: str = "mas/artifacts"
    subset: str = "gsm8k_500_v1"
    # Release the pristine weights after programming (§9.3 OOM
    # contingency).  Required for the 8-9B models; costs a model reload
    # per chip, so it is off by default for the small ones.
    drop_ideal: bool = False

    # --- ADC full-scale regime (LAB_RECORD §E5) -----------------------
    # "dynamic" is the historical behaviour: the ADC reference is the
    # running max of the output being digitised.  That is an oracle, and
    # it is the default only so that every run made before this option
    # existed reproduces bit-for-bit.  "frozen" implements Doc 2 §2.4 --
    # a per-tile reference calibrated once from 32 probe inputs, with
    # over-range outputs clipping.
    #
    # NOTE: this does NOT appear in run_id, exactly as diffusion_steps and
    # subset do not.  A frozen run must carry its own --layer or it will
    # overwrite the dynamic cell of the same model/preset/seed.
    # "dynamic" (oracle fallback), "frozen" (calibrated), or "static"
    # (AIHWKit-Lightning's bound, cross-check N3).
    adc_fs: str = "dynamic"
    # Percentile for the frozen reference; None = maximum.
    # Like adc_fs it is NOT in the run_id, so it needs its own layer.
    adc_fs_pct: float | None = None

    # --- Diffusion (LLaDA) --------------------------------------------
    # Manual §2.2 / Doc 2 §2.8.  A diffusion run takes a FIXED number of
    # denoising steps, so it has no token budget, no EOS decision and no
    # runaway; AM-01 §1 exempts it from T2-T4 and §4 gives it a reduced
    # Degeneration Index (text metrics only).
    diffusion: bool = False
    # Which diffusion decoder: "llada" (llada_gen) or "dream" (dream_gen).
    # Fixed by the model, so not part of the run_id.
    diffusion_impl: str = "llada"
    # Dream sampling protocol (0 = greedy).  Fixed by the model key, so not
    # in the run_id: dream_7b (greedy, degenerate -- LAB_RECORD) and
    # dream_7b_t02 (authors' protocol) are different model keys.
    dream_temperature: float = 0.0
    dream_top_p: Optional[float] = None
    # Directory of saved <run_id>.partial.jsonl files to resume from
    # (discovery cells only).  Not in the run_id: a resumed cell is the
    # same cell; the registry records resumed_from.
    resume_dir: str = ""
    # In-cell floor stop (prereg §9, owner's rule 2026-09-26): results file
    # of the model's clean confirmatory cell.  Its correctly answered items
    # are the reference set; once the cell has scored >= floor_n of them,
    # k <= floor_k correct stops it as a floor.  Not in the run_id: a
    # stopping rule, not a condition; the registry records floor_stop.
    floor_ref: str = ""
    # task gsm8k_tf: results .jsonl of the clean cell whose completions are
    # the known text (recorded in the registry as tf_ref).
    tf_ref: str = ""
    floor_n: int = 150
    floor_k: int = 2
    gen_length: int = 256
    diffusion_steps: int = 128
    block_length: int = 32

    # --- Variant settings (2026-09-23, Nat Commun plan WP1/WP2/WP4) -----
    # All of these are hashed into the run_id through variant_tag(), so
    # none of them needs its own layer letter.
    #
    # periphery: "ideal" is the historical converter model (one ADC over
    #   the full dot product, reference per output vector); "realistic"
    #   digitises each 256-row K-tile's partial sum on its own per-column
    #   ADC and accumulates digitally (noisy_linear.py).
    periphery: str = "ideal"
    # Comma-separated module classes kept DIGITAL (wrapper.module_class):
    #   head, attn_full, attn_linear, linear_gates, mlp.
    digital_modules: str = ""
    # "hadamard": block-diagonal Hadamard rotation folded into the
    #   programmed weights, with the inverse applied digitally to x.
    rotate: str = "none"
    # "default" leaves the chat template alone (Qwen3.5 then THINKS);
    #   "on"/"off" pass enable_thinking explicitly.
    thinking: str = "default"
    # Subset the frozen ADC reference is calibrated on.  "" keeps the
    #   historical behaviour (first 32 items of the scored subset).
    calib_subset: str = ""
    # Replicate index for the read-noise stream (LAB_RECORD E8).  0 is the
    # default stream; 1, 2, ... re-read the SAME programmed chip under
    # fresh read noise, to separate read-noise from chip variance.
    read_seed: int = 0
    # Linear-attention kernel for hybrid models (harness/linattn.py):
    #   "torch" is the pure-PyTorch reference every Qwen3.5 run before
    #   2026-09-23 used; "fla" is flash-linear-attention.  Pinned per run so
    #   installing a package can never change a cell's numerics.
    lin_attn: str = "torch"
    # NORA rescaling baseline (WP4): "none" or "smooth<lambda>", calibrated
    # on generic text (wikitext2_train_cal128, standing in for their Pile).
    rescale: str = "none"
    # Prompt protocol: "chat0" is the study's frozen zero-shot chat prompt
    #   (section 2.2); "buechel8" is Buechel et al. 2025's 8-shot GSM8K
    #   protocol (no chat template, Q:/A:, stop on "Q:"/"Question:"), used
    #   only for the external anchor.
    prompt: str = "chat0"
    # Metric: "gsm8k" generation (the primary metric); "arc" / "ppl" are the
    #   teacher-forced secondary metrics of harness/scoring.py.
    task: str = "gsm8k"
    # T5 gibberish stop: "" (off) or incoherence.spec(tau), e.g.
    #   "t5:HuggingFaceTB/SmolLM2-360M-Instruct:w128:s32:tau6".
    incoherence: str = ""

    def __post_init__(self) -> None:
        if self.adc_fs in ("static", "static_tensor") \
                and self.periphery == "realistic":
            raise ValueError(
                f"adc_fs={self.adc_fs!r} is not implemented for "
                "periphery='realistic' (silently falls back to the "
                "frozen/dynamic reference); see E20 item 4")

    @property
    def variant(self) -> dict:
        return variant_fields(
            periphery=self.periphery, digital_modules=self.digital_modules,
            rotate=self.rotate, thinking=self.thinking,
            calib_subset=self.calib_subset, adc_fs=self.adc_fs,
            adc_fs_pct=self.adc_fs_pct, read_seed=self.read_seed,
            lin_attn=self.lin_attn, rescale=self.rescale,
            prompt=self.prompt, task=self.task, subset=self.subset,
            incoherence=self.incoherence)

    @property
    def run_id(self) -> str:
        return run_id_for(self.layer, self.model_short, self.preset.preset_id,
                          self.age, self.cadence, self.seed,
                          variant=variant_tag(
                              periphery=self.periphery,
                              digital_modules=self.digital_modules,
                              rotate=self.rotate, thinking=self.thinking,
                              calib_subset=self.calib_subset,
                              adc_fs=self.adc_fs, adc_fs_pct=self.adc_fs_pct,
                              read_seed=self.read_seed,
                              lin_attn=self.lin_attn,
                              rescale=self.rescale,
                              prompt=self.prompt,
                              task=self.task, subset=self.subset,
                              incoherence=self.incoherence))


def budget_record(cfg, battery_task: Optional[str] = None,
                  rows: Optional[list] = None) -> dict:
    """
    The decoding budget a cell ran under (owner item 8, LAB_RECORD E19).

    None of these fields is in the run_id or the variant hash -- and they
    must never be, or every existing run_id would change -- so before
    2026-09-29 the budget lived only on the command line and a cell run
    under the wrong one (E19) could not be told apart from the registry.
    They are recorded in the registry start/done records and the per-run
    metrics file instead.

      budget_tokens   cfg.budget_tokens, B_m (T4) as resolved by run_mas
                      (--budget_tokens, else the model's thinking-off or
                      default budget); 0 for diffusion models.
      thinking        the template switch ("default" passes nothing).
      max_new_tokens  the cap actually handed to generate() by this task:
                      B_m for GSM8K, IFEVAL_MAX_TOKENS for IFEval,
                      ANLI_MAX_TOKENS for battery anli_gen, gen_length for a
                      diffusion decoder; None for teacher-forced tasks
                      (arc, ppl, gsm8k_tf, battery choice log-prob), which
                      never decode.
      prompt_style    how the context was built: "chat0" / "buechel8" (with
                      "+prefix" when an assistant prefix is appended),
                      "battery_raw" (shots header + query, no template),
                      "lmeval_qa" (ARC), "raw_text" (ppl), "chat_user"
                      (IFEval, no system prompt).
      generated_tokens_max  (done records only, when `rows` is given) the
                      longest generation actually produced, in tokens
                      (denoising positions for diffusion); None when nothing
                      was decoded.
    """
    task = cfg.task
    if getattr(cfg, "diffusion", False):
        cap = int(cfg.gen_length)
    elif task == "gsm8k":
        cap = int(cfg.budget_tokens)
    elif task == "ifeval":
        from mas.harness.scoring import IFEVAL_MAX_TOKENS
        cap = IFEVAL_MAX_TOKENS
    elif task == "battery" and battery_task == "anli_gen":
        from mas.harness.scoring import ANLI_MAX_TOKENS
        cap = ANLI_MAX_TOKENS
    else:
        cap = None
    if task in ("gsm8k", "gsm8k_tf"):
        style = cfg.prompt + ("+prefix" if cfg.assistant_prefix else "")
    else:
        style = {"battery": "battery_raw", "arc": "lmeval_qa",
                 "ppl": "raw_text", "ifeval": "chat_user"}.get(task, task)
    rec = {"budget_tokens": int(cfg.budget_tokens),
           "thinking": cfg.thinking,
           "max_new_tokens": cap,
           "prompt_style": style}
    if rows is not None:
        if getattr(cfg, "diffusion", False):
            rec["generated_tokens_max"] = int(cfg.gen_length) if rows else None
        elif cap is None:
            rec["generated_tokens_max"] = None
        else:
            rec["generated_tokens_max"] = max(
                (int(r.get("noise_exposures", 0)) for r in rows), default=None)
    return rec


def registry_append(out_root: str, entry: dict) -> None:
    """Manual §3.3: append-only registry, one JSON line per run."""
    path = os.path.join(out_root, "registry.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def registry_has_done(out_root: str, run_id: str) -> bool:
    """Idempotency rule (§3.1): skip runs already marked done."""
    path = os.path.join(out_root, "registry.jsonl")
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("run_id") == run_id and e.get("status") == "done":
                return True
    return False
