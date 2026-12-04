"""
generate.py -- execute one run against the Doc 2 simulator.

Decoding is greedy (manual §2.2), so all output stochasticity comes from
the analog noise -- which is the property that makes chip-to-chip spread
interpretable.  The AM-01 §1 termination protocol (T2 repetition abort,
T4 token budget) is active, and every question logs its termination.
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time
from typing import Optional

import torch
from transformers import StoppingCriteriaList

from mas.harness.runner import (
    RunConfig,
    budget_record,
    extract_answer,
    registry_append,
    score,
)
from mas.harness.llada_gen import llada_generate
from mas.harness.linattn import describe as _linattn_describe
from mas.noise import fused as _fused
from mas.harness.provenance import build_record as _build_record
from mas.noise.wrapper import AnalogModel
from mas.noise.noisy_linear import decode_graphs_wanted as _decode_graphs_wanted

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                     "..", "..", "..", ".."))
sys.path.insert(0, _ROOT)
from analog_core import (  # noqa: E402
    AmendmentT2Criteria,
    END_OF_TURN_MARKERS,
    completion_length,
    format_valid,
)

SYSTEM_PROMPT = ("Solve the problem step by step. End your response with "
                 "'The answer is <number>'.")


BUECHEL8_FILE = "buechel_gsm8k_8shot"


@functools.lru_cache(maxsize=1)
def _buechel8() -> dict:
    """The frozen 8-shot protocol file (artifacts/subsets, hashed)."""
    return load_subset(BUECHEL8_FILE)


def stop_strings_for(prompt: str) -> list[str]:
    """Extra stop strings a prompt protocol needs (none for chat0)."""
    return list(_buechel8()["stop_strings"]) if prompt == "buechel8" else []


def diffusion_probe_forward(model, enc, gen_length: int, impl: str):
    """One ADC-calibration forward pass for a masked-diffusion model.

    A diffusion decoder never sees the prompt alone: every denoising step
    runs on the prompt followed by `gen_length` positions that start as the
    mask token.  Calibrating on the prompt alone (what an AR model sees)
    would freeze ADC references from activations that are a minority of
    what the arrays carry at generation time.  The probe is therefore the
    FIRST denoising step's input, built exactly as each decoder builds it:
    LLaDA (llada_gen.llada_generate) appends MASK_ID and attends to every
    position; Dream (its generation_utils._sample) pads with its
    mask_token_id and, when the batch is padded, passes a 4-D boolean mask
    and position ids.  Added 2026-09-25 (HA6a crashed on the AR-style call;
    the prompt-only probe had also been used for LLaDA).
    """
    ids = enc["input_ids"]
    if impl == "dream":
        mid = model.config.mask_token_id
        x = torch.nn.functional.pad(ids, (0, gen_length), value=mid)
        am = enc.get("attention_mask")
        if am is not None and bool((am == 0).any()):
            am = torch.nn.functional.pad(am, (0, gen_length), value=1)
            tok_idx = am.long().cumsum(-1) - 1
            tok_idx.masked_fill_(am == 0, 1)
            am4 = torch.logical_and(am.unsqueeze(1).unsqueeze(-2),
                                    am.unsqueeze(1).unsqueeze(-1))
            return model(x, am4, tok_idx)
        return model(x, "full", None)
    from mas.harness.llada_gen import MASK_ID
    x = torch.full((ids.shape[0], ids.shape[1] + gen_length), MASK_ID,
                   dtype=torch.long, device=ids.device)
    x[:, :ids.shape[1]] = ids
    return model(x)


def floor_reference(path: str) -> set:
    """qids the model's clean confirmatory cell answered correctly (prereg
    §9).  A missing or empty file is an error, never "no stop": the clean
    cell must run before the model's analog cells."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"floor_ref: no clean results at {path}")
    ref = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")
           if l.strip() and json.loads(l).get("correct")}
    if not ref:
        raise ValueError(f"floor_ref: {path} has no correct items")
    return ref


def floor_check(rows: list, ref: set, n_min: int = 150,
                k_max: int = 2) -> Optional[dict]:
    """None until >= n_min reference items are scored; then the decision,
    taken once: stop iff at most k_max of them are correct."""
    hits = [r["correct"] for r in rows if r["qid"] in ref]
    if len(hits) < n_min:
        return None
    k = int(sum(bool(h) for h in hits))
    return {"stopped": k <= k_max, "n": len(hits), "k": k,
            "items_scored": len(rows),
            "rule": f"n>={n_min} reference items, stop if k<={k_max}"}


def safe_decode(tokenizer, ids) -> tuple[str, int]:
    """
    Decode generated ids, dropping ids that have no token string.

    Output layers are often padded past the tokenizer's vocabulary (Dream /
    Qwen2.5: 152 064 rows, ~151 665 tokens).  A clean model never selects
    those rows; a heavily noisy one can, and tokenizer.decode then raises
    on the None it maps them to -- which failed every Dream fefet_v2 cell
    (2026-09-25).  Such ids carry no text, so they are dropped from the
    decoded string and COUNTED (returned, logged per row), never hidden.
    Identical to tokenizer.decode whenever every id is valid.
    """
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    # Tokenizers disagree on such ids: Qwen's fast tokenizer silently
    # decodes them to "", Dream's Python one raises.  Always drop and count
    # them, so the text and the count do not depend on the tokenizer class.
    toks = tokenizer.convert_ids_to_tokens(ids)
    keep = [i for i, t in zip(ids, toks) if t is not None]
    return (tokenizer.decode(keep, skip_special_tokens=False),
            len(ids) - len(keep))


def build_prompt(tokenizer, question: str, assistant_prefix: str = "",
                 thinking: str = "default", prompt: str = "chat0") -> str:
    """
    Frozen per model (§2.2): chat template, zero-shot, system prompt.

    `thinking` controls a hybrid reasoning template (Qwen3.5).  "default"
    passes nothing, which is how every run before 2026-09-23 was made --
    and Qwen3.5's template then opens a <think> block, so those runs were
    reasoning runs.  "on"/"off" pass enable_thinking explicitly.

    `prompt="buechel8"` is Buechel et al. 2025's GSM8K protocol for the
    external anchor instead: their 8 train shots as "Q: ...\n\nA: ...",
    no chat template and no system prompt (their Phi-3 evaluation).
    """
    if prompt == "buechel8":
        return f"{_buechel8()['prefix']}Q: {question}\n\nA:"
    if prompt != "chat0":
        raise ValueError(f"unknown prompt protocol {prompt!r}")
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]
    kw = {} if thinking == "default" else {"enable_thinking": thinking == "on"}
    try:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **kw)
    except Exception:
        text = f"{SYSTEM_PROMPT}\n\nQuestion: {question}\nAnswer:"
    return text + assistant_prefix


# NORA calibrated on the Pile; we use WikiText-2 TRAIN paragraphs (generic
# text, disjoint from every scored set).  Frozen and hashed in the
# pre-registration.
RESCALE_SUBSET = "wikitext2_train_cal128"


def load_subset(name: str) -> list[dict]:
    """A question subset from artifacts/subsets (same format as run_mas)."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..",
                        "artifacts", "subsets", f"{name}.json")
    with open(os.path.abspath(path), encoding="utf-8") as f:
        return json.load(f)


def _eos_ids(tokenizer, model) -> list[int]:
    """
    Every token that should end a turn.

    The tokenizer's / config's own eos comes FIRST, because it is the
    model's declared stop token; <|im_end|> is appended only as an extra
    candidate.  The reverse order silently broke Baguettotron, which stops
    on <|end_of_text|> (2) but has a single-token <|im_end|> (65492) it
    emits mid-stream and continues past -- so <|im_end|> sorted first and
    anything reading eos_ids[0] got the wrong token.
    """
    ids: list[int] = []
    for cand in (tokenizer.eos_token_id,
                 getattr(getattr(model, "generation_config", None),
                         "eos_token_id", None)):
        if isinstance(cand, int):
            ids.append(cand)
        elif isinstance(cand, (list, tuple)):
            ids.extend(int(c) for c in cand)
    # ...then <|im_end|>, if it is a single token: several chat models end
    # turns on it without declaring it as eos.
    enc = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(enc) == 1:
        ids.append(enc[0])
    out: list[int] = []
    for i in ids:
        if i is not None and int(i) not in out:
            out.append(int(i))
    return out


def run_one(model, tokenizer, cfg: RunConfig, dataset: list[dict],
            verbose: bool = True) -> dict:
    """
    Execute a single (model, preset, age, cadence, chip) cell.

    Returns the metrics dict; writes results JSONL, metrics JSON, and two
    registry lines (running -> done/failed).
    """
    rid = cfg.run_id
    res_dir = os.path.join(cfg.out_root, "results")
    met_dir = os.path.join(cfg.out_root, "metrics")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(met_dir, exist_ok=True)

    started = time.time()
    # Decoding budget (owner item 8, E19): NOT in the run_id or the variant
    # hash, so it is written to every record instead (runner.budget_record).
    _btask = (dataset[0].get("task") if cfg.task == "battery" and dataset
              and isinstance(dataset[0], dict) else None)
    registry_append(cfg.out_root, {
        "run_id": rid, "model_id": cfg.model_id, "preset": cfg.preset.preset_id,
        "age": cfg.age, "cadence": cfg.cadence, "seed": cfg.seed,
        "question_set": cfg.subset, "n_questions": cfg.n_questions,
        # Recorded because it is NOT in the run_id and changes the numbers
        # (LAB_RECORD §E5).  Without it the registry cannot say which
        # converter regime produced a cell.
        "adc_fs": getattr(cfg, "adc_fs", "dynamic"),
        "adc_fs_pct": getattr(cfg, "adc_fs_pct", None),
        # Every non-default setting that defines this variant; the same
        # dict is hashed into the run_id (runner.variant_tag).
        "variant": cfg.variant,
        # E8: read noise is drawn from a seeded per-layer stream from
        # 2026-09-23 on.  Records without this field used the unseeded
        # global generator and are not bit-reproducible.
        "read_noise": "seeded",
        # E9: which forward() implementation ran (bit-identical by gate
        # G15) and what the linear-attention blocks actually executed.
        "sim_impl": _fused.impl_name(),
        # E21: sim_impl hashes the CUDA kernel only.  sim_src hashes every
        # numeric source file (plus git commit, dirty flag and the torch /
        # CUDA / transformers versions), so a silent change elsewhere is
        # visible.  Not in the run_id.  Records without it predate E21.
        **_build_record(),
        # Simulator revision: E10 = collapsed layers are not re-drifted by
        # renorm events.  Records without it predate that fix.
        "sim_rev": "E10",
        "lin_attn_actual": _linattn_describe(model),
        **budget_record(cfg, _btask),
        "status": "running", "started": started,
    })

    eos_ids = _eos_ids(tokenizer, model)
    rows: list[dict] = []
    t0 = time.time()

    if getattr(model, "_mas_consumed", False):
        raise RuntimeError("model weights were consumed by a previous cell; "
                           "reload it")
    with AnalogModel(model, exclude_head=cfg.exclude_head,
                     # Large models borrow the original weights instead of
                     # cloning them and free each one once its layer is
                     # programmed (bit-identical; LAB_RECORD E9), so the
                     # standing footprint is one weight set, not two.
                     clone_ideal=not cfg.drop_ideal,
                     digital_modules=cfg.digital_modules,
                     periphery=cfg.periphery,
                     rotate=cfg.rotate,
                     rescale=cfg.rescale,
                     # N3: "static" = max|W| per column (True, as before);
                     # "static_tensor" = per tensor, aihwkit-lightning's
                     # default clip (opt-in, 2026-09-29).
                     adc_fs_static={"static": True,
                                    "static_tensor": "tensor"}.get(
                                        getattr(cfg, "adc_fs", "dynamic"),
                                        False),
                     read_seed=cfg.read_seed) as am:
        # Captured now: the context manager restores the original modules
        # on exit, and the registry record needs these facts afterwards.
        am_layers = list(am.layers.values())
        n_rescaled = 0
        if cfg.preset.preset_id != "digital" and cfg.rescale != "none":
            # NORA calibration: raw generic text on the DIGITAL path, before
            # programming (s is folded into the programmed weights).
            cal_txt = [it["question"] for it in load_subset(RESCALE_SUBSET)]

            def _rescale_pass():
                for i in range(0, len(cal_txt), 16):
                    enc = tokenizer(cal_txt[i:i + 16], return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=512).to(model.device)
                    with torch.no_grad():
                        model(**enc)

            n_rescaled = am.calibrate_rescale(_rescale_pass)
            if n_rescaled != len(am.layers):
                raise RuntimeError(f"rescale reached {n_rescaled} of "
                                   f"{len(am.layers)} layers")
        if cfg.preset.preset_id != "digital":
            if cfg.drop_ideal:
                # Large model: program+collapse one layer at a time, so the
                # weight-sized temporaries never coexist across layers.
                # Each layer caches its own rho_W before releasing the
                # pristine copy, so §2.7 reporting still works.
                am.program(seed=cfg.seed, preset=cfg.preset, streaming=True,
                           age=cfg.age, cadence=cfg.cadence,
                           consume_originals=True)
            else:
                am.program(seed=cfg.seed, preset=cfg.preset)
                am.set_age(cfg.age)
                am.set_cadence(cfg.cadence)
            rho_global = am.rho_W_global()
            rho_layers = am.rho_W_perlayer()

            # Doc 2 §2.4 fab-time ADC calibration, after programming and
            # before any scored generation (LAB_RECORD §E5).  The probe set
            # is the first 32 questions of the subset, rendered through the
            # same prompt builder -- fixed, and not scored.
            if getattr(cfg, "adc_fs", "dynamic") == "frozen":
                # Historical probe set: the first 32 items of the SCORED
                # subset (LAB_RECORD E7: calibration on test items).  A
                # calib_subset replaces it with a disjoint set, all of it,
                # in batches -- the realistic periphery accumulates its
                # per-(tile, column) statistics across passes.
                if cfg.calib_subset:
                    cal_items = load_subset(cfg.calib_subset)
                else:
                    cal_items = dataset[:32]
                probes = [build_prompt(tokenizer, it["question"],
                                       cfg.assistant_prefix, cfg.thinking,
                                       cfg.prompt)
                          for it in cal_items]

                # A diffusion probe carries gen_length mask positions per
                # prompt (4-8x the tokens of an AR probe), so it goes in
                # batches of 8; the frozen statistic is a max/percentile over
                # all probe tokens, which batching does not change.
                pb = 8 if cfg.diffusion else 32

                def _probe_pass():
                    for i in range(0, len(probes), pb):
                        enc = tokenizer(probes[i:i + pb], return_tensors="pt",
                                        padding=True, padding_side="left"
                                        ).to(model.device)
                        with torch.no_grad():
                            if cfg.diffusion:
                                diffusion_probe_forward(
                                    model, enc, cfg.gen_length,
                                    cfg.diffusion_impl)
                            else:
                                model(**enc)

                n_cal = am.calibrate_adc_fs(
                    _probe_pass,
                    pct=getattr(cfg, 'adc_fs_pct', None))
                if n_cal != len(am.layers):
                    raise RuntimeError(
                        f"ADC calibration reached {n_cal} of {len(am.layers)} "
                        "layers; a layer the probe pass never exercised would "
                        "silently run with no ADC quantisation at all.")
                if verbose:
                    _p = getattr(cfg, "adc_fs_pct", None)
                    print(f"[{rid}] ADC FS frozen on {n_cal} layers "
                          f"from {len(probes)} probes "
                          f"({'max' if _p is None else str(_p)+chr(37)})",
                          flush=True)
        else:
            rho_global, rho_layers = 0.0, {}

        if verbose:
            print(f"[{rid}] {len(am.layers)} noisy layers, "
                  f"rho_W={rho_global:.4f}", flush=True)

        batches = [dataset[i:i + cfg.batch_size]
                   for i in range(0, len(dataset), cfg.batch_size)]

        # Secondary metrics (harness/scoring.py): teacher-forced, through
        # the same programmed chip; the generation loop below is skipped.
        if cfg.task != "gsm8k":
            if cfg.diffusion:
                raise ValueError(f"task {cfg.task!r} needs a left-to-right "
                                 "likelihood; a diffusion decoder has none")
            from mas.harness.scoring import TASKS

            def _prog(i, n):
                if verbose and (i // cfg.batch_size) % 20 == 0:
                    print(f"  [{rid}] {cfg.task} {i}/{n} "
                          f"({time.time()-t0:.0f}s)", flush=True)
            data = (dataset[0]["text"] if cfg.task == "ppl"
                    else dataset[0] if cfg.task == "battery" else dataset)
            # Perplexity windows are full 1024-token rows: a smaller batch
            # keeps their logits within the generation cells' memory cap.
            bs = (min(cfg.batch_size, 2) if cfg.task == "ppl"
                  else min(cfg.batch_size, 4) if cfg.task == "gsm8k_tf"
                  else cfg.batch_size)
            rows = TASKS[cfg.task](model, tokenizer, data,
                                   batch_size=bs, progress=_prog,
                                   cfg=cfg, eos_ids=eos_ids)
            batches = []

        # Run-global denoising-step count, for the renorm cadence (E2).
        diffusion_steps_taken = 0

        # Live view: each batch's rows are appended here as they finish, so
        # a long cell can be read while it runs.  Output only -- nothing
        # reads it back; the final <rid>.jsonl below stays the record, and
        # this file is removed once that is written.
        # Protocol stop strings (buechel8: "Q:", "Question:").  An answer that
        # ends on one is a natural termination; the text is cut there before
        # extraction so the start of a hallucinated next question is never
        # scored.
        stops = stop_strings_for(cfg.prompt)
        stop_kw = ({"stop_strings": stops, "tokenizer": tokenizer}
                   if stops else {})

        live_path = os.path.join(res_dir, f"{rid}.partial.jsonl")
        live = open(live_path, "w", encoding="utf-8")

        # Resume (discovery cells only; never confirmatory -- prereg s.9):
        # rows answered by an interrupted run of THIS cell are reloaded and
        # the run continues at the next batch, with the same batch
        # boundaries, the same batch-indexed Dream sampling seeds and the
        # run-global diffusion step counter restored.  The programmed chip
        # is the same seed; the read-noise streams restart here, so the
        # remaining items get fresh (statistically equivalent) read noise --
        # recorded in the registry, never hidden.
        start_batch, resumed_from = 0, 0
        if cfg.resume_dir:
            src = os.path.join(cfg.resume_dir, f"{rid}.partial.jsonl")
            if os.path.isfile(src):
                old = []
                for line in open(src, encoding="utf-8"):
                    try:
                        old.append(json.loads(line))
                    except json.JSONDecodeError:
                        break                     # a torn last line
                n_full = (len(old) // cfg.batch_size) * cfg.batch_size
                old = old[:n_full]
                want = [it.get("qid") for it in dataset[:n_full]]
                if [r["qid"] for r in old] != want:
                    raise RuntimeError(f"{src}: saved rows are not the first "
                                       f"{n_full} items of this cell")
                rows.extend(old)
                for r in old:
                    live.write(json.dumps(r, ensure_ascii=False) + "\n")
                live.flush()
                start_batch, resumed_from = n_full // cfg.batch_size, n_full
                if cfg.diffusion:
                    diffusion_steps_taken = sum(
                        int(old[k]["noise_exposures"])
                        for k in range(0, n_full, cfg.batch_size))
                if verbose:
                    print(f"[{rid}] resumed: {n_full} rows from {src}",
                          flush=True)

        floor_ref, floor_stop = None, None
        if cfg.floor_ref:
            floor_ref = floor_reference(cfg.floor_ref)
        judge_t5, t5_tau = None, None
        if cfg.incoherence and not cfg.diffusion and cfg.task == "gsm8k":
            # T5 (prereg; E17): the judge is loaded AFTER the analog wrapper
            # was installed, so it is never on the analog path.
            from mas.harness.incoherence import JudgeT5
            t5_tau = float(cfg.incoherence.rsplit(":tau", 1)[1])
            judge_t5 = JudgeT5(cfg.model_id, model.device)
        for bi, batch in enumerate(batches):
            if bi < start_batch:
                continue
            n_before = len(rows)
            prompts = [build_prompt(tokenizer, it["question"],
                                    cfg.assistant_prefix, cfg.thinking,
                                    cfg.prompt)
                       for it in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True,
                            padding_side="left").to(model.device)
            plen = enc["input_ids"].shape[1]

            if cfg.diffusion:
                # LLaDA's native masked-diffusion loop (§2.2).  Renorm is
                # counted in DENOISING STEPS, so the cadence hook fires
                # per step rather than per token, and noise_exposures is
                # the step count (Doc 2 §2.8).
                steps_seen = {"n": 0}

                def _on_step(n, _am=am, _cad=cfg.cadence):
                    steps_seen["n"] = n
                    if _cad and n % _cad == 0:
                        for lyr in _am.layers.values():
                            lyr._W_eff = None

                if cfg.diffusion_impl == "dream":
                    from mas.harness.dream_gen import dream_generate
                    out, taken = dream_generate(
                        model, enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        gen_length=cfg.gen_length,
                        steps=cfg.diffusion_steps,
                        on_step=_on_step if cfg.cadence else None,
                        step_offset=diffusion_steps_taken,
                        temperature=cfg.dream_temperature,
                        top_p=cfg.dream_top_p,
                        # Common random numbers: the same sampling stream
                        # for batch bi in every condition and chip.
                        sample_seed=(20260925 + bi
                                     if cfg.dream_temperature > 0 else None),
                    )
                else:
                    out, taken = llada_generate(
                        model, enc["input_ids"],
                        gen_length=cfg.gen_length,
                        steps=cfg.diffusion_steps,
                        block_length=cfg.block_length,
                        temperature=0.0,          # greedy (§2.2)
                        on_step=_on_step if cfg.cadence else None,
                        step_offset=diffusion_steps_taken,
                    )
                # Cadence is counted across the whole run, not per batch
                # (error E2): a cadence above `steps` was otherwise
                # unreachable because this counter restarted every batch.
                diffusion_steps_taken += taken
                fired = [False] * out.shape[0]
                n_new = cfg.gen_length
                exposures = taken
            else:
                # T2 must know EVERY token that can appear as padding, not
                # just the first candidate.  generate() pads finished rows
                # with pad_token_id, and constant padding is a period-1
                # repetition, so a T2 that does not recognise the pad token
                # labels genuine completions "rep_abort".
                #
                # Baguettotron is the case that exposed this: <|im_end|>
                # (65492) encodes as one token so it sorted FIRST in
                # eos_ids, but the model actually stops on <|end_of_text|>
                # (2) and emits <|im_end|> mid-stream.  Passing eos_ids[0]
                # handed T2 the wrong token, and 204 of 500 real
                # completions were mislabelled rep_abort -- with
                # natural_eos_rate reading 0.006, which would have failed
                # the AM-01 §5 shipping criterion for a termination
                # failure the model never had.
                crit = AmendmentT2Criteria(
                    prompt_len=plen,
                    eos_id=None,
                    pad_ids=set(eos_ids) | ({tokenizer.pad_token_id}
                                            if tokenizer.pad_token_id
                                            is not None else set()))
                crits = [crit]
                t5 = None
                if judge_t5 is not None:
                    from mas.harness.incoherence import IncoherenceCriteria
                    t5 = IncoherenceCriteria(judge_t5, tokenizer, plen,
                                             crit.pad_ids, t5_tau,
                                             decode=safe_decode)
                    crits.append(t5)
                with torch.no_grad():
                    out = model.generate(
                        **enc,
                        max_new_tokens=cfg.budget_tokens,     # T4
                        do_sample=False,                      # greedy (§2.2)
                        eos_token_id=eos_ids or None,
                        pad_token_id=tokenizer.pad_token_id,
                        stopping_criteria=StoppingCriteriaList(crits),
                        **stop_kw,
                    )
                fired = (crit.fired.tolist() if crit.fired is not None
                         else [False] * out.shape[0])
                t5_fired = (t5.fired.tolist() if t5 is not None
                            and t5.fired is not None else [False] * out.shape[0])
                n_new = out.shape[1] - plen
                exposures = n_new
            eos_t = (torch.tensor(eos_ids, device=out.device)
                     if eos_ids else None)

            for k, item in enumerate(batch):
                gen = out[k][plen:]
                text, n_invalid = safe_decode(tokenizer, gen)
                hit_eos = (eos_t is not None
                           and bool(torch.isin(gen, eos_t).any()))
                t5_cut = None
                if cfg.diffusion:
                    # Fixed-step decoding: no EOS decision, no runaway, no
                    # abort.  AM-01 §1 exempts LLaDA from T2-T4, so the
                    # termination label is a constant and its DI (§4) uses
                    # the text metrics only.
                    term = "fixed_steps"
                elif fired[k]:
                    term = "rep_abort"
                elif t5_fired[k]:
                    term = "incoherence_abort"
                    t5_cut = t5.cut[k]
                elif hit_eos:
                    term = "eos"
                elif n_new >= cfg.budget_tokens:
                    term = "budget_abort"
                else:
                    term = "eos"

                body = text
                for m in END_OF_TURN_MARKERS:
                    body = body.split(m, 1)[0]
                for m in stops:
                    body = body.split(m, 1)[0]
                # AM-01 §1 scoring-on-abort: run the cascade on the partial
                # text; the stage-3 fallback stays gated on real termination.
                val, method, fmt = extract_answer(
                    body, allow_fallback=(term == "eos"))
                rows.append({
                    "qid": item.get("qid", len(rows)),
                    "completion_text": text,
                    "extraction_method": method,
                    "extracted": val,
                    "gold": item["answer"],
                    "correct": score(val, item["answer"]),
                    "format_valid": fmt,
                    "termination": term,
                    "n_tokens": completion_length(text, tokenizer),
                    # Doc 2 §2.8: for LLaDA this is DENOISING STEPS (the
                    # number of times P3 was resampled), which is H7's
                    # denominator; for AR models it is tokens generated.
                    "noise_exposures": int(exposures),
                    # Token ids with no text (padded output rows beyond the
                    # vocabulary) -- only a noisy model emits them.
                    "n_invalid_tokens": n_invalid,
                    **({"t5_cut": t5_cut} if judge_t5 is not None else {}),
                })
            for r in rows[n_before:]:
                live.write(json.dumps(r, ensure_ascii=False) + "\n")
            live.flush()
            if floor_ref is not None and floor_stop is None:
                floor_stop = floor_check(rows, floor_ref, cfg.floor_n,
                                         cfg.floor_k)
                if floor_stop is not None and floor_stop["stopped"]:
                    if verbose:
                        print(f"  [{rid}] FLOOR STOP after {len(rows)} items: "
                              f"{floor_stop['k']}/{floor_stop['n']} reference "
                              "items correct", flush=True)
                    break
            if verbose and (bi + 1) % 10 == 0:
                acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
                print(f"  [{rid}] {len(rows)}/{len(dataset)} "
                      f"acc={acc:.3f} ({time.time()-t0:.0f}s)", flush=True)

    n_rot_off = sum(1 for l in am_layers
                    if l.rotate == "hadamard" and not l.rot_block)
    n_cal_clamped = sum(1 for l in am_layers if l.cal_clamped)
    n = len(rows)
    ppl = None
    if cfg.task == "ppl":
        import math
        ppl = math.exp(sum(r["nll_sum"] for r in rows)
                       / sum(r["n_pred"] for r in rows))
        acc = None
    else:
        acc = sum(r["correct"] for r in rows) / max(n, 1)
    terms = [r["termination"] for r in rows]
    lens = [r["n_tokens"] for r in rows]
    metrics = {
        "run_id": rid, "n": n, "accuracy": acc, "task": cfg.task,
        "perplexity": ppl,
        # ARC: `accuracy` is acc_norm; unnormalised acc kept alongside.
        "acc_raw": (sum(r["acc"] for r in rows) / max(n, 1)
                    if cfg.task == "arc" else None),
        # IFEval: `accuracy` is prompt-level strict; the other three
        # standard figures alongside.
        **({"ifeval_prompt_loose":
                sum(r["correct_loose"] for r in rows) / max(n, 1),
            "ifeval_inst_strict":
                sum(sum(r["inst_strict"]) for r in rows)
                / max(sum(len(r["inst_strict"]) for r in rows), 1),
            "ifeval_inst_loose":
                sum(sum(r["inst_loose"]) for r in rows)
                / max(sum(len(r["inst_loose"]) for r in rows), 1)}
           if cfg.task == "ifeval" else {}),
        "format_validity": sum(r["format_valid"] for r in rows) / max(n, 1),
        "mean_len": sum(lens) / max(n, 1),
        # AM-01 §4: the AR termination rates are UNDEFINED for a diffusion
        # decoder, not zero.  Reporting 0.0 would make LLaDA look like a
        # model that never terminates naturally, and the §5 shipping rule
        # (natural_eos_rate >= 0.8) would fail it for a decision it does
        # not make.  `decoder` is what consumers must branch on.
        "decoder": "diffusion" if cfg.diffusion else "ar",
        # Teacher-forced tasks (arc, ppl) never decode: termination undefined.
        "natural_eos_rate": (None if cfg.diffusion or cfg.task in ("arc", "ppl", "battery", "gsm8k_tf")
                             else terms.count("eos") / max(n, 1)),
        "rep_abort_rate": (None if cfg.diffusion or cfg.task in ("arc", "ppl", "battery", "gsm8k_tf")
                           else terms.count("rep_abort") / max(n, 1)),
        "budget_abort_rate": (None if cfg.diffusion or cfg.task in ("arc", "ppl", "battery", "gsm8k_tf")
                              else terms.count("budget_abort") / max(n, 1)),
        # T5 (N7e): None when the stop was not armed.
        "incoherence_abort_rate": (terms.count("incoherence_abort") / max(n, 1)
                                   if judge_t5 is not None else None),
        # H7's denominator (Doc 2 §2.8): steps for diffusion, tokens for AR.
        "mean_noise_exposures": sum(r["noise_exposures"] for r in rows)
                                / max(n, 1),
        "rho_W_global": rho_global,
        "rho_W_perlayer_p50": _pct(list(rho_layers.values()), 50),
        "rho_W_perlayer_p95": _pct(list(rho_layers.values()), 95),
        "preset": cfg.preset.preset_id, "age": cfg.age,
        "cadence": cfg.cadence, "seed": cfg.seed,
        "gpu_seconds": time.time() - t0,
        "floor_stop": floor_stop if cfg.floor_ref else None,
        **budget_record(cfg, _btask, rows),
    }

    with open(os.path.join(res_dir, f"{rid}.jsonl"), "w",
              encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    live.close()
    os.remove(live_path)
    with open(os.path.join(met_dir, f"{rid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    registry_append(cfg.out_root, {
        "run_id": rid, "model_id": cfg.model_id,
        "preset": cfg.preset.preset_id, "age": cfg.age,
        "cadence": cfg.cadence, "seed": cfg.seed,
        "question_set": cfg.subset, "status": "done",
        "adc_fs": getattr(cfg, "adc_fs", "dynamic"),
        "adc_fs_pct": getattr(cfg, "adc_fs_pct", None),
        "variant": cfg.variant,
        "read_noise": "seeded",
        "n_analog_layers": len(am_layers),
        "n_rotation_disabled": n_rot_off,
        "n_cal_clamped": n_cal_clamped,
        "n_rescaled": n_rescaled,
        "rescale_subset": RESCALE_SUBSET if cfg.rescale != "none" else None,
        # E9 provenance: which forward() ran, on which card, at what peak.
        "sim_impl": _fused.impl_name(),
        "sim_src": _build_record()["sim_src"],
        "git_commit": _build_record()["git_commit"],
        # E22: decode-step CUDA graphs (bit-identical by G34); how many
        # layer graphs were captured over the cell.
        "decode_graphs": _decode_graphs_wanted(),
        "n_graph_captures": sum(getattr(l, "n_graph_captures", 0)
                                for l in am_layers),
        "n_graph_fallbacks": sum(getattr(l, "n_graph_fallbacks", 0)
                                 for l in am_layers),
        "gpu_name": torch.cuda.get_device_name(),
        "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "mem_cap_gib": os.environ.get("MAS_MEM_CAP_GIB"),
        "started": started, "finished": time.time(),
        "gpu_seconds": metrics["gpu_seconds"],
        "accuracy": acc, "rho_W_global": rho_global,
        # Resumed cells: rows before `resumed_from` came from an interrupted
        # run (same chip seed, same batches); read noise restarted there.
        "resumed_from": resumed_from or None,
        "resume_note": ("read-noise streams restarted at item "
                        f"{resumed_from}" if resumed_from else None),
        "task": cfg.task, "perplexity": ppl,
        "tf_ref": (os.path.basename(cfg.tf_ref) if cfg.task == "gsm8k_tf"
                   else None),
        # prereg §9 in-cell floor stop: None = rule not armed; otherwise
        # {"stopped", "n", "k", "items_scored", "rule"}.  A stopped cell is
        # complete (status done) and is classified "fails (floor)".
        "floor_stop": (dict(floor_stop, ref=os.path.basename(cfg.floor_ref))
                       if cfg.floor_ref else None),
        **budget_record(cfg, _btask, rows),
    })
    if verbose:
        eos_str = ("n/a" if metrics["natural_eos_rate"] is None
                   else f"{metrics['natural_eos_rate']:.3f}")
        result_str = (f"ppl={ppl:.3f}" if ppl is not None
                      else f"acc={acc:.4f}")
        print(f"[{rid}] DONE {result_str} rho_W={rho_global:.4f} "
              f"eos={eos_str} ({metrics['gpu_seconds']:.0f}s)", flush=True)
    return metrics


def _pct(vals: list[float], p: float) -> Optional[float]:
    if not vals:
        return None
    import numpy as np
    return float(np.percentile(np.asarray(vals, dtype=float), p))
