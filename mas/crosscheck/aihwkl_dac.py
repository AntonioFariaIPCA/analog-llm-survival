#!/usr/bin/env python
"""
Cross-check of the DAC knee with AIHWKIT-Lightning v1.0.1 (separate venv
.venv_aihwkl: torch 2.5.1, transformers 5.5.0).

Every nn.Linear of the model (LM head included, as in our simulator) is
converted with aihwkit-lightning's convert_to_analog and quantised by its
input quantiser: dynamic per-token input range (max|x| per token, as our
per-vector DAC), no tiling, no ADC, no weight noise or weight quantisation.
Only the analog layer differs from our fake-quant twin (presets fqd_b*);
prompt, decoding, T2/T4 termination, extraction and scoring are the study
harness's own functions.

Level conventions (measured by counting distinct quantiser outputs): our
b-bit DAC gives 2^b levels on +-max (step max / 2^(b-1)); aihwkit's
`inp_res = R` gives R + 1 levels (step 2 max / R), so its documented
"b bits" = 2^b - 2 (2^b - 1 levels) matches ours.  --res_rule matched uses
R = 2^b - 1 (2^b levels, exactly ours).  Compare runs by level count
(effective bits = log2(R + 1)).

Results go to <out_root>/results/<run_id>.jsonl in the study's row format,
plus a registry line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MAS, "src"))
sys.path.insert(0, os.path.abspath(os.path.join(MAS, "..")))

from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          StoppingCriteriaList)

from analog_core import (AmendmentT2Criteria, END_OF_TURN_MARKERS,  # noqa
                         completion_length)
from mas.harness.generate import _eos_ids, build_prompt  # noqa: E402
from mas.harness.runner import extract_answer, score  # noqa: E402

MODELS = {"qwen25_7b": ("Qwen/Qwen2.5-7B-Instruct", torch.bfloat16, 8)}


def rpu_config(res: float, axis: str = "dac", out_bound: float = 1.0):
    """`axis="dac"`: their input quantiser only.
    `axis="adc"`: their output quantiser only, bounded by their static rule.

    Their rule (torch_linear.py, v1.0.1): bound = max|x| of the current
    token * out_bound * max|W| of the whole weight tensor (per tensor,
    because clip.type defaults to NONE).  The output is quantised with step
    2*bound/out_res and clamped to +-bound, so out_bound sets clipping and
    step together.  out_bound = 0 (library default, unbounded) with
    out_res > 0 is rejected by their AnalogLinear.forward, so it is not a
    configuration of their ADC."""
    from aihwkit_lightning.simulator.configs import TorchInferenceRPUConfig
    c = TorchInferenceRPUConfig()
    c.forward.inp_res = res if axis == "dac" else -1
    c.forward.out_res = res if axis == "adc" else -1
    c.forward.out_bound = out_bound if axis == "adc" else 0.0
    c.forward.out_noise = 0.0
    c.pre_post.input_range.enable = True
    c.pre_post.input_range.dynamic = True
    c.mapping.max_input_size = -1
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen25_7b", choices=list(MODELS))
    ap.add_argument("--bits", type=int, nargs="+", required=True)
    ap.add_argument("--res_rule", choices=["matched", "aihwkit"],
                    default="matched")
    ap.add_argument("--axis", choices=["dac", "adc"], default="dac",
                    help="which converter of theirs to exercise (N3)")
    ap.add_argument("--out_bound", type=float, default=1.0,
                    help="ADC bound multiplier (axis adc only); tagged in "
                         "the run_id only when != 1 so old ids are stable")
    ap.add_argument("--subset", default="gsm8k_500_v1")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--budget_tokens", type=int, default=522)
    ap.add_argument("--layer", default="XA")
    ap.add_argument("--out_root", default=os.path.join(MAS, "artifacts_aihwkl"))
    a = ap.parse_args()

    from aihwkit_lightning.nn.conversion import convert_to_analog
    mid, dtype, bs = MODELS[a.model]
    full = json.load(open(os.path.join(MAS, "artifacts", "subsets",
                                       f"{a.subset}.json")))
    data = full[:a.n]
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    os.makedirs(os.path.join(a.out_root, "results"), exist_ok=True)

    for b in a.bits:
        res = float(2 ** b - 1) if a.res_rule == "matched" else float(2 ** b - 2)
        # "e": exact-levels rule (R = 2^b - 1); "a": aihwkit's documented rule.
        tag = "e" if a.res_rule == "matched" else "a"
        if a.axis == "adc" and a.out_bound != 1.0:
            tag += f"-ob{a.out_bound:g}"
        if len(data) < len(full):          # smoke tests never shadow full ids
            tag += f"-n{len(data)}"
        rid = (f"AIHWKL-{a.layer}-{a.model}-{a.axis}{b}{tag}"
               f"-afresh-rnever-s0000")
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).cuda().eval()
        eos_ids = _eos_ids(tok, model)
        model = convert_to_analog(model, rpu_config(res, a.axis, a.out_bound),
                                  ensure_analog_root=False, inplace=True)
        n_analog = sum(1 for m in model.modules()
                       if type(m).__name__.startswith("Analog"))
        print(f"[{rid}] res={res} ({a.res_rule}), {n_analog} analog layers",
              flush=True)
        t0, rows = time.time(), []
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            enc = tok([build_prompt(tok, it["question"]) for it in batch],
                      return_tensors="pt", padding=True,
                      padding_side="left").to("cuda")
            plen = enc["input_ids"].shape[1]
            crit = AmendmentT2Criteria(
                prompt_len=plen, eos_id=None,
                pad_ids=set(eos_ids) | {tok.pad_token_id})
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.budget_tokens,
                                     do_sample=False,
                                     eos_token_id=eos_ids or None,
                                     pad_token_id=tok.pad_token_id,
                                     stopping_criteria=StoppingCriteriaList([crit]))
            fired = (crit.fired.tolist() if crit.fired is not None
                     else [False] * out.shape[0])
            n_new = out.shape[1] - plen
            eos_t = torch.tensor(eos_ids, device=out.device)
            for k, item in enumerate(batch):
                gen = out[k][plen:]
                text = tok.decode(gen, skip_special_tokens=False)
                hit_eos = bool(torch.isin(gen, eos_t).any())
                term = ("rep_abort" if fired[k] else "eos" if hit_eos
                        else "budget_abort" if n_new >= a.budget_tokens
                        else "eos")
                body = text
                for m in END_OF_TURN_MARKERS:
                    body = body.split(m, 1)[0]
                val, method, fmt = extract_answer(body,
                                                  allow_fallback=(term == "eos"))
                rows.append({"qid": item.get("qid", len(rows)),
                             "completion_text": text,
                             "extraction_method": method, "extracted": val,
                             "gold": item["answer"],
                             "correct": score(val, item["answer"]),
                             "format_valid": fmt, "termination": term,
                             "n_tokens": completion_length(text, tok)})
        acc = sum(r["correct"] for r in rows) / len(rows)
        eos = sum(r["termination"] == "eos" for r in rows) / len(rows)
        fmt = sum(bool(r["format_valid"]) for r in rows) / len(rows)
        with open(os.path.join(a.out_root, "results", f"{rid}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(a.out_root, "registry.jsonl"), "a") as f:
            f.write(json.dumps({"run_id": rid, "status": "done", "accuracy": acc,
                                "bits": b, "res": res, "axis": a.axis,
                                "res_rule": a.res_rule,
                                "out_bound": (a.out_bound if a.axis == "adc"
                                              else 0.0),
                                "eos_rate": eos, "format_valid": fmt,
                                "n": len(rows), "aihwkit_lightning": "v1.0.1",
                                "gpu_seconds": time.time() - t0}) + "\n")
        print(f"[{rid}] DONE acc={acc:.4f} eos={eos:.3f} fmt={fmt:.3f} ({time.time()-t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
