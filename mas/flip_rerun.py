#!/usr/bin/env python3
"""
Re-run aborted completions from a sample at the full token cap and compare
extraction outcomes (flip rate must be < 2%).

The re-run must differ from the original in the token cap only: same model,
preset, chip seed, age, cadence, question and greedy decoding.  A flip against
a different noise realisation would measure chip-to-chip variance, so the
run_id is parsed back into its exact RunConfig rather than rebuilt from
defaults.

T2 aborts are re-run the same way, with T2 also disabled, since the cap did
not stop them: the question is what the model would have produced had the
loop detector not fired.

Usage
    flip_rerun.py --manifest mas/artifacts/flip_manifest.json \
                  --out mas/artifacts/flip_rerun.jsonl \
                  --full-cap 4096
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
sys.path.insert(0, os.path.dirname(HERE))

from mas.harness.generate import build_prompt, _eos_ids       # noqa: E402
from mas.noise.primitives import Preset                       # noqa: E402
from mas.noise.wrapper import AnalogModel                     # noqa: E402
from mas.run_mas import MODELS, _adapt_remote_config          # noqa: E402

PRESET_DIR = os.path.join(HERE, "configs", "presets")
AGE_FROM_TAG = {"fresh": "fresh", "1h": "1h", "1d": "1day",
                "1mo": "1month", "1yr": "1year"}


def parse_run_id(rid: str) -> dict:
    """
    MAS-{layer}-{model}-{preset}-a{age}-r{cadence}-s{seed} -> its parts.

    Parsed rather than looked up so the re-run reproduces the original
    cell's noise realisation exactly.
    """
    body = rid[len("MAS-"):]
    layer, rest = body.split("-", 1)
    seed = int(rest.rsplit("-s", 1)[1])
    rest = rest.rsplit("-s", 1)[0]
    cad = rest.rsplit("-r", 1)[1]
    rest = rest.rsplit("-r", 1)[0]
    age_tag = rest.rsplit("-a", 1)[1]
    rest = rest.rsplit("-a", 1)[0]
    model, preset = rest.rsplit("-", 1)
    return {"layer": layer, "model": model, "preset": preset,
            "age": AGE_FROM_TAG.get(age_tag, age_tag),
            "cadence": None if cad == "never" else int(cad),
            "seed": seed}


def load_questions(subset: str) -> dict:
    path = os.path.join(HERE, "artifacts", "subsets", f"{subset}.json")
    with open(path, encoding="utf-8") as f:
        return {q["qid"]: q for q in json.load(f)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(
        HERE, "artifacts", "flip_manifest.json"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "artifacts", "flip_rerun.jsonl"))
    ap.add_argument("--full-cap", type=int, default=4096,
                    help="the ORIGINAL pre-AM-01 cap to re-run to")
    ap.add_argument("--subset", default="gsm8k_500_v1")
    ap.add_argument("--models", nargs="+", default=None,
                    help="restrict to these models (e.g. for a small card)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    questions = load_questions(args.subset)

    # Group by cell: each (model, preset, chip) is programmed once.
    by_cell = defaultdict(list)
    for term, block in manifest["samples"].items():
        for item in block["sampled"]:
            cfg = parse_run_id(item["run_id"])
            if args.models and cfg["model"] not in args.models:
                continue
            by_cell[item["run_id"]].append((item, term, cfg))
    if args.limit:
        by_cell = dict(list(by_cell.items())[:args.limit])

    print(f"{sum(len(v) for v in by_cell.values())} sampled completions "
          f"across {len(by_cell)} cells")
    if not by_cell:
        print("nothing to do for the selected models")
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16}
    done = 0
    out_f = open(args.out, "a", encoding="utf-8")

    for model_name in sorted({c[0][2]["model"] for c in by_cell.values()}):
        spec = MODELS[model_name]
        cells = {rid: v for rid, v in by_cell.items()
                 if v[0][2]["model"] == model_name}
        print(f"\n=== {spec['model_id']} : {len(cells)} cells ===", flush=True)
        trc = spec.get("trust_remote_code", False)
        if trc:
            from mas.harness.llada_gen import patch_for_transformers_v5
            patch_for_transformers_v5()
        tok = AutoTokenizer.from_pretrained(spec["model_id"],
                                            trust_remote_code=trc)
        from transformers import AutoConfig
        ce = getattr(AutoConfig.from_pretrained(spec["model_id"],
                                                trust_remote_code=trc),
                     "eos_token_id", None)
        if tok.eos_token_id is None and ce is not None:
            eid = ce[0] if isinstance(ce, (list, tuple)) else ce
            tok.eos_token = tok.convert_ids_to_tokens(int(eid))
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        for rid, items in cells.items():
            cfg = items[0][2]
            preset = Preset.from_yaml(
                os.path.join(PRESET_DIR, f"{cfg['preset']}.yaml"))
            model = AutoModelForCausalLM.from_pretrained(
                spec["model_id"], dtype=dtypes[spec["dtype"]],
                trust_remote_code=trc).cuda().eval()
            _adapt_remote_config(model)
            eos_ids = _eos_ids(tok, model)

            with AnalogModel(model) as am:
                am.program(seed=cfg["seed"], preset=preset,
                           streaming=spec.get("drop_ideal", False),
                           age=cfg["age"], cadence=cfg["cadence"])
                if not spec.get("drop_ideal", False):
                    am.set_age(cfg["age"])
                    am.set_cadence(cfg["cadence"])

                for item, term, _ in items:
                    q = questions.get(item.get("qid"))
                    if q is None:
                        continue
                    enc = tok([build_prompt(tok, q["question"],
                                            spec["assistant_prefix"])],
                              return_tensors="pt", padding=True,
                              padding_side="left").to(model.device)
                    plen = enc["input_ids"].shape[1]
                    with torch.no_grad():
                        # No stopping criteria: T2 off, cap raised.
                        o = model.generate(
                            **enc, max_new_tokens=args.full_cap,
                            do_sample=False, eos_token_id=eos_ids or None,
                            pad_token_id=tok.pad_token_id)
                    gen = o[0][plen:]
                    text = tok.decode(gen, skip_special_tokens=False)
                    hit = (eos_ids and bool(torch.isin(
                        gen, torch.tensor(eos_ids, device=gen.device)).any()))
                    out_f.write(json.dumps({
                        "source_file": item["source_file"],
                        "run_index": item["run_index"],
                        "qid": item.get("qid"),
                        "problem": q["question"],
                        "full_cap_text": text,
                        "termination": "eos" if hit else "budget_abort",
                        "original_termination": term,
                    }, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done += 1
                    if done % 10 == 0:
                        print(f"  {done} re-run", flush=True)
            del model
            torch.cuda.empty_cache()

    out_f.close()
    print(f"\n{done} re-runs → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
