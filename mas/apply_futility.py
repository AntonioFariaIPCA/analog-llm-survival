#!/usr/bin/env python3
"""
Cell-level futility (early-floor) stopping.

Evaluates every (model, preset) cell against the early-floor rule and, with
--write, records each declaration with its run_ids in the registry:

    early-floor if  CP 95% upper bound < 0.5 x clean accuracy
                or  abort rate (T2+T4) >= 80%

Stopping on an upper confidence bound is conservative: it can only declare
failure, never success; an undeclared cell keeps running.  The bound is
recorded with the decision because a declared verdict rests on partial data.
The rule is stated for 3 chips x 50 questions; the first three chips here
give 3 x 500, which only tightens the bound.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from stopping import (  # noqa: E402
    FUTILITY_ABORT_RATE,
    FUTILITY_ACC_FRACTION,
    FUTILITY_MIN_CHIPS,
    clopper_pearson,
    log_early_floor,
    may_declare_early_floor,
)

CONTROL = "sram"
ABORTS = ("rep_abort", "budget_abort")


def load_cells(out_root: str):
    cells = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(out_root, "metrics", "*.json"))):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        pr = m["preset"]
        model = m["run_id"].split(f"-{pr}-a", 1)[0].split("-", 2)[2]
        cells[(model, pr)].append(m)
    return cells


def pooled_counts(out_root: str, run_ids: list[str]):
    """Successes, n and abort count pooled over a cell's first chips."""
    succ = n = aborted = 0
    for rid in run_ids:
        path = os.path.join(out_root, "results", f"{rid}.jsonl")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n += 1
                succ += bool(r.get("correct"))
                if r.get("termination") in ABORTS:
                    aborted += 1
    return succ, n, aborted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=os.path.join(HERE, "artifacts"))
    ap.add_argument("--write", action="store_true",
                    help="append declarations to the registry (§8)")
    args = ap.parse_args()

    cells = load_cells(args.out_root)
    clean, clean_abort = {}, {}
    for (model, pr), chips in cells.items():
        if pr == CONTROL:
            clean[model] = sum(c["accuracy"] for c in chips) / len(chips)
            rids = [c["run_id"] for c in
                    sorted(chips, key=lambda c: c["seed"])[:FUTILITY_MIN_CHIPS]]
            s, n, ab = pooled_counts(args.out_root, rids)
            clean_abort[model] = ab / n if n else 0.0

    # The abort trigger is relative to the control: a model whose clean run
    # already aborts most generations (e.g. Baguettotron's SRAM control, 56%)
    # would otherwise have every noisy cell declared dead for a property the
    # noise did not cause.  It is applied only where the control can finish.
    for model, r in sorted(clean_abort.items()):
        if r >= FUTILITY_ABORT_RATE:
            print(f"  ⚠ {model}: clean control aborts {r:.1%} -- abort "
                  f"trigger DISABLED for this model (§2 would otherwise "
                  f"declare its own control dead)")

    print(f"{'model':<15} {'preset':<9} {'n':>6} {'acc':>7} {'CP upper':>9} "
          f"{'thresh':>7} {'abort':>7}  verdict")
    print("-" * 78)

    declared = []
    for (model, pr), chips in sorted(cells.items()):
        if pr == CONTROL or model not in clean:
            continue
        chips = sorted(chips, key=lambda c: c["seed"])[:FUTILITY_MIN_CHIPS]
        rids = [c["run_id"] for c in chips]
        succ, n, aborted = pooled_counts(args.out_root, rids)
        if not n:
            continue
        # Excess aborts only: what the cell aborts beyond its own clean control.
        base = clean_abort.get(model, 0.0)
        excess = max(0.0, (aborted / n) - base) / max(1e-9, 1.0 - base)
        d = may_declare_early_floor(succ, n, clean[model],
                                    n_aborted=int(round(excess * n)),
                                    min_n=1)
        tag = "EARLY-FLOOR" if d.declare else "continue"
        print(f"{model:<15} {pr:<9} {n:>6} {d.accuracy*100:>6.1f}% "
              f"{d.cp_upper*100:>8.2f}% {d.threshold*100:>6.1f}% "
              f"{d.abort_rate*100:>6.1f}%  {tag}")
        if d.declare:
            declared.append((model, pr, d, rids))
            if args.write:
                log_early_floor(d, f"{model}/{pr}", rids,
                                os.path.join(args.out_root, "registry.jsonl"))

    print(f"\n{len(declared)} cell(s) declared early-floor "
          f"(rule: CP upper < {FUTILITY_ACC_FRACTION:g} x clean, "
          f"or abort rate >= {FUTILITY_ABORT_RATE:.0%})")
    if declared:
        print("\nThese need no further chips.  Their verdict is computed from "
              "partial data\nand annotated early-floor; the CI upper bound is "
              "the defensible statistic (§2).")
    dead_presets = sorted({p for _, p, _, _ in declared})
    live = sorted(set(p for _, p in cells) - set(dead_presets) - {CONTROL})
    print(f"\ndead presets   : {dead_presets}")
    print(f"live presets   : {[CONTROL] + live}  <- these still need chips")
    if not args.write:
        print("\n(dry run -- pass --write to record declarations in the "
              "registry)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
