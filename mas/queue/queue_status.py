#!/usr/bin/env python3
"""
queue_status.py -- what is still pending, across every planned block.

The registry is the source of truth: a cell counts as done when a `done`
record exists for its run_id, exactly as run_mas.py's own skip logic decides
(runner.registry_has_done).  Nothing here writes anything.

Usage:
    python3 queue_status.py                 # summary per block
    python3 queue_status.py --cells P9a     # every cell of one block
    python3 queue_status.py --ready         # blocks whose gate is satisfied
    python3 queue_status.py --next          # the single next block to run
    python3 queue_status.py --manifest queue/confirmatory_draft.tsv
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MAS, "src"))

from mas.harness.runner import run_id_for, variant_tag  # noqa: E402


def parse_flags(flags: str):
    """The run_mas.py flags that enter a run_id: variant fields, --age and
    --cadence.  Other flags (budget, batch size, floor_ref ...) do not."""
    import argparse, shlex
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--periphery", default="ideal")
    ap.add_argument("--digital_modules", default="")
    ap.add_argument("--rotate", default="none")
    ap.add_argument("--thinking", default="default")
    ap.add_argument("--calib_subset", default="")
    ap.add_argument("--adc_fs", default="dynamic")
    ap.add_argument("--adc_fs_pct", type=float, default=None)
    ap.add_argument("--read_seed", type=int, default=0)
    ap.add_argument("--lin_attn", default="torch")
    ap.add_argument("--rescale", default="none")
    ap.add_argument("--prompt", default="chat0")
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--subset", default="gsm8k_500_v1")
    ap.add_argument("--incoherence_abort", type=float, default=None)
    ap.add_argument("--age", default=None)
    ap.add_argument("--cadence", default=None)
    a, _ = ap.parse_known_args(shlex.split(flags if flags != "-" else ""))
    return a


def variant_of(flags: str) -> str:
    """The run_id variant tag a block's flags produce (runner.variant_tag),
    with the same arguments run_mas.py passes (incl. --subset, which only
    the battery task hashes)."""
    a = parse_flags(flags)
    if a.incoherence_abort is not None:
        from mas.harness.incoherence import spec
    return variant_tag(periphery=a.periphery,
                       digital_modules=a.digital_modules, rotate=a.rotate,
                       thinking=a.thinking, calib_subset=a.calib_subset,
                       adc_fs=a.adc_fs, adc_fs_pct=a.adc_fs_pct,
                       read_seed=a.read_seed, lin_attn=a.lin_attn,
                       rescale=a.rescale, prompt=a.prompt, task=a.task,
                       subset=a.subset,
                       incoherence=(spec(a.incoherence_abort)
                                    if a.incoherence_abort is not None else ""))


def age_cadence(flags: str, p):
    """run_mas.py's rule: --age / --cadence override the preset defaults;
    --cadence never means no renormalisation."""
    a = parse_flags(flags)
    age = a.age or p.default_age
    if a.cadence is not None:
        cad = None if a.cadence == "never" else int(a.cadence)
    else:
        cad = p.default_cadence
    return age, cad


from mas.noise.primitives import Preset            # noqa: E402

MANIFEST = os.path.join(HERE, "confirmatory_draft.tsv")
REGISTRY = os.path.join(MAS, "artifacts", "registry.jsonl")
PRESET_DIR = os.path.join(MAS, "configs", "presets")

COLS = ["block", "model", "presets", "seeds", "layer", "flags",
        "min_gb", "est_min", "gate", "note"]


def read_manifest(path=MANIFEST):
    blocks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] == "block":          # header
                continue
            if len(parts) != len(COLS):
                raise ValueError(
                    f"manifest row has {len(parts)} fields, expected "
                    f"{len(COLS)} -- tabs, not spaces:\n  {line!r}")
            blocks.append(dict(zip(COLS, parts)))
    return blocks


def registry_state(path=REGISTRY):
    """run_id -> 'done' | 'failed'.  'done' wins; the registry is append-only."""
    state = {}
    if not os.path.exists(path):
        return state
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid, st = r.get("run_id"), r.get("status")
            if not rid or st not in ("done", "failed"):
                continue
            if state.get(rid) != "done":
                state[rid] = st
    return state


_preset_cache: dict[str, Preset] = {}


def load_preset(pid):
    if pid not in _preset_cache:
        _preset_cache[pid] = Preset.from_yaml(
            os.path.join(PRESET_DIR, f"{pid}.yaml"))
    return _preset_cache[pid]


def cells_of(block):
    """Every run_id this block would produce, in run_mas.py's own scheme
    (age and cadence from --age / --cadence when the flags give them, else
    from the preset)."""
    out = []
    flags = block.get("flags", "-")
    v = variant_of(flags)
    for pid in block["presets"].split():
        p = load_preset(pid)
        age, cad = age_cadence(flags, p)
        for seed in block["seeds"].split():
            out.append((pid, int(seed),
                        run_id_for(block["layer"], block["model"], pid,
                                   age, cad, int(seed), variant=v)))
    return out


def summarise(blocks, state):
    rows, done_ids = [], set()
    for b in blocks:
        cells = cells_of(b)
        done = [c for c in cells if state.get(c[2]) == "done"]
        failed = [c for c in cells if state.get(c[2]) == "failed"]
        pending = [c for c in cells if c[2] not in state]
        rows.append(dict(block=b, cells=cells, done=done,
                         failed=failed, pending=pending,
                         hours=len(pending) * int(b["est_min"]) / 60.0))
        if not pending:
            done_ids.add(b["block"])
    return rows, done_ids


def gate_ok(row, complete):
    g = row["block"]["gate"]
    return g == "-" or g in complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", metavar="BLOCK",
                    help="list every cell of one block with its state")
    ap.add_argument("--ready", action="store_true",
                    help="only blocks whose gate is satisfied")
    ap.add_argument("--next", action="store_true",
                    help="print the next block id to run, and nothing else")
    ap.add_argument("--manifest", default=MANIFEST,
                    help="manifest to read (e.g. queue/confirmatory_draft.tsv)")
    args = ap.parse_args()

    blocks = read_manifest(args.manifest)
    state = registry_state()
    rows, complete = summarise(blocks, state)

    if args.cells:
        row = next((r for r in rows if r["block"]["block"] == args.cells), None)
        if row is None:
            sys.exit(f"no such block: {args.cells}")
        for pid, seed, rid in row["cells"]:
            print(f"  {state.get(rid, 'pending'):<8} {rid}")
        return

    runnable = [r for r in rows if r["pending"] and gate_ok(r, complete)]

    if args.next:
        if not runnable:
            print("")
            return
        print(runnable[0]["block"]["block"])
        return

    show = runnable if args.ready else rows
    print(f"{'block':<7} {'model':<14} {'done':>5} {'fail':>5} {'pend':>5} "
          f"{'GPU-h':>7}  {'gpu':>4}  gate")
    print("-" * 78)
    total = 0.0
    for r in show:
        b = r["block"]
        blocked = "" if gate_ok(r, complete) else f"  BLOCKED on {b['gate']}"
        total += r["hours"]
        print(f"{b['block']:<7} {b['model']:<14} {len(r['done']):>5} "
              f"{len(r['failed']):>5} {len(r['pending']):>5} "
              f"{r['hours']:>7.1f}  {b['min_gb']:>3}GB  "
              f"{b['gate']}{blocked}")
    print("-" * 78)
    print(f"{'':<7} {'remaining':<14} {'':>5} {'':>5} "
          f"{sum(len(r['pending']) for r in show):>5} {total:>7.1f}")

    if not args.ready:
        rdy = [r["block"]["block"] for r in runnable]
        print(f"\nready to run now: {' '.join(rdy) if rdy else '(none)'}")
        blocked = [r["block"]["block"] for r in rows
                   if r["pending"] and not gate_ok(r, complete)]
        if blocked:
            print(f"waiting on a gate:  {' '.join(blocked)}")


if __name__ == "__main__":
    main()
