#!/usr/bin/env python
"""
Show the answers of cells that are still running (<rid>.partial.jsonl,
written per batch by generate.py).  Read-only.

  python queue/live.py              # every running cell: count, acc, last answers
  python queue/live.py B0-qwen35_4b # only cells whose run_id contains this
  python queue/live.py -f B0f ...   # follow: re-print every 30 s
  python queue/live.py --text 3     # also print the last 3 completions in full
"""
import argparse
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "artifacts", "results")


def show(pattern, n_last, n_text):
    files = sorted(glob.glob(os.path.join(RES, "*.partial.jsonl")))
    files = [f for f in files if pattern in os.path.basename(f)]
    if not files:
        print("no running cell with live output" +
              (f" matching '{pattern}'" if pattern else ""))
        return
    for f in files:
        rows = []
        for l in open(f, encoding="utf-8"):
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass              # a line still being written, or a stale file
        rid = os.path.basename(f)[:-len(".partial.jsonl")]
        age = time.time() - os.path.getmtime(f)
        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        terms = {}
        for r in rows:
            terms[r["termination"]] = terms.get(r["termination"], 0) + 1
        print(f"\n{rid}\n  {len(rows)} answers, acc={acc:.3f}, "
              f"termination={terms}, last batch {age/60:.0f} min ago")
        for r in (rows[-n_last:] if n_last else []):
            mark = "OK " if r["correct"] else "-- "
            print(f"  {mark}q{r['qid']}: got {r['extracted']!r} "
                  f"gold {r['gold']!r}  [{r['termination']}, "
                  f"{r['n_tokens']} tok]")
        for r in rows[-n_text:] if n_text else []:
            print(f"\n  ---- q{r['qid']} completion ----\n{r['completion_text']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="")
    ap.add_argument("-n", type=int, default=5, help="last answers to list")
    ap.add_argument("--text", type=int, default=0,
                    help="print the last N completions in full")
    ap.add_argument("-f", action="store_true", help="follow (every 30 s)")
    a = ap.parse_args()
    while True:
        show(a.pattern, a.n, a.text)
        if not a.f:
            break
        time.sleep(30)
        print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
