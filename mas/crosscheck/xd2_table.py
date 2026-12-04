#!/usr/bin/env python
"""xd2_table.py [preset-substring ...]: per-chip accuracy and mean of the XD cells."""
import glob, json, os, sys, collections
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts", "metrics")
subs = sys.argv[1:]
rows = collections.defaultdict(list)
for f in glob.glob(M + "/MAS-XD-*"):
    d = json.load(open(f))
    if subs and not any(s == d["preset"] or (s.endswith("*") and d["preset"].startswith(s[:-1])) for s in subs):
        continue
    rows[(d["preset"], d["age"])].append((d["seed"], 100 * d["accuracy"], d["rho_W_global"]))
order = {"1min": 0, "1h": 1, "1day": 2, "1month": 3, "1year": 4}
for k in sorted(rows, key=lambda k: (k[0], order.get(k[1], 9))):
    v = sorted(rows[k]); n = len(v)
    print(f"{k[0]:38s} {k[1]:7s} n={n:2d} mean={sum(x[1] for x in v)/n:6.2f} rho={sum(x[2] for x in v)/n:.3f}  chips=" + " ".join(f"{x[1]:.2f}" for x in v))
