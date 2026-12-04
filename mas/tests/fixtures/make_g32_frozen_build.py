"""
Freeze the gate-G32 fixture: tiny end-to-end cells the current build must
reproduce byte for byte.

Run ONCE, on a build already shown to reproduce saved discovery cells
(E21 resolution), with CUDA_VISIBLE_DEVICES set explicitly:

    CUDA_VISIBLE_DEVICES=2 .venv/bin/python mas/tests/fixtures/make_g32_frozen_build.py

It runs every cell of CELLS through run_mas.py into a scratch root and
copies each cell's results .jsonl and metrics .json, plus the registry
'done' record, to tests/fixtures/g32_frozen_build/.  Re-freezing is a
deliberate act: it declares a new reference build, and must be recorded
 with the reason.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "g32_frozen_build")

# name -> run_mas.py arguments (layer G32 never exists in the main registry;
# --out_root is always a scratch directory).  Chosen to cover, cheaply:
#   smol_grid  -- fp32, ideal periphery, dynamic ADC, DAC, bit slicing,
#                 seeded read noise, fused kernel row layout (SmolLM2-360M);
#   q08_fefet  -- bf16, realistic periphery, frozen ADC calibrated on the
#                 confirmatory calibration set, drift at 1 month with renorm,
#                 read noise, fused column-chunk / 16-byte layouts, the
#                 Gated-DeltaNet reference kernel (Qwen3.5-0.8B, no thinking).
CELLS = {
    "smol_grid": ["--models", "smollm2_360m", "--presets", "grid_b2_r069",
                  "--n", "16", "--batch_size", "16", "--budget_tokens", "256"],
    "q08_fefet": ["--models", "qwen35_0p8b", "--presets", "fefet_v2_read005",
                  "--thinking", "off", "--periphery", "realistic",
                  "--adc_fs", "frozen", "--calib_subset", "gsm8k_train_cal256",
                  "--n", "8", "--batch_size", "8", "--budget_tokens", "128"],
}
COMMON = ["--layer", "G32", "--seeds", "0"]


def run_cell(name: str, root: str) -> dict:
    """Run one cell into `root`; return {'results','metrics','registry'}."""
    cmd = [sys.executable, os.path.join(MAS, "run_mas.py"), *CELLS[name],
           *COMMON, "--out_root", root]
    r = subprocess.run(cmd, cwd=MAS, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{name}: run_mas.py failed\n{r.stdout[-3000:]}\n"
                           f"{r.stderr[-3000:]}")
    done = [json.loads(l) for l in open(os.path.join(root, "registry.jsonl"))
            if l.strip()]
    done = [d for d in done if d.get("status") == "done"]
    if len(done) != 1:
        raise RuntimeError(f"{name}: expected one done record, got {len(done)}")
    rid = done[0]["run_id"]
    return {"run_id": rid,
            "results": os.path.join(root, "results", f"{rid}.jsonl"),
            "metrics": os.path.join(root, "metrics", f"{rid}.json"),
            "registry": done[0]}


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    manifest = {"cells": {}, "note": __doc__.strip().splitlines()[0]}
    for name in CELLS:
        with tempfile.TemporaryDirectory() as root:
            got = run_cell(name, root)
            shutil.copy(got["results"], os.path.join(OUT, f"{name}.results.jsonl"))
            shutil.copy(got["metrics"], os.path.join(OUT, f"{name}.metrics.json"))
            reg = got["registry"]
            manifest["cells"][name] = {
                "args": CELLS[name] + COMMON, "run_id": got["run_id"],
                "sim_impl": reg.get("sim_impl"), "sim_src": reg.get("sim_src"),
                "git_commit": reg.get("git_commit"),
                "gpu_name": reg.get("gpu_name"), "accuracy": reg.get("accuracy"),
                "rho_W_global": reg.get("rho_W_global")}
            print(name, got["run_id"], reg.get("accuracy"), flush=True)
    from mas.harness.provenance import build_record                # noqa
    manifest["build"] = build_record()
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(MAS, "src"))
    sys.exit(main())
