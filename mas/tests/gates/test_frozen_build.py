"""
Gate G32 -- the current build reproduces a frozen fixture byte for byte.

Per-change bit-identity gates compare each change with the build before it;
this gate compares the build with a fixed end-to-end output, so a drift
accumulated over several changes (or an environment change) is caught.

G32a  every cell in tests/fixtures/g32_frozen_build/ is re-run through
      run_mas.py (scratch --out_root, layer G32) and must match the fixture:
      every row field (completion_text byte for byte, scoring, termination,
      token counts), and every non-timing metric (accuracy, rho_W, rates).
G32b  provenance: sim_src changes when any numeric source file changes,
      covers convert.cu, and is not an input to run_id / the variant hash.

The fixture is made by tests/fixtures/make_g32_frozen_build.py; the cell
definitions live there.  Needs CUDA and the two models in the HF cache.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
FIX = os.path.join(MAS, "tests", "fixtures")
sys.path.insert(0, os.path.join(MAS, "src"))
sys.path.insert(0, FIX)

from mas.harness import provenance                               # noqa: E402

# Fields that are wall-clock or machine facts, not results.
TIMING = {"gpu_seconds"}


def _manifest():
    p = os.path.join(FIX, "g32_frozen_build", "manifest.json")
    return json.load(open(p)) if os.path.isfile(p) else {"cells": {}}


CELLS = sorted(_manifest()["cells"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", CELLS)
def test_g32a_frozen_fixture_reproduces(name, tmp_path):
    import make_g32_frozen_build as mk
    fx = _manifest()["cells"][name]
    assert fx["args"] == mk.CELLS[name] + mk.COMMON, \
        "fixture was frozen with different arguments; re-freeze deliberately"
    got = mk.run_cell(name, str(tmp_path))
    assert got["run_id"] == fx["run_id"]

    want = [json.loads(l) for l in
            open(os.path.join(FIX, "g32_frozen_build", f"{name}.results.jsonl"))]
    have = [json.loads(l) for l in open(got["results"])]
    assert [r["qid"] for r in have] == [r["qid"] for r in want]
    bad = [(w["qid"], k) for w, h in zip(want, have)
           for k in sorted(set(w) | set(h)) if w.get(k) != h.get(k)]
    assert not bad, (f"{len(bad)} row fields differ from the frozen build "
                     f"(first {bad[:5]}); frozen sim_src {fx['sim_src']}, "
                     f"now {provenance.build_record()['sim_src']}")

    wm = json.load(open(os.path.join(FIX, "g32_frozen_build",
                                     f"{name}.metrics.json")))
    hm = json.load(open(got["metrics"]))
    diff = {k: (wm.get(k), hm.get(k)) for k in set(wm) | set(hm)
            if k not in TIMING and wm.get(k) != hm.get(k)}
    assert not diff, f"metrics differ: {diff}"


def test_g32a_fixture_present():
    """The fixture must exist; an empty parametrisation would pass silently."""
    assert set(CELLS) >= {"smol_grid", "q08_fefet"}, CELLS


def test_g32b_sim_src_sees_every_numeric_file(tmp_path):
    for rel in provenance.NUMERIC_SOURCES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(os.path.join(MAS, rel), dst)
    base = provenance.combined_hash(provenance.source_hashes(str(tmp_path)))
    assert base == provenance.combined_hash(provenance.source_hashes(MAS))
    assert "src/mas/noise/csrc/convert.cu" in provenance.NUMERIC_SOURCES
    for rel in provenance.NUMERIC_SOURCES:
        p = tmp_path / rel
        orig = p.read_bytes()
        p.write_bytes(orig + b"\n")
        h = provenance.combined_hash(provenance.source_hashes(str(tmp_path)))
        assert h != base, f"sim_src blind to {rel}"
        p.write_bytes(orig)


def test_g32b_sim_src_not_in_run_id():
    """Provenance is recorded beside the run_id, never hashed into it."""
    from mas.harness import runner
    from mas.harness.runner import RunConfig
    from mas.noise.primitives import Preset
    src = open(runner.__file__, encoding="utf-8").read()
    assert "provenance" not in src and "sim_src" not in src
    p = Preset.from_yaml(os.path.join(MAS, "configs", "presets", "sram.yaml"))
    cfg = RunConfig(model_id="m", model_short="smollm2_360m", preset=p,
                    seed=0, age="fresh", cadence=None, layer="A",
                    n_questions=8, subset="gsm8k_500_v1",
                    out_root="/nonexistent")
    rec = provenance.build_record()
    assert set(rec) == {"sim_src", "sim_src_files", "git_commit",
                        "git_dirty", "env"}
    assert {"torch", "cuda", "transformers"} <= set(rec["env"])
    blob = json.dumps(cfg.variant, sort_keys=True) + cfg.run_id
    assert rec["sim_src"] not in blob and "sim_src" not in blob
