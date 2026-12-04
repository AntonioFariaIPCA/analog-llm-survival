"""
Gate -- queue/confirmatory_draft.tsv is a well-formed confirmatory (Phase C)
manifest whose cells collide with nothing.  Every cell's run_id is planned
exactly as run_mas.py plans it, without loading a model.  The run_id does not
hash --budget_tokens, --subset, --floor_ref or --batch_size, so two rows that
differ only there would silently skip one another.

    python tests/gates/test_confirmatory_draft.py            # report + cost
    python tests/gates/test_confirmatory_draft.py --write-presets DIR
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MAS, "src"))

from mas.harness.incoherence import spec as t5_spec              # noqa: E402
from mas.harness.runner import run_id_for, variant_tag           # noqa: E402
from mas.noise.primitives import Preset                          # noqa: E402

DRAFT = os.path.join(MAS, "queue", "confirmatory_draft.tsv")
REGISTRY = os.path.join(MAS, "artifacts", "registry.jsonl")
PRESET_DIR = os.path.join(MAS, "configs", "presets")
COLS = ["block", "model", "presets", "seeds", "layer", "flags",
        "min_gb", "est_min", "gate", "note"]

QWEN35 = {"qwen35_0p8b", "qwen35_2b", "qwen35_4b", "qwen35_9b"}
DIFFUSION = {"llada_8b", "dream_7b_t02", "dream_7b"}
BUDGET = {("qwen35_0p8b", "off"): 8192, ("qwen35_2b", "off"): 8176,
          ("qwen35_4b", "off"): 995, ("qwen35_9b", "off"): 2939,
          ("qwen35_0p8b", "on"): 8192, ("qwen35_2b", "on"): 8192,
          ("qwen35_4b", "on"): 8192, ("qwen35_9b", "on"): 8192,
          ("qwen25_7b", "default"): 522}


# Converter-sweep presets, id -> (parent, quant overrides, role), checked against files.
def _draft_specs():
    d = {}
    for b in range(4, 11):
        d[f"sram_dac{b}"] = ("sram", {"b_dac": b, "b_adc": 10},
                             f"H2 DAC sweep on the sram H2 preset (C-R9): b_dac={b}, "
                             f"b_adc held at 10 (grid_b2_r069 convention).")
        if b < 10:          # ADC 10 / DAC 8 is sram_dac8: one cell, not two
            d[f"sram_adc{b}"] = ("sram", {"b_dac": 8, "b_adc": b},
                                 f"H2 ADC sweep on the sram H2 preset (C-R9): b_adc={b}, "
                                 f"b_dac held at 8 (grid_b2_r069 convention).")
    for b in (9, 10):
        d[f"grid_b2_r069_dac{b}"] = ("grid_b2_r069", {"b_dac": b, "b_adc": 10},
                                     f"H2 DAC sweep upper points for LLaDA: b_dac={b}.")
        d[f"fq_dac{b}"] = ("fq_ref", {"b_dac": b, "b_adc": 10},
                           f"Fake-quant twin, DAC {b}, ADC 10.")
    d["grid_b2_r069_adc9"] = ("grid_b2_r069", {"b_dac": 8, "b_adc": 9},
                              "H2 ADC sweep point 9 for LLaDA (10 = grid_b2_r069).")
    d["fq_adc9"] = ("fq_ref", {"b_dac": 8, "b_adc": 9}, "Fake-quant twin, DAC 8, ADC 9.")
    return d


SWEEP_PRESETS = _draft_specs()
DRAFT_PRESETS = SWEEP_PRESETS


def draft_preset_yaml(pid: str) -> dict:
    import yaml
    parent, q, role = DRAFT_PRESETS[pid]
    with open(os.path.join(PRESET_DIR, f"{parent}.yaml"), encoding="utf-8") as f:
        d = yaml.safe_load(f)
    d = copy.deepcopy(d)
    d["preset_id"] = pid
    d["display_name"] = f"{d.get('display_name', parent)} [DAC {q['b_dac']} / ADC {q['b_adc']}]"
    d["provenance"] = {"doc": f"derived from {parent}.yaml -- N7 confirmatory draft 2026-09-29",
                       "table": "n/a", "confidence": "high"}
    d["role"] = (f"NOT a device. Converter sweep point derived from {parent}: identical "
                 f"in every other field. {role}")
    quant = dict(d.get("quant", {}) or {})
    quant.pop("adc_sweep", None)
    quant.update(q)
    d["quant"] = quant
    return d


_CACHE: dict = {}


def load_preset(pid: str, tmp: str | None = None) -> Preset:
    """From disk only (configs/presets); `tmp` is ignored."""
    if pid not in _CACHE:
        path = os.path.join(PRESET_DIR, f"{pid}.yaml")
        if not os.path.exists(path):
            raise KeyError(f"preset {pid!r} is not a file in {PRESET_DIR}")
        _CACHE[pid] = Preset.from_yaml(path)
    return _CACHE[pid]


# Manifest parsing and run_id planning (run_mas.py's rules)
def read_rows(path=DRAFT):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] == "block":
                continue
            assert len(parts) == len(COLS), f"line {n}: {len(parts)} fields"
            r = dict(zip(COLS, parts))
            r["line"] = n
            rows.append(r)
    return rows


def parse_flags(flags: str):
    ap = argparse.ArgumentParser(add_help=False)
    for k, d in (("--periphery", "ideal"), ("--digital_modules", ""),
                 ("--rotate", "none"), ("--thinking", "default"),
                 ("--calib_subset", ""), ("--adc_fs", "dynamic"),
                 ("--lin_attn", "torch"), ("--rescale", "none"),
                 ("--prompt", "chat0"), ("--task", "gsm8k"),
                 ("--subset", "gsm8k_500_v1"), ("--floor_ref", ""),
                 ("--tf_ref", ""), ("--resume", ""), ("--age", None),
                 ("--cadence", None)):
        ap.add_argument(k, default=d)
    ap.add_argument("--adc_fs_pct", type=float, default=None)
    ap.add_argument("--read_seed", type=int, default=0)
    ap.add_argument("--incoherence_abort", type=float, default=None)
    ap.add_argument("--budget_tokens", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--diffusion_steps", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    a, rest = ap.parse_known_args(shlex.split("" if flags == "-" else flags))
    assert not rest, f"unknown flags {rest}"
    return a


def variant_of(a) -> str:
    return variant_tag(periphery=a.periphery, digital_modules=a.digital_modules,
                       rotate=a.rotate, thinking=a.thinking,
                       calib_subset=a.calib_subset, adc_fs=a.adc_fs,
                       adc_fs_pct=a.adc_fs_pct, read_seed=a.read_seed,
                       lin_attn=a.lin_attn, rescale=a.rescale, prompt=a.prompt,
                       task=a.task, subset=a.subset,
                       incoherence=(t5_spec(a.incoherence_abort)
                                    if a.incoherence_abort is not None else ""))


def cells(row, tmp=None):
    """(preset, seed, run_id) exactly as run_mas.py plans them."""
    a = parse_flags(row["flags"])
    v = variant_of(a)
    out = []
    for pid in row["presets"].split():
        p = load_preset(pid, tmp)
        age = a.age or p.default_age
        if a.cadence is not None:
            cad = None if a.cadence == "never" else int(a.cadence)
        else:
            cad = p.default_cadence
        for s in row["seeds"].split():
            out.append((pid, int(s), run_id_for(row["layer"], row["model"], pid,
                                                age, cad, int(s), variant=v)))
    return out


def registry_ids(path=REGISTRY):
    ids = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["run_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return ids


@pytest.fixture(scope="module")
def rows():
    if not os.path.exists(DRAFT):
        pytest.skip("no draft manifest")
    return read_rows()


@pytest.fixture(scope="module")
def planned(rows):
    return [(r, c) for r in rows for c in cells(r)]


def test_no_collision_with_registry(planned):
    reg = registry_ids()
    hit = sorted({rid for _, (_, _, rid) in planned if rid in reg})
    assert not hit, f"{len(hit)} draft run_ids already in the registry: {hit[:5]}"


def test_no_collision_within_draft(planned):
    seen = {}
    dup = []
    for r, (_, _, rid) in planned:
        if rid in seen:
            dup.append((rid, seen[rid], r["block"]))
        seen[rid] = r["block"]
    assert not dup, dup[:5]


def test_queue_status_plans_the_same_run_ids(rows):
    """queue_status.py must honour --age / --cadence and
    agree with this gate, i.e. with run_mas.py, on every cell."""
    sys.path.insert(0, os.path.join(MAS, "queue"))
    import queue_status
    for r in rows:
        assert queue_status.cells_of(r) == cells(r), r["block"]


def test_blocks_unique_and_gates_exist(rows):
    names = [r["block"] for r in rows]
    assert len(names) == len(set(names))
    for r in rows:
        assert r["gate"] == "-" or r["gate"] in names, r["block"]


SECONDARY = {"ifeval": "ifeval_541", "arc": "arc_challenge_test_1172"}


def is_secondary(r) -> bool:
    return r["block"].startswith("C7")


def test_layer_subset_budget_thinking(rows):
    for r in rows:
        a = parse_flags(r["flags"])
        m = r["model"]
        assert r["layer"] == "C", r["block"]
        assert a.batch_size is None, "one batch per model = discovery default"
        assert int(r["min_gb"]) in (40, 80) and int(r["est_min"]) > 0
        if is_secondary(r):
            # Pre-registered secondary metrics on their frozen sets; AR models
            # only; no GSM8K budget, T5 or floor stop (those are GSM8K rules).
            assert m not in DIFFUSION, r["block"]
            assert SECONDARY.get(a.task) == a.subset, r["block"]
            assert a.budget_tokens is None and a.incoherence_abort is None, r["block"]
            assert not a.floor_ref, r["block"]
            if m in QWEN35:
                assert a.thinking == "off", r["block"]
            continue
        assert a.task == "gsm8k", r["block"]
        assert a.subset == "gsm8k_heldout_819", r["block"]
        if m in QWEN35:
            assert a.thinking in ("on", "off"), f"{r['block']}: explicit --thinking"
            assert a.budget_tokens == BUDGET[(m, a.thinking)], r["block"]
        elif m in DIFFUSION:
            assert a.budget_tokens is None and a.incoherence_abort is None, r["block"]
        else:
            assert a.budget_tokens == BUDGET[(m, "default")], r["block"]
        if m not in DIFFUSION:
            assert a.incoherence_abort == 6.0, f"{r['block']}: T5 armed"


def test_analog_rows_armed(rows, planned):
    clean, clean2 = {}, {}
    for r in rows:
        if r["presets"] == "digital":
            a = parse_flags(r["flags"])
            (_, _, rid), = cells(r)
            if is_secondary(r):
                clean2[(r["model"], a.task)] = r["block"]
            else:
                clean[(r["model"], a.thinking, a.budget_tokens)] = (r["block"], rid)
    for r in rows:
        if r["presets"] == "digital":
            continue
        a = parse_flags(r["flags"])
        assert "digital" not in r["presets"].split()
        assert a.periphery == "realistic" and a.adc_fs == "frozen"
        assert a.calib_subset == "gsm8k_train_cal256"
        if is_secondary(r):
            assert r["gate"] == clean2[(r["model"], a.task)], r["block"]
            continue
        blk, rid = clean[(r["model"], a.thinking, a.budget_tokens)]
        assert a.floor_ref == f"artifacts/results/{rid}.jsonl", r["block"]
        assert r["gate"] == blk or r["gate"].startswith("C2"), r["block"]


DREAM_SWEEPS = ("C2ddr", "C2adr")


def replication(block: str):
    """Chips per cell, by block:
    5 per cell a hypothesis test rests on, 3 per sweep point (converter or
    read-noise dose), 1 per deterministic twin, extra read seed or
    secondary-metric cell; C6a0 = chips 3-4 completing a 3-chip C5 point.
    H4 (C3, C3s) at 3 chips; Dream's converter sweeps at 2.  Qwen3.5-0.8B's
    H4 blocks (suffix q08) at 5 chips (power 0.59 at 3 chips, 0.88 at 5)."""
    if block in DREAM_SWEEPS:
        return ["0", "1"]
    if block.startswith("C3") and block.endswith("q08"):
        return ["0", "1", "2", "3", "4"]
    if block.startswith("C3"):
        return ["0", "1", "2"]
    if block.startswith("C6a0"):
        return ["3", "4"]
    if block.startswith(("C0", "C1r", "C2t", "C6h", "C7")):
        return ["0"]
    if block.startswith(("C2d", "C2a", "C5")):
        return ["0", "1", "2"]
    return ["0", "1", "2", "3", "4"]


def test_chip_counts(rows):
    for r in rows:
        assert r["seeds"].split() == replication(r["block"]), r["block"]


def test_presets_resolve_and_sweep_presets_match_parent(rows):
    for r in rows:
        for pid in r["presets"].split():
            assert load_preset(pid).preset_id == pid
    for pid, (parent, q, _) in SWEEP_PRESETS.items():
        p, pp = load_preset(pid), load_preset(parent)
        assert (p.b_dac, p.b_adc) == (q["b_dac"], q["b_adc"]), pid
        for f in ("sigma_prog", "sigma_read", "b_cell", "slices", "kappa",
                  "rho_stuck", "drift_law", "default_cadence", "default_age",
                  "sigma_read_growth", "prog_law"):
            assert getattr(p, f) == getattr(pp, f), (pid, f)


PRESET_FIELDS = ("sigma_prog", "sigma_read", "b_cell", "slices", "b_dac", "b_adc",
                 "kappa", "rho_stuck", "drift_law", "prog_law", "nu_bar", "sigma_nu",
                 "drift_r", "t0_s", "sigma_read_growth", "default_cadence",
                 "default_age")
# Sourced sigma_read (literature survey, paper Appendix B; current units, R_p 0.0164).
SRC_SIGMA_READ = {"sram": 3.3e-4, "cmos": 5.5e-4, "fefet_v2": 1.74e-3,
                  "reram_v2": 1.04e-3, "pcm_v2": 2.5e-3, "discrete_v2": 0.0166}
SRCPROG_SIGMA_PROG = {"pcm_v2": 0.45, "reram_v2": 0.9, "fefet_v2": 0.27}


@pytest.mark.parametrize("parent", sorted(SRC_SIGMA_READ))
def test_src_presets_change_sigma_read_only(parent):
    pp, p = load_preset(parent), load_preset(f"{parent}_src")
    assert p.sigma_read == SRC_SIGMA_READ[parent]
    for f in PRESET_FIELDS:
        if f != "sigma_read":
            assert getattr(p, f) == getattr(pp, f), (parent, f)
    sr = p.raw["sigma_read"]
    assert sr["source"].startswith("Literature survey of measured CIM macros") and sr["confidence"]
    if parent in SRCPROG_SIGMA_PROG:
        q = load_preset(f"{parent}_srcprog")
        assert q.sigma_prog == SRCPROG_SIGMA_PROG[parent]
        assert q.sigma_read == p.sigma_read
        for f in PRESET_FIELDS:
            if f not in ("sigma_read", "sigma_prog"):
                assert getattr(q, f) == getattr(pp, f), (parent, f)


def _blocks(rows, prefix):
    return [r for r in rows if r["block"].startswith(prefix)]


def test_sourced_survival_map_mirrors_c1(rows):
    """C1s / C1rs = C1 / C1r with every preset replaced by its _src twin and
    nothing else changed (the C1 arm stays: added arm, not a replacement)."""
    c1 = {r["model"]: r for r in rows if r["block"].startswith("C1")
          and not r["block"].startswith(("C1r", "C1e", "C1s"))}
    c1s = {r["model"]: r for r in _blocks(rows, "C1s")}
    assert set(c1) == set(c1s) and len(c1) == 7
    for m, r in c1.items():
        s = c1s[m]
        assert s["presets"].split() == [f"{p}_src" for p in r["presets"].split()]
        assert (s["flags"], s["seeds"], s["gate"]) == (r["flags"], r["seeds"], r["gate"])
    assert len(_blocks(rows, "C1rs")) == 14


def test_dose_curve_grid(rows):
    """C5 + C1e + C1's fefet_v2: sigma_read 0.0003 ... 0.01 on every model,
    everything else fefet_v2 (the dose curve is the primary result)."""
    grid = [0.0003, 0.000625, 0.00125, 0.0025, 0.005, 0.0075, 0.01]
    base = load_preset("fefet_v2")
    by_model = {}
    for r in rows:
        b = r["block"]
        if b.startswith(("C5", "C1e")) or (b.startswith("C1") and not b.startswith(("C1r", "C1s"))):
            a = parse_flags(r["flags"])
            if a.digital_modules or a.read_seed:
                continue
            for pid in r["presets"].split():
                p = load_preset(pid)
                if pid.startswith("fefet_v2"):
                    for f in PRESET_FIELDS:
                        if f != "sigma_read":
                            assert getattr(p, f) == getattr(base, f), (pid, f)
                    by_model.setdefault(r["model"], set()).add(p.sigma_read)
    assert len(by_model) == 7
    for m, s in by_model.items():
        assert sorted(s) == grid, m


def test_h1_twins(rows):
    """C6h: every C1/C1s technology has a converter-only twin with identical
    cell precision and converters, plus its DAC-2 and ADC-2 cells."""
    twin_of = {"sram": "sram_quiet", "cmos": "fq_ref", "fefet_v2": "h1_slice",
               "reram_v2": "h1_slice", "pcm_v2": "h1_slice"}
    minus2 = {"sram_quiet": ("h1_sram_dac6", "h1_sram_adc6"),
              "fq_ref": ("fq_dac6", "fq_adc8"),
              "h1_slice": ("h1_slice_dac6", "h1_slice_adc6")}
    have = {}
    for r in rows:
        if r["block"].startswith(("C6h", "C2t")):
            have.setdefault(r["model"], set()).update(r["presets"].split())
    for m in ("qwen35_0p8b", "qwen35_2b", "qwen35_4b", "qwen35_9b", "qwen25_7b",
              "llada_8b", "dream_7b_t02"):
        for dev, tw in twin_of.items():
            d, t = load_preset(dev), load_preset(tw)
            assert (t.b_cell, t.slices, t.b_dac, t.b_adc) == (d.b_cell, d.slices, d.b_dac, d.b_adc)
            assert t.sigma_prog == t.sigma_read == t.kappa == t.rho_stuck == 0
            assert t.drift_law == "none"
            dac, adc = (load_preset(x) for x in minus2[tw])
            assert (dac.b_dac, dac.b_adc) == (t.b_dac - 2, t.b_adc)
            assert (adc.b_dac, adc.b_adc) == (t.b_dac, t.b_adc - 2)
            assert {tw, *minus2[tw]} <= have[m], (m, dev)


def test_h3a_placement(rows):
    for m in ("qwen35_0p8b", "qwen35_2b", "qwen35_4b", "qwen35_9b"):
        got = sorted(parse_flags(r["flags"]).digital_modules for r in _blocks(rows, "C6a")
                     if r["model"] == m and not r["block"].startswith("C6a0"))
        assert got == ["attn_full", "attn_linear", "head", "mlp"], m
        assert all(r["presets"] == "fefet_v2_read0025" for r in _blocks(rows, "C6a")
                   if r["model"] == m)


def test_h4_sourced_arm_mirrors_c3(rows):
    """C3s = C3 with fefet_v2 -> fefet_v2_src and pcm_v2 -> pcm_v2_src, same
    flags, chips and gate, for every model; no sourced thinking-on cell;
    the 1-month renorm-on sourced cell exists in C1s for every model."""
    c3 = {r["block"][2:]: r for r in _blocks(rows, "C3") if not r["block"].startswith("C3s")}
    c3s = {r["block"][3:]: r for r in _blocks(rows, "C3s")}
    assert set(c3) == set(c3s) and len(c3) == 28
    for k, r in c3.items():
        s = c3s[k]
        assert r["presets"].split() == ["fefet_v2", "pcm_v2"]
        assert s["presets"].split() == ["fefet_v2_src", "pcm_v2_src"]
        assert (s["model"], s["flags"], s["seeds"], s["gate"]) == \
               (r["model"], r["flags"], r["seeds"], r["gate"]), k
    for r in _blocks(rows, "C4"):
        assert not any(p.endswith("_src") for p in r["presets"].split()), r["block"]
    c1s = {r["model"]: r["presets"].split() for r in _blocks(rows, "C1s")
           if not r["block"].startswith("C1rs")}
    for r in c3.values():
        assert {"fefet_v2_src", "pcm_v2_src"} <= set(c1s[r["model"]]), r["model"]


def test_sweeps_cover_4_to_10_bits(rows):
    """Per model, over its C2d + C2a rows together: DAC 4-10 at ADC 10 and
    ADC 4-10 at DAC 8 (the shared DAC 8 / ADC 10 anchor is one cell)."""
    by_model = {}
    for r in rows:
        if r["block"].startswith(("C2d", "C2a")):
            by_model.setdefault(r["model"], []).extend(
                load_preset(pid) for pid in r["presets"].split())
    assert by_model
    for m, ps in by_model.items():
        assert sorted(p.b_dac for p in ps if p.b_adc == 10) == list(range(4, 11)), m
        assert sorted(p.b_adc for p in ps if p.b_dac == 8) == list(range(4, 11)), m
        assert len({(p.b_cell, p.slices, p.sigma_prog, p.sigma_read) for p in ps}) == 1, m


def test_twins_match_sweep_points(rows):
    for r in rows:
        if not r["block"].startswith("C2t"):
            continue
        ps = [load_preset(pid) for pid in r["presets"].split()]
        assert all(p.sigma_prog == 0 and p.sigma_read == 0 and p.rho_stuck == 0 for p in ps)
        assert sorted(p.b_dac for p in ps if p.b_adc == 10) == list(range(4, 11))
        assert sorted(p.b_adc for p in ps if p.b_dac == 8) == list(range(4, 11))


GROUPS = (("C0", "clean"), ("C1rs", "sourced survival map, read seeds"),
          ("C1s", "sourced survival map (N2 arm)"), ("C1r", "survival map, read seeds"),
          ("C1e", "H3e"), ("C1", "survival map (stress presets)"),
          ("C2t", "H2 fake-quant twins"), ("C2", "H2 converter sweeps"),
          ("C3s", "H4 lifetime, sourced presets (D9)"), ("C3", "H4 lifetime"), ("C4", "H3c thinking on"), ("C5", "read-noise dose curve"),
          ("C6h", "H1 twins"), ("C6a", "H3a placement"), ("C7", "secondary metrics"))


def group_of(block):
    return next(name for pre, name in GROUPS if block.startswith(pre))


def cost_report(rows):
    tot, by_model, by_group, n = 0.0, {}, {}, 0
    for r in rows:
        k = len(cells(r))
        h = k * int(r["est_min"]) / 60.0
        n += k
        tot += h
        by_model[r["model"]] = by_model.get(r["model"], 0.0) + h
        g = by_group.setdefault(group_of(r["block"]), [0, 0.0])
        g[0] += k
        g[1] += h
    return n, tot, by_model, by_group


# Floor-stop cost model.  Which cells are expected to hit the in-cell floor
# stop is read from discovery results only:
#   F1 sigma_read >= 0.0075 (fefet_v2, reram_v2, pcm_v2 stress presets, dose
#      point 0.0075): floor on every model (discovery: <= 0.004 at 0.01);
#   F2 sigma_read 0.005 (cmos, fefet_v2_read005): floor on Dream, Qwen3.5-0.8B
#      and 2B only (Dream collapses at 0.005; 2B keeps 0.85 at 0.00125);
#   F3 a converter at 4 bits (every model) or 5 bits (AR models);
#   F4 pcm_v2_src aged without renormalisation (preset note: tile gain -60 %
#      by one month).
# Uncertain cells are counted as full cells, so this errs high.  A floor cell
# stops once 150 reference items are scored: 150 / clean of the 819 items.
CLEAN_ACC = {"qwen35_0p8b": .564, "qwen35_2b": .814, "qwen35_4b": .932, "qwen35_9b": .93,
             "qwen25_7b": .932, "llada_8b": .700, "dream_7b_t02": .818}
FLOOR_FRAGILE = {"qwen35_0p8b", "qwen35_2b", "dream_7b_t02"}


def expected_floor(r, pid, a) -> bool:
    if r["presets"] == "digital" or is_secondary(r):
        return False
    p, m = load_preset(pid), r["model"]
    if p.sigma_read >= 0.0075:
        return True
    if p.sigma_read >= 0.005 and m in FLOOR_FRAGILE:
        return True
    lo = min(p.b_dac, p.b_adc)
    if lo <= 4 or (lo <= 5 and m not in DIFFUSION):
        return True
    return (pid == "pcm_v2_src" and a.cadence == "never"
            and (a.age or p.default_age) != "fresh")


def floor_cost(rows):
    nf, tot, by_group = 0, 0.0, {}
    for r in rows:
        a = parse_flags(r["flags"])
        for pid, _, _ in cells(r):
            h = int(r["est_min"]) / 60.0
            f = expected_floor(r, pid, a)
            if f:
                h *= min(1.0, 150 / CLEAN_ACC[r["model"]] / 819)
            nf += f
            tot += h
            g = by_group.setdefault(group_of(r["block"]), [0, 0.0])
            g[0] += f
            g[1] += h
    return nf, tot, by_group


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-presets", metavar="DIR")
    a = ap.parse_args()
    if a.write_presets:
        import yaml
        os.makedirs(a.write_presets, exist_ok=True)
        for pid in DRAFT_PRESETS:
            p = os.path.join(a.write_presets, f"{pid}.yaml")
            if os.path.exists(p):
                print("exists, not overwritten:", p)
                continue
            with open(p, "w", encoding="utf-8") as f:
                yaml.safe_dump(draft_preset_yaml(pid), f, sort_keys=False)
            print("wrote", p)
        return 0
    rows = read_rows()
    reg = registry_ids()
    n, tot, by_model, by_group = cost_report(rows)
    ids = [c[2] for r in rows for c in cells(r)]
    print(f"{len(rows)} blocks, {n} cells, {len(set(ids))} distinct run_ids, "
          f"{sum(i in reg for i in ids)} already in registry")
    print(f"GPU-h upper bound (no floor stop): {tot:,.0f}")
    for m, h in sorted(by_model.items(), key=lambda x: -x[1]):
        print(f"  {m:<14} {h:8,.0f}")
    print("by block group (cells, GPU-h):")
    nf, ftot, fgroup = floor_cost(rows)
    for g, (k, h) in by_group.items():
        print(f"  {g:<36} {k:5d} {h:8,.0f}   floor model: {fgroup[g][0]:4d} floors {fgroup[g][1]:8,.0f}")
    print(f"with the floor stop (cost model above): {nf} expected floor cells, {ftot:,.0f} GPU-h"
          f" (rough x0.75 of the bound: {0.75 * tot:,.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
