"""
Gate G31 -- the AIHWKit PCMLikeNoiseModel as a simulator noise law.

The port (pcm_drift_aihwkit.py) is bit-identical to aihwkit 1.1.0 (gate
test_pcm_drift_aihwkit.py).  This gate pins the wiring: a preset with
sigma_prog.law = drift.law = aihwkit_pcm, taken through NoisyLinear.program
-> set_age -> the effective weight, must

  * reproduce the aihwkit fixture bit for bit (float32, CPU) at every fixture
    age and parameter set, as one tile with compensation off; with global
    drift compensation on, equal the drifted fixture times aihwkit's alpha;
  * tile like aihwkit (get_split_sizes), each tile with its own max|W|, alpha;
  * be the same chip at every age, whatever order ages are visited;
  * release its per-tile state on finalize without changing the weight;
  * leave every existing preset untouched (the law needs both halves set).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MAS, "src"))

from mas.noise import primitives as P                            # noqa: E402
from mas.noise.noisy_linear import NoisyLinear                   # noqa: E402
from mas.noise.pcm_drift_aihwkit import (PCMLikeNoise,           # noqa: E402
                                         global_drift_alpha)

FIX = os.path.join(MAS, "tests", "fixtures", "pcm_aihwkit_ref.pt")
PRESETS = os.path.join(MAS, "configs", "presets")


@pytest.fixture(scope="module")
def ref():
    if not os.path.exists(FIX):
        pytest.skip("fixture missing")
    return torch.load(FIX, weights_only=False)


def _preset(tile_in=0, tile_out=0, comp="none", **kw):
    p = P.Preset(preset_id="aihw_t", sigma_prog=0.0, sigma_read=0.0,
                 b_cell=32, slices=1, b_dac=16, b_adc=16, kappa=0.0,
                 rho_stuck=0.0, drift_law="aihwkit_pcm",
                 prog_law="aihwkit_pcm")
    p.aihwkit_pcm = P.aihwkit_pcm_params(dict(kw, tile_in=tile_in,
                                              tile_out=tile_out,
                                              compensation=comp))
    return p


def _layer(W):
    lin = nn.Linear(W.shape[1], W.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(W)
    return NoisyLinear(lin)


def _eq(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a, b), f"max |diff| {float((a - b).abs().max()):.3e}"


@pytest.mark.parametrize("name", ["default", "custom", "coeff"])
@pytest.mark.parametrize("comp", ["none", "global"])
def test_noisylinear_matches_the_aihwkit_fixture(ref, monkeypatch, name, comp):
    c = ref["cases"][name]
    nl = _layer(ref["W"])
    nl.program(seed=c["prog_seed"], preset=_preset(comp=comp, **c["kwargs"]))
    _eq(nl.state.W_chip, c["W_prog"])
    (_, _, _, _, Wp, nus, _), = nl.state.pcm_tiles
    for a, b in zip(nus, c["nu"]):
        _eq(a, b)
    seeds = {t: s for t, (s, _) in c["drift"].items()}
    monkeypatch.setattr(P, "aihwkit_age_seed",
                        lambda layer_seed, t: seeds[float(t)])
    for t, (_, Wd) in c["drift"].items():
        nl.set_age(t)
        got = nl._effective_weight()
        if comp == "none":
            _eq(got, Wd)
        else:
            alpha = float(c["alpha"][t])
            assert torch.allclose(got, Wd * alpha, rtol=1e-6, atol=0)
            _eq(got, Wd * global_drift_alpha(c["W_prog"], Wd))


def test_split_sizes_are_aihwkits():
    assert P.aihwkit_split_sizes(3072, 512) == [512] * 6
    assert P.aihwkit_split_sizes(32064, 512) == [509] * 60 + [508] * 3
    assert P.aihwkit_split_sizes(100, 0) == [100]
    t = P.aihwkit_tiles((5, 7), tile_in=3, tile_out=2)
    # input block outer, output block inner; in 7 -> 3+2+2, out 5 -> 2+2+1...
    assert t[:3] == [(0, 2, 0, 3), (2, 4, 0, 3), (4, 5, 0, 3)]
    assert len(t) == 9 and t[3] == (0, 2, 3, 5)


def test_tiled_mapping_matches_the_port_per_tile():
    torch.manual_seed(7)
    W = torch.randn(48, 40) * 0.05
    W[3, 7] = 0.9                        # one tile's outlier must not set
    p = _preset(tile_in=16, tile_out=20, comp="global")   # the others' scale
    nl = _layer(W)
    nl.program(seed=11, preset=p)
    nl.set_age(86400.0)
    got = nl._effective_weight()

    m = PCMLikeNoise()
    g = torch.Generator().manual_seed(11)
    tiles = P.aihwkit_tiles((48, 40), 16, 20)
    assert len(tiles) == 9               # in 40 -> 14+13+13; out 48 -> 16 x 3
    progs = [(r0, r1, c0, c1, *m.program(W[r0:r1, c0:c1].clone(), g))
             for r0, r1, c0, c1 in tiles]
    gd = torch.Generator().manual_seed(P.aihwkit_age_seed(nl._prog_seed,
                                                          86400.0))
    exp = torch.empty_like(W)
    for r0, r1, c0, c1, Wp, nus in progs:
        _eq(nl.state.W_chip[r0:r1, c0:c1], Wp)
        Wt = m.drift(Wp, nus, 86400.0, gd)
        exp[r0:r1, c0:c1] = Wt * global_drift_alpha(Wp, Wt)
    _eq(got, exp)
    # per-tile scale: the tile without the outlier uses its own max|W|
    untiled = _layer(W)
    untiled.program(seed=11, preset=_preset(comp="global"))
    assert not torch.equal(untiled.state.W_chip, nl.state.W_chip)


def test_row_weight_scaling_is_the_port_on_the_remapped_tile():
    """weight_scaling row (aihwkit omega 1, columnwise): each output row is
    divided by its max|W| before mapping, multiplied back at the output."""
    torch.manual_seed(8)
    W = torch.randn(24, 20) * 0.05
    nl = _layer(W)
    nl.program(seed=4, preset=_preset(tile_in=10, tile_out=12, comp="global",
                                      weight_scaling="row"))
    nl.set_age(3600.0)
    got = nl._effective_weight()
    m = PCMLikeNoise()
    g = torch.Generator().manual_seed(4)
    progs = []
    for r0, r1, c0, c1 in P.aihwkit_tiles((24, 20), 10, 12):
        w = W[r0:r1, c0:c1]
        sc = w.abs().amax(1, keepdim=True)
        progs.append((r0, r1, c0, c1, sc, *m.program(w / sc, g)))
    gd = torch.Generator().manual_seed(P.aihwkit_age_seed(nl._prog_seed, 3600.0))
    exp = torch.empty_like(W)
    for r0, r1, c0, c1, sc, Wp, nus in progs:
        Wt = m.drift(Wp, nus, 3600.0, gd)
        exp[r0:r1, c0:c1] = Wt * global_drift_alpha(Wp, Wt) * sc
    _eq(got, exp)
    # much smaller error than the per-tile mapping on heavy-tailed rows
    assert float((got - W).norm() / W.norm()) < 0.5


def test_same_chip_at_every_age_and_order_independent():
    torch.manual_seed(3)
    W = torch.randn(40, 24) * 0.02
    ages = [60.0, 3600.0, 86400.0, 2592000.0, 31536000.0]
    a, b = _layer(W), _layer(W)
    p = _preset(tile_in=8, tile_out=16, comp="global")
    a.program(seed=5, preset=p)
    b.program(seed=5, preset=p)
    _eq(a.state.W_chip, b.state.W_chip)
    fwd, bwd = {}, {}
    for t in ages:
        a.set_age(t)
        fwd[t] = a._effective_weight().clone()
    for t in reversed(ages):
        b.set_age(t)
        bwd[t] = b._effective_weight().clone()
    for t in ages:
        _eq(fwd[t], bwd[t])
    # drift grows with age: mean |W - W_prog| before compensation is not
    # observable after it, but the weights at different ages differ.
    assert not torch.equal(fwd[60.0], fwd[31536000.0])


def test_finalize_releases_tiles_and_keeps_the_weight():
    torch.manual_seed(1)
    W = torch.randn(32, 16) * 0.03
    nl = _layer(W)
    nl.program(seed=2, preset=_preset(tile_in=8, tile_out=8, comp="global"))
    nl.set_age(3600.0)
    w = nl._effective_weight().clone()
    nl.finalize(drop_ideal=True)
    assert nl.state.pcm_tiles is None
    _eq(nl._effective_weight(), w)
    x = torch.randn(3, 16)
    with torch.no_grad():
        _eq(nl(x), x @ w.T)            # converters bypassed: an exact MAC


def test_bf16_and_fp16_weights_are_computed_in_float32():
    torch.manual_seed(4)
    W = torch.randn(16, 16) * 0.05
    for dt in (torch.float16, torch.bfloat16):
        lin = nn.Linear(16, 16, bias=False).to(dt)
        with torch.no_grad():
            lin.weight.copy_(W.to(dt))
        nl = NoisyLinear(lin)
        nl.program(seed=9, preset=_preset())
        assert nl.state.W_chip.dtype == dt
        (_, _, _, _, Wp, _, _), = nl.state.pcm_tiles
        assert Wp.dtype == torch.float32
        _eq(nl.state.W_chip, Wp.to(dt))
        nl.set_age(60.0)
        assert nl._effective_weight().dtype == dt


def test_existing_presets_are_untouched_and_the_law_needs_both_halves(tmp_path):
    for f in sorted(os.listdir(PRESETS)):
        if not f.endswith(".yaml"):
            continue
        p = P.Preset.from_yaml(os.path.join(PRESETS, f))
        if "aihwkit_drift" in f:
            assert p.prog_law == p.drift_law == "aihwkit_pcm"
            assert p.aihwkit_pcm is not None
        else:
            assert p.aihwkit_pcm is None and p.drift_law != "aihwkit_pcm"
    bad = tmp_path / "bad.yaml"
    bad.write_text("preset_id: bad\nsigma_prog: {law: aihwkit_pcm, value: 0}\n"
                   "drift: {law: none}\n")
    with pytest.raises(ValueError):
        P.Preset.from_yaml(str(bad))
    assert P.drift_factor(None, _preset(), 3600.0) is None
    assert P.AGE_SECONDS["1min"] == 60.0


def test_anchor_preset_is_aihwkits_default_model():
    path = os.path.join(PRESETS, "pcm_aihwkit_drift.yaml")
    if not os.path.exists(path):
        pytest.skip("anchor preset not written")
    p = P.Preset.from_yaml(path)
    q = p.aihwkit_pcm
    assert (q["g_max"], q["g_min"], q["t_read"], q["t_0"]) == (25.0, 0.0,
                                                              250e-9, 20.0)
    assert (q["prog_noise_scale"], q["read_noise_scale"],
            q["drift_scale"]) == (1.0, 1.0, 1.0)
    assert q["prog_coeff"] is None and q["compensation"] == "global"
    assert (q["tile_in"], q["tile_out"]) == (512, 512)
    assert q["weight_scaling"] == "none"
    assert (p.b_cell, p.b_dac, p.b_adc, p.sigma_read, p.kappa,
            p.rho_stuck) == (32, 16, 16, 0.0, 0.0, 0.0)
