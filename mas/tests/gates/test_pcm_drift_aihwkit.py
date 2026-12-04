"""
Gate -- the port mas.noise.pcm_drift_aihwkit is AIHWKit's PCMLikeNoiseModel.

Reference: tests/fixtures/pcm_aihwkit_ref.pt, produced by aihwkit 1.1.0's own
unmodified Python source (sdist sha256 10315a8b...) in .venv_aihwkl on CPU
(tests/fixtures/make_pcm_aihwkit_fixture.py).  Pinned, float32, CPU,
bit-identical with the same seed for every fixture case (non-default
parameters included); global drift compensation alpha equals aihwkit's.  As
upstream, t = 0 still adds the 1/f term and apply_noise(t=0) raises; an
all-zero tile has max|W| clipped at 1e-7.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.noise.pcm_drift_aihwkit import (PCMLikeNoise,                # noqa: E402
                                         TABLE17_T_INFERENCE,
                                         global_drift_alpha)

FIX = os.path.abspath(os.path.join(HERE, "..", "fixtures", "pcm_aihwkit_ref.pt"))


@pytest.fixture(scope="module")
def ref():
    if not os.path.exists(FIX):
        pytest.skip("fixture missing: run tests/fixtures/make_pcm_aihwkit_fixture.py")
    return torch.load(FIX, weights_only=False)


def _eq(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a, b), f"max |diff| {float((a - b).abs().max()):.3e}"


CASES = ["default", "custom", "coeff"]


@pytest.mark.parametrize("name", CASES)
def test_programming_bit_identical(ref, name):
    c = ref["cases"][name]
    m = PCMLikeNoise(**c["kwargs"])
    torch.manual_seed(c["prog_seed"])
    Wp, nus = m.program(ref["W"].clone())
    _eq(Wp, c["W_prog"])
    assert len(nus) == 2
    for a, b in zip(nus, c["nu"]):
        _eq(a, b)


@pytest.mark.parametrize("name", CASES)
def test_drift_bit_identical_at_every_age(ref, name):
    c = ref["cases"][name]
    m = PCMLikeNoise(**c["kwargs"])
    assert sorted(c["drift"]) == sorted(ref["meta"]["t_list"])
    for t, (seed, Wd_ref) in c["drift"].items():
        torch.manual_seed(seed)
        Wd = m.drift(c["W_prog"].clone(), [n.clone() for n in c["nu"]], t)
        _eq(Wd, Wd_ref)
        a = global_drift_alpha(c["W_prog"], Wd)
        assert float(a) == pytest.approx(float(c["alpha"][t]), rel=1e-6)


@pytest.mark.parametrize("name", CASES)
def test_apply_noise_one_shot(ref, name):
    c = ref["cases"][name]
    m = PCMLikeNoise(**c["kwargs"])
    seed, Wn_ref = c["apply_noise_3600"]
    torch.manual_seed(seed)
    _eq(m.apply_noise(ref["W"].clone(), 3600.0), Wn_ref)
    assert c["apply_noise_t0_raises"] is True
    with pytest.raises(ValueError):
        m.apply_noise(ref["W"].clone(), 0.0)


def test_all_zero_tile(ref):
    z = ref["zeros"]
    m = PCMLikeNoise()
    torch.manual_seed(55)
    Zp, nu = m.program(z["W"].clone())
    _eq(Zp, z["W_prog"])
    for a, b in zip(nu, z["nu"]):
        _eq(a, b)
    torch.manual_seed(56)
    _eq(m.drift(Zp, nu, 3600.0), z["W_drift"])


def test_explicit_generator_matches_global_rng(ref):
    c = ref["cases"]["default"]
    m = PCMLikeNoise()
    g = torch.Generator().manual_seed(c["prog_seed"])
    Wp, nus = m.program(ref["W"].clone(), gen=g)
    _eq(Wp, c["W_prog"])
    seed, Wd_ref = c["drift"][3600.0]
    g = torch.Generator().manual_seed(seed)
    _eq(m.drift(c["W_prog"].clone(), c["nu"], 3600.0, gen=g), Wd_ref)


def test_explicit_g_ref_is_stored():
    """Upstream never assigns prog_coeff_g_max_reference when it is given
    explicitly (AttributeError at programming); the port stores it."""
    m = PCMLikeNoise(prog_coeff=[0.2, 0.0, 0.0], g_max=50.0,
                     prog_coeff_g_max_reference=25.0)
    g = torch.full((1000,), 10.0)
    torch.manual_seed(0)
    gp = m.programming_noise_g(g)
    # sigma = 0.2 * 50/25 = 0.4 uS, additive
    assert float((gp - g).std()) == pytest.approx(0.4, rel=0.1)


def test_drift_physics_sanity(ref):
    c = ref["cases"]["default"]
    m = PCMLikeNoise()
    ages = sorted(TABLE17_T_INFERENCE.values())
    mean_abs, alphas = [], []
    for k, t in enumerate(ages):
        torch.manual_seed(k)
        Wd = m.drift(c["W_prog"], c["nu"], t)
        mean_abs.append(float(Wd.abs().mean()))
        alphas.append(float(global_drift_alpha(c["W_prog"], Wd)))
    assert all(a > b for a, b in zip(mean_abs, mean_abs[1:]))
    assert all(1.0 < a < b for a, b in zip(alphas, alphas[1:]))
    # nu is inside the fitted band [0, ~0.1 + 3 * 0.045]
    for n in c["nu"]:
        assert float(n.min()) >= 0.0 and float(n.max()) < 0.3
