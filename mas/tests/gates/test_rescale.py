"""
Gate G17 -- NORA rescaling (Hou et al., DATE 2025).

NORA folds SmoothQuant's migration into the array: per input channel
s_k = max|x_k|^lam / max|w_k|^(1-lam), calibrated offline; W diag(s) is
programmed and x / s is applied digitally before the DAC.  It must do what
NORA claims: with an outlier channel and a coarse DAC it reduces the error,
and with no outliers it costs little.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.harness.runner import variant_tag                     # noqa: E402
from mas.noise.noisy_linear import NoisyLinear                 # noqa: E402
from mas.noise.primitives import Preset, rho_W                 # noqa: E402
from mas.noise.wrapper import AnalogModel                      # noqa: E402


def _preset(**over):
    p = Preset(preset_id="t", sigma_prog=0.0, sigma_read=0.0,
               b_cell=16, slices=1, b_dac=16, b_adc=16,
               kappa=0.0, rho_stuck=0.0)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def _layer(in_f=256, out_f=64, seed=0, dtype=torch.float64, **kw):
    torch.manual_seed(seed)
    return NoisyLinear(nn.Linear(in_f, out_f, bias=False).to(dtype), **kw)


def _calibrate(nl, xs, lam):
    nl.begin_rescale_observation()
    with torch.no_grad():
        for x in xs:
            nl(x)
    nl.finish_rescale(lam)


def _outlier_inputs(n=64, k=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, k, generator=g, dtype=torch.float64)
    x[:, 7] *= 60.0                       # one outlier channel, as in LLMs
    return x


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.8, 1.0])
def test_scale_follows_the_nora_formula(lam):
    nl = _layer()
    x = _outlier_inputs()
    _calibrate(nl, [x[:32], x[32:]], lam)
    xmax = x.abs().amax(0).clamp(min=1e-5)
    wmax = nl.weight_ideal.abs().amax(0).clamp(min=1e-5)
    expect = (xmax.pow(lam) / wmax.pow(1 - lam)).clamp(min=1e-5)
    assert torch.allclose(nl._s.double(), expect, rtol=1e-6)


def test_rescaling_is_exact_without_converters_or_noise():
    ref, res = _layer(), _layer()
    x = _outlier_inputs()
    _calibrate(res, [x], 0.5)
    for nl in (ref, res):
        nl.program(seed=0, preset=_preset())
    with torch.no_grad():
        a, b = ref(x), res(x)
    assert (a - b).abs().max() < 1e-3 * a.abs().max()


def test_rescaling_cuts_dac_error_on_outlier_inputs():
    """NORA's mechanism: the outlier channel no longer sets every row's DAC
    range, so the other channels keep their resolution."""
    ref, res = _layer(), _layer()
    x = _outlier_inputs()
    _calibrate(res, [x], 0.5)
    exact = x @ ref.weight_ideal.T
    errs = []
    for nl in (ref, res):
        nl.program(seed=0, preset=_preset(b_dac=4))
        with torch.no_grad():
            errs.append(((nl(x) - exact).norm() / exact.norm()).item())
    assert errs[1] < 0.6 * errs[0], errs


def test_rho_w_is_measured_in_the_programmed_basis():
    nl = _layer()
    _calibrate(nl, [_outlier_inputs()], 0.5)
    nl.program(seed=0, preset=_preset(sigma_prog=0.05, b_cell=8))
    W_prog = nl._ideal_programmed()
    assert torch.allclose(W_prog, nl.weight_ideal * nl._s.double())
    assert nl.rho_W == pytest.approx(rho_W(W_prog, nl._effective_weight()),
                                     rel=1e-12)


def test_off_by_default_and_run_id_unchanged():
    nl = _layer()
    assert nl._s is None and not nl._observing
    assert variant_tag() == "" and variant_tag(rescale="none") == ""
    assert variant_tag(rescale="smooth0.5") not in ("", variant_tag(rescale="smooth0.8"))


def test_wrapper_validates_and_calibrates_every_layer():
    with pytest.raises(ValueError):
        AnalogModel(nn.Sequential(nn.Linear(8, 8)), rescale="smooth2")
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8))
    x = torch.randn(10, 32)
    with AnalogModel(model, rescale="smooth0.5") as am:
        n = am.calibrate_rescale(lambda: model(x))
        assert n == len(am.layers) == 2
