"""
Gate G29 -- the static ADC reference of AIHWKit-Lightning (torch_linear.py
v1.0.1): bound = input_range * out_bound * max|W| (out_bound = 1 is our
choice).  `--adc_fs static` takes max|W| per output column (their per-channel
clipping), `--adc_fs static_tensor` per tensor (their default clip.type NONE;
Qwen2.5-7B: 39.1 % of outputs clipped per column, 0.33 % per tensor).

  * the bound is the formula, from the programmed weights and pre-DAC input;
  * it is never taken from the output being digitised (unlike dynamic);
  * off: bit-identical, and the fused kernel still runs;
  * on: the fused path is refused (per-row reference vs per-column bound).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.noise.noisy_linear import NoisyLinear                  # noqa: E402
from mas.noise.primitives import Preset                         # noqa: E402


def _preset(**over):
    p = Preset(preset_id="t", sigma_prog=0.0, sigma_read=0.0, b_cell=16,
               slices=1, b_dac=8, b_adc=8, kappa=0.0, rho_stuck=0.0)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def _layer(seed=0, in_f=64, out_f=32, dtype=torch.float64):
    torch.manual_seed(seed)
    return NoisyLinear(nn.Linear(in_f, out_f, bias=False).to(dtype))


def test_bound_is_aihwkit_formula():
    """Per output column: their rule only under per-channel clipping."""
    nl = _layer()
    nl.program(seed=0, preset=_preset(sigma_prog=0.03))
    x = torch.randn(5, 64, dtype=torch.float64)
    got = nl.static_adc_fs(x)
    # their rule, written out: per-vector input range x per-column max|W|
    inp_range = x.abs().amax(dim=-1, keepdim=True)
    wmax = nl.state.W_chip.abs().amax(dim=1)
    assert torch.allclose(got, inp_range * wmax)
    # programmed weights, not ideal ones: with programming noise they differ
    assert not torch.allclose(got, inp_range * nl.weight_ideal.abs().amax(1))


def test_static_does_not_look_at_the_output():
    nl = _layer()
    nl.program(seed=0, preset=_preset())
    x = torch.randn(4, 64, dtype=torch.float64)
    nl.adc_fs_static = True
    nl(x)                                   # sets the per-forward bound
    bound = nl._fs_static.clone()
    with torch.no_grad():                   # make the output ten times larger
        nl.state.W_chip *= 10
    nl(x)
    assert not torch.allclose(bound, nl._fs_static)   # W changed => bound moves
    scaled = nl._fs_static / 10
    assert torch.allclose(bound, scaled)              # ...exactly in proportion


def test_off_by_default_and_bit_identical():
    a, b = _layer(), _layer()
    for nl in (a, b):
        nl.program(seed=0, preset=_preset(sigma_prog=0.02, sigma_read=0.01))
    assert a.adc_fs_static is False
    x = torch.randn(6, 64, dtype=torch.float64)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.equal(ya, yb)
    assert a._fs_static is None


def test_static_changes_the_result_and_refuses_the_fused_path():
    ref, sta = _layer(), _layer()
    for nl in (ref, sta):
        nl.program(seed=0, preset=_preset(b_adc=4))
    sta.adc_fs_static = True
    x = torch.randn(6, 64, dtype=torch.float64)
    with torch.no_grad():
        assert not torch.equal(ref(x), sta(x))
    assert sta._fused_applies(x, sta._effective_weight()) is False


def test_tensor_mode_is_their_default_clip():
    nl = _layer()
    nl.program(seed=0, preset=_preset(sigma_prog=0.03))
    x = torch.randn(5, 64, dtype=torch.float64)
    col = nl.static_adc_fs(x).clone()
    nl.adc_fs_static = "tensor"
    got = nl.static_adc_fs(x)
    inp_range = x.abs().amax(dim=-1, keepdim=True)
    assert torch.equal(got, inp_range * nl.state.W_chip.abs().amax())
    assert (got >= col).all() and not torch.equal(got.expand_as(col), col)


def test_column_mode_unchanged_by_the_tensor_option():
    """True and "column" give the per-column result bit for bit;
    "tensor" differs and also stays off the fused path."""
    outs = {}
    x = torch.randn(6, 64, dtype=torch.float64)
    for mode in (True, "column", "tensor"):
        nl = _layer()
        nl.program(seed=0, preset=_preset(b_adc=4))
        nl.adc_fs_static = mode
        with torch.no_grad():
            outs[mode] = nl(x)
        assert nl._fused_applies(x, nl._effective_weight()) is False
    assert torch.equal(outs[True], outs["column"])
    assert not torch.equal(outs[True], outs["tensor"])


def test_generate_maps_the_cli_values():
    import inspect
    from mas.harness import generate
    src = inspect.getsource(generate.run_one)
    assert '"static": True' in src and '"static_tensor": "tensor"' in src


# --- static ADC under the realistic periphery is refused ----------------

def _wrap(periphery, adc_fs_static):
    from mas.noise.wrapper import AnalogModel
    m = nn.Sequential(nn.Linear(64, 32))
    return AnalogModel(m, exclude_head=False, periphery=periphery,
                       adc_fs_static=adc_fs_static)


@pytest.mark.parametrize("v", [True, "column", "tensor"])
def test_realistic_periphery_refuses_static(v):
    base = nn.Linear(64, 32, bias=False)
    with pytest.raises(ValueError, match="realistic"):
        l = NoisyLinear(base, periphery="realistic")
        l.adc_fs_static = v
    with pytest.raises(ValueError, match="realistic"):
        _wrap("realistic", v)


def test_every_other_combination_unaffected():
    base = nn.Linear(64, 32, bias=False)
    for per in ("ideal", "realistic"):
        l = NoisyLinear(base, periphery=per)
        assert l.adc_fs_static is False
        l.adc_fs_static = False                       # off is always fine
    for v in (True, "tensor"):
        l = NoisyLinear(base, periphery="ideal")
        l.adc_fs_static = v
        assert l.adc_fs_static == v
    _wrap("realistic", False)
    _wrap("ideal", True)
    _wrap("ideal", "tensor")


def test_runconfig_refuses_static_realistic():
    from mas.harness.runner import RunConfig
    import dataclasses
    names = {f.name for f in dataclasses.fields(RunConfig)}
    assert "adc_fs" in names
    # __post_init__ must reject before anything else is needed
    cfg = RunConfig.__new__(RunConfig)
    for adc in ("static", "static_tensor"):
        cfg.adc_fs, cfg.periphery = adc, "realistic"
        with pytest.raises(ValueError, match="realistic"):
            cfg.__post_init__()
    for adc, per in [("static", "ideal"), ("static_tensor", "ideal"),
                     ("frozen", "realistic"), ("dynamic", "realistic")]:
        cfg.adc_fs, cfg.periphery = adc, per
        cfg.__post_init__()
