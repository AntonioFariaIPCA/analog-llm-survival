"""
Gate G9 -- the ADC full-scale regime.

The default (dynamic) ADC reference is `y.abs().amax(dim=-1)`, the maximum of
the analog output before digitisation.  That is an oracle, more forgiving
than any buildable converter (whose reference is fixed in advance), so
resolution thresholds measured under it are lower bounds.  `freeze_adc_fs`
implements the buildable version: a per-tile full scale calibrated once from
a fixed 32-probe set, with over-range outputs clipping.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src"))
CONFIGS = os.path.abspath(os.path.join(HERE, "..", "..", "configs", "presets"))
sys.path.insert(0, SRC)

from mas.noise.noisy_linear import NoisyLinear          # noqa: E402
from mas.noise.primitives import Preset                 # noqa: E402


def _preset(**over):
    """A quiet preset: only the converters are active unless asked."""
    p = Preset(preset_id="t", sigma_prog=0.0, sigma_read=0.0,
               b_cell=8, slices=1, b_dac=16, b_adc=6,
               kappa=0.0, rho_stuck=0.0)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def _layer(in_f=64, out_f=32, seed=0):
    torch.manual_seed(seed)
    base = nn.Linear(in_f, out_f, bias=False)
    nl = NoisyLinear(base)
    nl.program(seed=seed, preset=_preset())
    return nl


# --- G9a: the dynamic path is the default ---------------------------

def test_dynamic_is_the_default_and_unchanged():
    nl = _layer()
    x = torch.randn(4, 64)

    assert nl._fs_adc is None, "a fresh layer must not be calibrated"

    y_ref = nn.functional.linear(x, nl._effective_weight(), None)
    expected = y_ref.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    assert torch.equal(nl._adc_fs(y_ref), expected)


def test_dynamic_path_is_deterministic_across_calls():
    """Greedy decoding assumes this; G6 depends on it."""
    nl = _layer()
    x = torch.randn(4, 64)
    a, b = nl(x), nl(x)
    assert torch.equal(a, b)


# --- G9b: freezing binds ---------------------------------------------

def test_frozen_reference_is_constant_across_inputs():
    nl = _layer()
    small, large = torch.randn(4, 64) * 0.1, torch.randn(4, 64) * 10.0

    nl.begin_fs_calibration()
    nl(small)
    nl.freeze_adc_fs()

    assert nl._fs_adc is not None
    fs_small = nl._adc_fs(nl(small))
    fs_large = nl._adc_fs(nl(large))
    assert torch.equal(fs_small, fs_large), \
        "a frozen reference must not depend on the tensor being converted"


def test_calibration_passes_output_through_undigitised():
    """Unquantised, or the reference would be measured through its own
    converter."""
    nl = _layer()
    x = torch.randn(4, 64)
    ideal = nn.functional.linear(x, nl._effective_weight(), None)

    nl.begin_fs_calibration()
    during = nl(x)
    nl.freeze_adc_fs()

    assert torch.allclose(during, ideal, atol=1e-6)


def test_frozen_reference_is_per_tile_not_per_column():
    """The full scale is per tile: one ADC serves its columns."""
    nl = _layer(in_f=64, out_f=600)          # 600 cols -> tiles of 256
    nl.begin_fs_calibration()
    nl(torch.randn(8, 64))
    nl.freeze_adc_fs(tile=256)

    fs = nl._fs_adc
    assert fs.shape == (600,)
    # Constant within each tile, and the tiles are not all equal (which
    # would mean the per-tile collapse had degenerated to a scalar).
    for j0 in range(0, 600, 256):
        blk = fs[j0:min(j0 + 256, 600)]
        assert torch.allclose(blk, blk[0].expand_as(blk))
    assert len({float(fs[0]), float(fs[256]), float(fs[512])}) > 1


# --- G9c: over-range clips -------------------------------------------

def test_over_range_output_clips_under_a_frozen_reference():
    """Calibrate on small inputs, then drive the layer hard: like a real
    converter, the output must saturate, not rescale."""
    nl = _layer()
    nl.begin_fs_calibration()
    nl(torch.randn(4, 64) * 0.1)
    nl.freeze_adc_fs()

    fs = nl._fs_adc.clone()
    y = nl(torch.randn(4, 64) * 50.0)
    # quantize_uniform clamps to [-levels, levels-1]*step, i.e. within
    # one step of +/- fs.  Nothing may exceed the reference band.
    assert (y.abs() <= fs.max() * 1.001).all(), \
        "output exceeded the frozen ADC reference; it is not clipping"


# --- G9d: a reference belongs to its chip ----------------------------

def test_reprogramming_drops_a_stale_reference():
    nl = _layer()
    nl.begin_fs_calibration()
    nl(torch.randn(4, 64))
    nl.freeze_adc_fs()
    assert nl._fs_adc is not None

    nl.program(seed=1, preset=_preset())
    assert nl._fs_adc is None, \
        "a reference measured on one chip must not be reused on another"


def test_failed_probe_pass_does_not_leave_the_adc_disabled():
    """Observe-mode left on would silently disable ADC quantisation for the
    whole run."""
    nl = _layer()
    nl.begin_fs_calibration()
    try:
        raise RuntimeError("probe pass blew up")
    except RuntimeError:
        nl.freeze_adc_fs()
    assert nl._fs_calibrating is False
