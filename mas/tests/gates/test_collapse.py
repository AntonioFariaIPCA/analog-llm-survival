"""
Gate G18 -- a collapsed layer is not re-drifted by renorm events.

After finalize()/free_transient(), state.W_chip holds the effective weight.
Re-applying drift and renorm to it at each renorm event would be x*f*(1/f)
for the scalar log-decade law: a no-op in exact arithmetic but a bf16
rounding random walk (0.17 % after ~1000 events).  Pinned: after any number
of events the weight is bit-identical to the first effective weight, and
equal to the non-streaming path's.
"""
from __future__ import annotations

import glob
import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.noise.noisy_linear import NoisyLinear                   # noqa: E402
from mas.noise.primitives import AGE_SECONDS, Preset             # noqa: E402

PRESETS = os.environ.get("MAS_PRESET_DIR", os.path.join(
    HERE, "..", "..", "configs", "presets"))
DRIFTING = [p for p in (Preset.from_yaml(f) for f in
                        sorted(glob.glob(os.path.join(PRESETS, "*.yaml"))))
            if p.drift_law != "none"]


def _layer(dt):
    torch.manual_seed(0)
    return NoisyLinear(nn.Linear(512, 256, bias=False).to(dt))


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("p", DRIFTING, ids=lambda p: p.preset_id)
def test_renorm_events_do_not_move_a_collapsed_weight(p, dt):
    streamed, plain = _layer(dt), _layer(dt)
    for nl in (streamed, plain):
        nl.program(7, p)
        nl.set_age(AGE_SECONDS["1month"])
        nl.set_cadence(p.default_cadence or 64)
    streamed.finalize(drop_ideal=True)
    first = streamed._effective_weight().clone()
    ref = plain._effective_weight().clone()
    for _ in range(1000):
        streamed._W_eff = None
        plain._W_eff = None
    assert torch.equal(streamed._effective_weight(), first)
    assert torch.equal(plain._effective_weight(), ref)
    assert torch.equal(first, ref)


def test_age_cannot_change_after_collapse():
    p = DRIFTING[0]
    nl = _layer(torch.float32)
    nl.program(1, p)
    nl.set_age(AGE_SECONDS["1month"])
    nl.finalize(drop_ideal=False)                # keep the ideal: re-program below
    nl.set_age(AGE_SECONDS["1month"])            # same age: fine
    with pytest.raises(RuntimeError):
        nl.set_age(AGE_SECONDS["1year"])
    nl.program(2, p)                             # a new chip resets it
    nl.set_age(AGE_SECONDS["1year"])
