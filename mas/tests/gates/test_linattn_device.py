"""
Gate G19 -- the device-fixed "torch" linear-attention reference.

transformers' reference Gated DeltaNet rules build their zero buffers on the
host and copy them to the GPU each call; `linattn.reference_kernels` builds
them on the device instead.  Pinned here:

  * both kernels are bit-identical (torch.equal) to the transformers
    originals, for decode (T=1) and prefill shapes, with and without an
    initial state, with and without the final state -- on CPU and CUDA;
  * a transformers whose source differs from the copied one is refused.
"""
from __future__ import annotations

import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

src = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from mas.harness import linattn                                # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _inputs(T, device, seed, B=3, H=4, Dk=16, Dv=32, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                # noqa: E731
    q, k = r(B, T, H, Dk), r(B, T, H, Dk)
    v = r(B, T, H, Dv)
    gate = -torch.rand(B, T, H, generator=g)                   # log-decay < 0
    beta = torch.rand(B, T, H, generator=g)
    state = r(B, H, Dk, Dv)
    t = lambda x: x.to(device=device, dtype=dtype)             # noqa: E731
    return t(q), t(k), t(v), t(gate), t(beta), state.to(device)


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("T", [1, 7])
@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_recurrent_rule_is_bit_identical(device, T, with_state, final):
    chunk, recur = linattn.reference_kernels(src)
    q, k, v, g, beta, state = _inputs(T, device, seed=T + 10 * with_state)
    kw = dict(g=g, beta=beta, initial_state=state if with_state else None,
              output_final_state=final, use_qk_l2norm_in_kernel=True)
    ref = src.torch_recurrent_gated_delta_rule(q, k, v, **kw)
    new = recur(q, k, v, **kw)
    assert _same(ref[0], new[0]) and _same(ref[1], new[1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("T", [5, 70])                          # 70: padded
@pytest.mark.parametrize("with_state", [False, True])
def test_chunk_rule_is_bit_identical(device, T, with_state):
    chunk, recur = linattn.reference_kernels(src)
    q, k, v, g, beta, state = _inputs(T, device, seed=100 + T)
    kw = dict(g=g, beta=beta, initial_state=state if with_state else None,
              output_final_state=True, use_qk_l2norm_in_kernel=True)
    ref = src.torch_chunk_gated_delta_rule(q, k, v, **kw)
    new = chunk(q, k, v, **kw)
    assert _same(ref[0], new[0]) and _same(ref[1], new[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_decode_step_makes_no_host_to_device_copy():
    chunk, recur = linattn.reference_kernels(src)
    q, k, v, g, beta, state = _inputs(1, "cuda", seed=3)
    kw = dict(g=g, beta=beta, initial_state=state,
              output_final_state=True, use_qk_l2norm_in_kernel=True)
    from torch.profiler import ProfilerActivity, profile

    def h2d(fn):
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as p:
            fn(q, k, v, **kw)
            torch.cuda.synchronize()
        return sum(1 for e in p.events() if "HtoD" in e.name)

    # transformers' original copies to the device; the device-built one does not
    assert h2d(src.torch_recurrent_gated_delta_rule) > 0
    assert h2d(recur) == 0


def test_changed_transformers_source_is_refused():
    fake = types.ModuleType("fake_qwen3_5")
    fake.l2norm = src.l2norm
    fake.torch_chunk_gated_delta_rule = src.torch_chunk_gated_delta_rule

    def torch_recurrent_gated_delta_rule(*a, **k):             # different
        return None
    fake.torch_recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
    with pytest.raises(RuntimeError, match="re-verify gate G19"):
        linattn.reference_kernels(fake)
