"""
Gate G34 -- decode-step CUDA graphs are bit-identical to eager execution.

NoisyLinear replays a captured CUDA graph for decode-shaped inputs (at most
_GRAPH_MAX_ROWS rows).  The graph holds the same kernels eager execution
launches, including the read-noise draws from the layer's own generator.

G34a  every analog preset, dtype, periphery and ADC regime, over one call
      sequence (prefill, decode steps, re-prefill, new batch size): outputs and
      generator state bit-identical to MAS_DECODE_GRAPHS=0.
G34b  graphs are used, prefill is not graphed, a new weight or chip re-captures.
G34c  misaligned inputs fall back to eager.
G34d  negative control: a graph that skips one read-noise draw is caught.
G34e  a capture that runs out of memory is discarded, retried once, then run
      eagerly.
"""
from __future__ import annotations

import glob
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.noise import fused                                      # noqa: E402
from mas.noise import noisy_linear as nlmod                      # noqa: E402
from mas.noise.noisy_linear import NoisyLinear                   # noqa: E402
from mas.noise.primitives import AGE_SECONDS, Preset             # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and fused.available()),
    reason="needs CUDA and the fused kernel")
DEV = "cuda"
PRESETS = os.path.join(HERE, "..", "..", "configs", "presets")


def bits(t):
    t = torch.where(torch.isnan(t), torch.full_like(t, float("nan")), t)
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, what
    d = bits(a) != bits(b)
    assert not d.any(), f"{what}: {int(d.sum())} of {d.numel()} differ"


def presets():
    return [p for p in (Preset.from_yaml(f) for f in
                        sorted(glob.glob(os.path.join(PRESETS, "*.yaml"))))
            if p.preset_id != "digital"]


def layer(K, N, bias, dt, periphery, seed):
    torch.manual_seed(seed)
    base = torch.nn.Linear(K, N, bias=bias).to(DEV).to(dt)
    with torch.no_grad():
        base.weight.mul_(3.0)
    return NoisyLinear(base, name="t", periphery=periphery).to(DEV)


def setup(nl, p, adc, cal_x):
    nl.read_seed = 1
    nl.program(9, p)
    a = p.default_age
    nl.set_age(AGE_SECONDS.get(a, a) if isinstance(a, str) else a)
    nl.set_cadence(p.default_cadence)
    if adc == "frozen":
        nl.begin_fs_calibration(pct=None)
        with torch.no_grad():
            nl(cal_x)
        nl.freeze_adc_fs()


def run_seq(nl, xs, graphs: bool):
    old = os.environ.get("MAS_DECODE_GRAPHS")
    os.environ["MAS_DECODE_GRAPHS"] = "1" if graphs else "0"
    out = []
    try:
        with torch.no_grad():
            for x in xs:
                y = nl(x)
                st = (nl._read_gen.get_state() if nl._read_gen is not None
                      else None)
                out.append((y, st))
    finally:
        if old is None:
            os.environ.pop("MAS_DECODE_GRAPHS", None)
        else:
            os.environ["MAS_DECODE_GRAPHS"] = old
    return out


def seq_inputs(K, dt, B, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g) * torch.exp(
        torch.empty(*s[:-1], 1).uniform_(-2, 2, generator=g))).to(dt).to(DEV)
    return ([r(B, 7, K)] + [r(B, 1, K) for _ in range(4)]       # prefill, decode
            + [r(B, 5, K)] + [r(B, 1, K) for _ in range(3)]     # prefill, decode
            + [r(B + 1, 1, K) for _ in range(2)] + [r(3, K)])   # new batch, 2-D


def compare(p, K, N, bias, dt, periphery, adc, B=4):
    xs = seq_inputs(K, dt, B, K * 3 + N)
    cal = seq_inputs(K, dt, 2, 7)[0]
    res = {}
    for graphs in (False, True):
        nl = layer(K, N, bias, dt, periphery, K + N)
        setup(nl, p, adc, cal)
        res[graphs] = (run_seq(nl, xs, graphs), nl.n_graph_captures)
    what = f"{p.preset_id} {dt} {periphery} {adc} bias={bias} K={K} N={N}"
    for i, ((ye, se), (yg, sg)) in enumerate(zip(res[False][0], res[True][0])):
        same(ye, yg, f"call {i}: {what}")
        assert (se is None) == (sg is None) and (se is None or
                                                 torch.equal(se, sg)), \
            f"read-noise stream diverged at call {i}: {what}"
    assert res[False][1] == 0
    return res[True][1]


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("periphery", ["ideal", "realistic"])
@pytest.mark.parametrize("adc", ["dynamic", "frozen"])
def test_g34a_every_preset(dt, periphery, adc):
    shapes = [(1024, 512), (600, 300), (3584, 1024)]
    for p in presets():
        for bias in (False, True):
            for K, N in shapes:
                n_cap = compare(p, K, N, bias, dt, periphery, adc)
                assert n_cap >= 3, (p.preset_id, n_cap)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
def test_g34a_lm_head_and_batch32(dt):
    p = Preset.from_yaml(os.path.join(PRESETS, "fefet_v2.yaml"))
    compare(p, 1024, 50000, False, dt, "realistic", "frozen", B=32)


def test_g34b_recapture_on_new_weight_and_chip():
    p = Preset.from_yaml(os.path.join(PRESETS, "pcm_v2.yaml"))
    K, N, dt = 1024, 768, torch.bfloat16
    xs = [x for x in seq_inputs(K, dt, 4, 5) if x.dim() == 3 and x.shape[1] == 1]
    cal = seq_inputs(K, dt, 2, 7)[0]
    outs = {}
    for graphs in (False, True):
        nl = layer(K, N, False, dt, "realistic", 3)
        setup(nl, p, "frozen", cal)
        nl.set_cadence(2)                 # a renorm event every 2 accesses
        seq = run_seq(nl, xs * 3, graphs)
        n1 = nl.n_graph_captures
        setup(nl, p, "frozen", cal)       # new programming: graphs dropped
        nl.set_cadence(2)
        seq += run_seq(nl, xs, graphs)
        outs[graphs] = (seq, n1, nl.n_graph_captures)
    for i, ((ye, se), (yg, sg)) in enumerate(zip(outs[False][0], outs[True][0])):
        same(ye, yg, f"call {i}")
        assert torch.equal(se, sg), f"stream diverged at call {i}"
    # non-collapsed layer: each renorm event replaces W_eff -> re-capture
    assert outs[True][1] >= len(xs) * 3 // 2 - 1, outs[True][1]
    assert outs[True][2] > outs[True][1]


def test_g34b_prefill_not_graphed():
    p = Preset.from_yaml(os.path.join(PRESETS, "sram.yaml"))
    nl = layer(512, 256, False, torch.bfloat16, "realistic", 1)
    setup(nl, p, "frozen", seq_inputs(512, torch.bfloat16, 2, 1)[0])
    x = torch.randn(4, 17, 512, device=DEV, dtype=torch.bfloat16)  # 68 rows
    with torch.no_grad():
        nl(x); nl(x[:, :1].contiguous()); nl(x[:, :1].contiguous())
    assert nl.n_graph_captures == 1


def test_g34c_misaligned_input_is_eager():
    p = Preset.from_yaml(os.path.join(PRESETS, "sram.yaml"))
    nl = layer(512, 256, False, torch.bfloat16, "realistic", 1)
    setup(nl, p, "frozen", seq_inputs(512, torch.bfloat16, 2, 1)[0])
    buf = torch.randn(4 * 512 + 1, device=DEV, dtype=torch.bfloat16)
    x = buf[1:].view(4, 1, 512)
    assert x.is_contiguous() and x.data_ptr() % 512
    with torch.no_grad():
        nl(torch.randn(4, 1, 512, device=DEV, dtype=torch.bfloat16))
        nl(x)
    assert nl.n_graph_captures == 1      # only the aligned call was graphed


def test_g34d_negative_control(monkeypatch):
    """A graph whose captured forward skips the last tile's noise draw must
    be detected: outputs and the generator state differ."""
    p = Preset.from_yaml(os.path.join(PRESETS, "fefet_v2.yaml"))
    K, N, dt = 1024, 512, torch.bfloat16
    xs = [x for x in seq_inputs(K, dt, 4, 9) if x.dim() == 3 and x.shape[1] == 1]
    cal = seq_inputs(K, dt, 2, 7)[0]
    nl_e = layer(K, N, False, dt, "realistic", 2)
    setup(nl_e, p, "frozen", cal)
    eager = run_seq(nl_e, xs, False)

    nl_g = layer(K, N, False, dt, "realistic", 2)
    setup(nl_g, p, "frozen", cal)
    orig = nl_g._forward_realistic_fused

    def broken(x, W, pp):
        sr = nlmod.read_sigma(pp, nl_g.age_s)
        y = None
        n_t = (x.shape[-1] + nl_g.k_tile - 1) // nl_g.k_tile
        for t in range(n_t):
            k0, k1 = t * nl_g.k_tile, (t + 1) * nl_g.k_tile
            xt = x[..., k0:k1]
            yt = torch.nn.functional.linear(xt, W[:, k0:k1], None)
            noise = nl_g._read_noise(yt) if t < n_t - 1 else torch.zeros_like(yt)
            y = fused.row_stage(yt, noise, xt.norm(dim=-1, keepdim=True), sr,
                                pp.b_adc, nl_g._fs_adc_tiles[t], y, None)
        return y

    real = NoisyLinear._forward_graphed

    def patched(self, x, W, pp, fn):
        return real(self, x, W, pp, broken)

    monkeypatch.setattr(NoisyLinear, "_forward_graphed", patched)
    graphed = run_seq(nl_g, xs, True)
    differ = [not torch.equal(bits(a[0]), bits(b[0])) or
              not torch.equal(a[1], b[1]) for a, b in zip(eager, graphed)]
    assert all(differ), differ
    assert orig is not None


@pytest.mark.parametrize("n_fail", [1, 2])
def test_g34e_capture_oom_retry_and_fallback(monkeypatch, n_fail):
    """A forced OOM mid-capture (after some noise draws) leaves outputs and
    the generator stream identical to eager: it executed nothing."""
    p = Preset.from_yaml(os.path.join(PRESETS, "fefet_v2.yaml"))
    K, N, dt = 1024, 512, torch.bfloat16
    xs = [x for x in seq_inputs(K, dt, 4, 11) if x.dim() == 3 and x.shape[1] == 1]
    cal = seq_inputs(K, dt, 2, 7)[0]
    nl_e = layer(K, N, False, dt, "realistic", 2)
    setup(nl_e, p, "frozen", cal)
    eager = run_seq(nl_e, xs, False)

    nl_g = layer(K, N, False, dt, "realistic", 2)
    setup(nl_g, p, "frozen", cal)
    real = NoisyLinear._forward_graphed
    state = {"left": n_fail}

    def flaky(self, x, W, pp, fn):
        def fn2(xx, WW, ppp):
            if torch.cuda.is_current_stream_capturing() and state["left"] > 0:
                self._read_noise(xx[..., :8])       # a recorded draw first
                state["left"] -= 1
                raise torch.OutOfMemoryError("forced during capture")
            return fn(xx, WW, ppp)
        return real(self, x, W, pp, fn2)

    monkeypatch.setattr(NoisyLinear, "_forward_graphed", flaky)
    graphed = run_seq(nl_g, xs, True)
    for i, ((ye, se), (yg, sg)) in enumerate(zip(eager, graphed)):
        same(ye, yg, f"call {i} (n_fail={n_fail})")
        assert torch.equal(se, sg), f"stream diverged at call {i}"
    assert nl_g.n_graph_fallbacks == (1 if n_fail == 2 else 0)
    assert nl_g.n_graph_captures >= 1
