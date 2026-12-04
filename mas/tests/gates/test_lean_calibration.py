"""
Gate G33 -- the memory-lean realistic-periphery ADC calibration pass is
bit-identical to the original one (kept verbatim below as PreE22, the code
of the frozen build sim_src 3afeff30).

Only the calibration path changed (`_forward_realistic` while
`_fs_calibrating`, and `_cal_observe`):

  * read noise, its scaling and the K-tile accumulation are done in place
    (same elementwise kernels, no temporaries);
  * the per-(tile, column) top-k is taken in column chunks on the tile's
    own dtype and widened to fp32 afterwards, instead of on an fp32 copy
    of the whole tile output.

G33a  every analog preset x dtype x pct x shape: lean and original
      calibration give bit-identical forwards, top-k buffers, frozen
      references, cal_clamped and noise-stream position.
G33b  the fused path is untouched: after the same calibration the fused and
      reference forwards still agree (guards against a frozen table whose
      dtype or layout changed).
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

from mas.noise import fused                                      # noqa: E402
from mas.noise.noisy_linear import NoisyLinear                   # noqa: E402
from mas.noise.primitives import (AGE_SECONDS, Preset,           # noqa: E402
                                 quantize_uniform, read_sigma)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs CUDA")
DEV = "cuda"
PRESETS = os.path.join(HERE, "..", "..", "configs", "presets")


class PreE22(NoisyLinear):
    """The original calibration code, verbatim (sim_src 3afeff30)."""

    def _forward_realistic(self, x, W, p):
        if p.b_dac and p.b_dac < 16:
            x = quantize_uniform(x, p.b_dac, full_scale=self._dac_fs(x))
        sr = read_sigma(p, self.age_s)
        K = x.shape[-1]
        kt = self.k_tile
        n_t = (K + kt - 1) // kt
        frozen = getattr(self, "_fs_adc_tiles", None)
        y = None
        for t in range(n_t):
            k0, k1 = t * kt, min((t + 1) * kt, K)
            xt = x[..., k0:k1]
            yt = nn.functional.linear(xt, W[:, k0:k1], None)
            if sr > 0:
                yt = yt + self._read_noise(yt) * (
                    sr * xt.detach().norm(dim=-1, keepdim=True))
            if self._fs_calibrating:
                self._cal_observe(t, n_t, yt)
            elif p.b_adc and p.b_adc < 16:
                fs = (frozen[t] if frozen is not None else
                      yt.detach().abs().amax(dim=-1, keepdim=True)
                      .clamp(min=1e-12))
                yt = quantize_uniform(yt, p.b_adc, full_scale=fs)
            y = yt if y is None else y + yt
        if self._calibration is not None:
            y = y * self._calibration
        if self.bias_ideal is not None:
            y = y + self.bias_ideal
        return y

    def _cal_observe(self, t, n_t, yt):
        a = yt.detach().abs().reshape(-1, yt.shape[-1]).float()
        if self._cal_buf is None:
            self._cal_buf = [None] * n_t
        if t == 0:
            self._cal_rows += a.shape[0]
        k = min(self._cal_k, a.shape[0])
        top = a.topk(k, dim=0).values
        buf = self._cal_buf[t]
        if buf is not None:
            top = torch.cat([buf, top], 0)
            top = top.topk(min(self._cal_k, top.shape[0]), dim=0).values
        self._cal_buf[t] = top


def bits(t):
    t = torch.where(torch.isnan(t), torch.full_like(t, float("nan")), t)
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, what
    d = bits(a) != bits(b)
    assert not d.any(), f"{what}: {int(d.sum())} of {d.numel()} differ"


def presets():
    out = []
    for f in sorted(glob.glob(os.path.join(PRESETS, "*.yaml"))):
        p = Preset.from_yaml(f)
        if p.preset_id != "digital":
            out.append(p)
    return out


def make(cls, K, N, bias, dt, seed):
    torch.manual_seed(seed)
    base = torch.nn.Linear(K, N, bias=bias).to(DEV).to(dt)
    with torch.no_grad():
        base.weight.mul_(3.0)
    return cls(base, name="t", periphery="realistic").to(DEV)


def calibrate_and_run(cls, p, K, N, bias, dt, pct, cal_xs, xs, chunk=None):
    nl = make(cls, K, N, bias, dt, K * 7 + N)
    if chunk is not None:
        nl._CAL_CHUNK = chunk
    nl.read_seed = 2
    nl.program(5, p)
    a = p.default_age
    nl.set_age(AGE_SECONDS.get(a, a) if isinstance(a, str) else a)
    nl.set_cadence(p.default_cadence)
    nl.begin_fs_calibration(pct=pct)
    cal_out = []
    with torch.no_grad():
        for x in cal_xs:
            cal_out.append(nl(x).clone())
    bufs = [b.clone() for b in nl._cal_buf]
    rows = nl._cal_rows
    st_cal = nl._read_gen.get_state() if nl._read_gen is not None else None
    nl.freeze_adc_fs()
    NoisyLinear.impl = "reference"
    try:
        with torch.no_grad():
            outs = [nl(x) for x in xs]
    finally:
        NoisyLinear.impl = "fused" if fused.wanted() else "reference"
    st = nl._read_gen.get_state() if nl._read_gen is not None else None
    return dict(cal_out=cal_out, bufs=bufs, rows=rows, st_cal=st_cal,
                tiles=nl._fs_adc_tiles, clamped=nl.cal_clamped, outs=outs,
                st=st, nl=nl)


def inputs(K, leads, dt, seed):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(*ld, K, generator=g)
             * torch.exp(torch.empty(*ld, 1).uniform_(-3, 3, generator=g))
             ).to(dt).to(DEV) for ld in leads]


def compare(p, K, N, bias, dt, pct, cal_leads, leads, chunk=None):
    cal_xs = inputs(K, cal_leads, dt, K + N)
    xs = inputs(K, leads, dt, K + N + 1)
    old = calibrate_and_run(PreE22, p, K, N, bias, dt, pct, cal_xs, xs)
    new = calibrate_and_run(NoisyLinear, p, K, N, bias, dt, pct, cal_xs, xs,
                            chunk=chunk)
    what = f"{p.preset_id} {dt} pct={pct} K={K} N={N} bias={bias} chunk={chunk}"
    for i, (a, b) in enumerate(zip(old["cal_out"], new["cal_out"])):
        same(a, b, f"calibration output {i}: {what}")
    assert old["rows"] == new["rows"], what
    assert len(old["bufs"]) == len(new["bufs"]), what
    for t, (a, b) in enumerate(zip(old["bufs"], new["bufs"])):
        same(a, b, f"top-k buffer tile {t}: {what}")
    same(old["tiles"], new["tiles"], f"frozen references: {what}")
    assert old["clamped"] == new["clamped"], what
    for key in ("st_cal", "st"):
        assert (old[key] is None) == (new[key] is None), what
        assert old[key] is None or torch.equal(old[key], new[key]), \
            f"read-noise stream diverged ({key}): {what}"
    for i, (a, b) in enumerate(zip(old["outs"], new["outs"])):
        same(a, b, f"scored forward {i}: {what}")
    return new


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pct", [None, 99.0])
def test_g33a_every_preset(dt, pct):
    shapes = [(600, 300, False, [(3, 37), (2, 41)], [(2, 1), (5, 3)]),
              (1024, 2560, True, [(96,), (4, 50)], [(8, 1), (3, 7)])]
    for p in presets():
        for K, N, bias, cal_leads, leads in shapes:
            compare(p, K, N, bias, dt, pct, cal_leads, leads)
            # force the chunked top-k (uneven last chunk) on the same layer
            compare(p, K, N, bias, dt, pct, cal_leads, leads, chunk=1000)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_g33a_lm_head_shape_chunked(dt):
    """An LM-head-like layer large enough for the default chunking to split
    the columns (rows x cols > _CAL_CHUNK), with 3-D probe batches."""
    p = Preset.from_yaml(os.path.join(PRESETS, "sram.yaml"))
    rows, N = 2 * 600, 40000
    assert rows * N > NoisyLinear._CAL_CHUNK
    compare(p, 512, N, False, dt, None, [(2, 600), (2, 520)], [(4, 1)])


def test_g33b_fused_after_lean_calibration():
    if not fused.available():
        pytest.skip("needs the fused kernel")
    p = Preset.from_yaml(os.path.join(PRESETS, "fefet_v2.yaml"))
    K, N, dt = 1024, 2048, torch.bfloat16
    cal_xs = inputs(K, [(4, 33)], dt, 1)
    xs = inputs(K, [(8, 1), (2, 9)], dt, 2)
    new = calibrate_and_run(NoisyLinear, p, K, N, True, dt, None, cal_xs, xs)
    nl = new["nl"]
    assert nl._fs_adc_tiles.dtype == dt
    nl.program(5, p)                     # same chip, same stream from the start
    a = p.default_age
    nl.set_age(AGE_SECONDS.get(a, a) if isinstance(a, str) else a)
    nl.set_cadence(p.default_cadence)
    nl.begin_fs_calibration(pct=None)
    with torch.no_grad():
        for x in cal_xs:
            nl(x)
    nl.freeze_adc_fs()
    assert nl._fused_applies(xs[0], nl._effective_weight())
    with torch.no_grad():
        outs = [nl(x) for x in xs]
    for i, (a, b) in enumerate(zip(new["outs"], outs)):
        same(a, b, f"fused vs reference after lean calibration, call {i}")
