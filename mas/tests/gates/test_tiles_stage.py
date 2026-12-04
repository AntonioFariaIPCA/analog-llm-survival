"""
Gate G15f -- the one-launch K-tile converter stage (convert.cu tiles_stage)
is bit-identical to the per-tile chain.

At decode shapes _forward_realistic_fused replaces the per-tile row_stage chain
(one launch per 256-row K-tile, accumulating, bias on the last) with one
tiles_stage launch.  Compared on raw bits (NaN payloads canonicalised):

  G15f-a  tiles_stage vs the row_stage chain over dtypes, noise, ADC bits,
          bias, layouts, 1..80 tiles and shapes, with NaN / inf / subnormal
          / huge values in every operand;
  G15f-b  whole layers: reference, per-tile chain (MAS_TILE_STAGE=0) and
          one-launch stage agree for every preset at decode shapes;
  G15f-c  negative controls: reordered tiles, or one reference perturbed by
          one ulp, differ.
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
from mas.noise.noisy_linear import NoisyLinear                   # noqa: E402
from mas.noise.primitives import AGE_SECONDS, Preset             # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and fused.available()),
    reason="needs CUDA and the fused kernel")
DEV = "cuda"
PRESETS = os.path.join(HERE, "..", "..", "configs", "presets")


def bits_of(t):
    t = torch.where(torch.isnan(t), torch.full_like(t, float("nan")), t)
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, what
    d = bits_of(a) != bits_of(b)
    assert not d.any(), f"{what}: {int(d.sum())} of {d.numel()} differ"


def chain(ys, ns, xn, sr, bits, fs, bias, **kw):
    """The per-tile row_stage chain of _forward_realistic_fused."""
    y = None
    for t in range(len(ys)):
        y = fused.row_stage(ys[t], None if ns is None else ns[t],
                            None if xn is None else xn[t], sr, bits,
                            None if fs is None else fs[t], y,
                            bias if t == len(ys) - 1 else None, **kw)
    return y


def operands(n_t, lead, N, dt, seed, special=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=torch.float32)
    def mk(*s):
        v = r(*s) * torch.exp(r(*s) * 3)
        if special and v.numel() > 40:
            f = v.view(-1)
            f[:: max(1, f.numel() // 13)] = float("nan")
            f[5:: max(1, f.numel() // 11)] = float("inf")
            f[7:: max(1, f.numel() // 7)] = -float("inf")
            f[3:: max(1, f.numel() // 17)] = 1e-40
            f[9:: max(1, f.numel() // 19)] = 3e38
        return v.to(dt)
    ys = [mk(*lead, N) for _ in range(n_t)]
    ns = [mk(*lead, N) for _ in range(n_t)]
    xn = [(r(*lead, 1).abs() * 4).to(dt) for _ in range(n_t)]
    fs = (r(n_t, N).abs() * 3 + 0.01).to(dt)
    if special:
        fs.view(-1)[:: max(1, fs.numel() // 23)] = 0.0
    bias = mk(N)
    return ys, ns, xn, fs, bias


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n_t,lead,N", [(2, (8, 1), 1024), (4, (32, 1), 248),
                                        (14, (16, 1), 1024), (3, (1,), 7),
                                        (36, (8, 1), 2560), (80, (5, 1), 64),
                                        (4, (19, 1), 4096), (6, (64,), 1000)])
def test_g15f_a_operands(dt, n_t, lead, N):
    ys, ns, xn, fs, bias = operands(n_t, lead, N, dt, n_t * 1000 + N)
    for noise in (False, True):
        for bits in (0, 2, 4, 6, 8, 12, 15):
            for b in (None, bias):
                kw = dict(ns=ns if noise else None, xn=xn if noise else None,
                          sr=0.0073 if noise else 0.0, bits=bits,
                          fs=fs if bits else None, bias=b)
                old = chain(ys, kw["ns"], kw["xn"], kw["sr"], bits, kw["fs"], b)
                for sc in (False, True):
                    new = fused.tiles_stage(ys, kw["ns"], kw["xn"], kw["sr"],
                                            bits, kw["fs"], b, force_scalar=sc)
                    same(new, old, f"{dt} n_t={n_t} {lead}x{N} noise={noise} "
                                   f"bits={bits} bias={b is not None} scalar={sc}")


def _presets():
    return [p for p in (Preset.from_yaml(f) for f in
                        sorted(glob.glob(os.path.join(PRESETS, "*.yaml"))))
            if p.preset_id != "digital"]


def _layer(K, N, bias, dt, seed):
    torch.manual_seed(seed)
    base = torch.nn.Linear(K, N, bias=bias).to(DEV).to(dt)
    with torch.no_grad():
        base.weight.mul_(3.0)
    return NoisyLinear(base, name="t", periphery="realistic").to(DEV)


def _run(impl, tiles, p, K, N, bias, dt, xs, cal):
    old = os.environ.get("MAS_TILE_STAGE")
    os.environ["MAS_TILE_STAGE"] = "1" if tiles else "0"
    NoisyLinear.impl = impl
    try:
        nl = _layer(K, N, bias, dt, K + N)
        nl.read_seed = 4
        nl.program(13, p)
        a = p.default_age
        nl.set_age(AGE_SECONDS.get(a, a) if isinstance(a, str) else a)
        nl.set_cadence(p.default_cadence)
        nl.begin_fs_calibration(pct=None)
        with torch.no_grad():
            nl(cal)
        nl.freeze_adc_fs()
        out = []
        with torch.no_grad():
            for x in xs:
                y = nl(x)
                out.append((y, nl._read_gen.get_state()
                            if nl._read_gen is not None else None))
        return out
    finally:
        NoisyLinear.impl = "fused"
        if old is None:
            os.environ.pop("MAS_TILE_STAGE", None)
        else:
            os.environ["MAS_TILE_STAGE"] = old


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
def test_g15f_b_layers_every_preset(dt):
    os.environ["MAS_DECODE_GRAPHS"] = "0"     # eager: this gate is the stage
    try:
        for p in _presets():
            for K, N, bias in [(1024, 512, False), (3584, 1024, True),
                               (600, 300, True)]:
                g = torch.Generator().manual_seed(K)
                xs = [(torch.randn(B, 1, K, generator=g) * 2).to(dt).to(DEV)
                      for B in (4, 4, 32, 1)]
                cal = (torch.randn(3, 40, K, generator=g)).to(dt).to(DEV)
                ref = _run("reference", False, p, K, N, bias, dt, xs, cal)
                chn = _run("fused", False, p, K, N, bias, dt, xs, cal)
                one = _run("fused", True, p, K, N, bias, dt, xs, cal)
                for i in range(len(xs)):
                    what = f"{p.preset_id} {dt} K={K} N={N} bias={bias} call {i}"
                    same(chn[i][0], ref[i][0], "chain vs reference " + what)
                    same(one[i][0], ref[i][0], "tiles vs reference " + what)
                    for o in (chn, one):
                        assert (o[i][1] is None) == (ref[i][1] is None) and (
                            o[i][1] is None or torch.equal(o[i][1], ref[i][1])), what
    finally:
        os.environ.pop("MAS_DECODE_GRAPHS", None)


def test_g15f_c_negative_controls():
    dt = torch.bfloat16
    ys, ns, xn, fs, bias = operands(6, (8, 1), 1024, dt, 3, special=False)
    new = fused.tiles_stage(ys, ns, xn, 0.0073, 6, fs, bias)
    perm = [0, 1, 4, 3, 2, 5]           # (a+b) commutes; reordering later tiles does not
    swapped = chain([ys[i] for i in perm], [ns[i] for i in perm],
                    [xn[i] for i in perm], 0.0073, 6, fs[perm], bias)
    assert (bits_of(new) != bits_of(swapped)).any(), "order of tiles undetected"
    fs2 = fs.clone()
    fs2[2].view(torch.int16).add_(1)                 # one ulp in tile 2
    bumped = chain(ys, ns, xn, 0.0073, 6, fs2, bias)
    assert (bits_of(new) != bits_of(bumped)).any(), "one-ulp reference undetected"
