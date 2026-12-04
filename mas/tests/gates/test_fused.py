"""
Gate G15 -- the fused converter kernel is bit-identical to the reference.

A faster simulator is only admissible if a cell run on it cannot be told
apart from the same cell run on the reference code, so every comparison here
is on raw bit patterns (NaN payloads canonicalised, signed zeros kept).

  G15a  every bf16 value x full scale x resolution (frozen references);
  G15b  per-vector (dynamic) full scales, bf16 and fp32;
  G15c  read-noise / accumulation / bias stage, incl. subnormals, inf, NaN;
  G15d  whole layers, every preset x dtype x periphery x ADC regime x shape,
        incl. the random-stream position afterwards;
  G15e  the (row, column-chunk) layouts against one-block-per-row.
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
from mas.noise.primitives import (AGE_SECONDS, Preset,           # noqa: E402
                                 quantize_uniform)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and fused.available()),
    reason="needs CUDA and the fused kernel")

DEV = "cuda"
PRESETS = os.path.join(os.path.dirname(__file__), "..", "..", "configs",
                       "presets")
PRESETS = os.environ.get("MAS_PRESET_DIR", PRESETS)


def bits_of(t: torch.Tensor) -> torch.Tensor:
    """Raw bit pattern, NaN payloads canonicalised."""
    t = torch.where(torch.isnan(t), torch.full_like(t, float("nan")), t)
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def assert_same(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, what
    d = bits_of(a) != bits_of(b)
    if d.any():
        i = d.nonzero()[0].tolist()
        raise AssertionError(f"{what}: {int(d.sum())} of {d.numel()} differ, "
                             f"first at {i}: fused {a[tuple(i)].item()!r} "
                             f"vs reference {b[tuple(i)].item()!r}")


def all_bf16() -> torch.Tensor:
    """Every one of the 65536 bf16 bit patterns, as a [256, 256] tensor."""
    return (torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
            .view(torch.bfloat16).reshape(256, 256).to(DEV))


def fs_values(dt) -> torch.Tensor:
    v = torch.cat([torch.logspace(-14, 6, 240, dtype=torch.float64),
                   torch.tensor([0.0, 1e-12, 9.99e-13, 1.0000001e-12, 1e-30,
                                 0.5, 1.0, 3.0, 7.0, 127.0, 255.0, 1e30,
                                 float("inf"), float("nan"), 2.0 ** -126,
                                 2.0 ** -133], dtype=torch.float64)])
    return v.to(dt).to(DEV)


# --- G15a ------------------------------------------------------------------

@pytest.mark.parametrize("bits", range(2, 16))
def test_g15a_bf16_exhaustive_frozen(bits):
    y = all_bf16()
    fs = fs_values(torch.bfloat16)
    for r in range(fs.numel()):                    # every x meets every fs
        f = torch.roll(fs, r)
        ref = quantize_uniform(y, bits, full_scale=f)
        out = fused.row_stage(y.contiguous(), bits=bits, fs_col=f.contiguous())
        assert_same(out, ref, f"bf16 bits={bits} roll={r}")


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8, 10, 12, 15])
def test_g15a_fp32_frozen(bits):
    g = torch.Generator().manual_seed(bits)
    raw = torch.randint(-2 ** 31, 2 ** 31, (4096, 256), generator=g,
                        dtype=torch.int64).to(torch.int32).view(torch.float32)
    mag = torch.exp(torch.empty(4096, 256).uniform_(-60, 60, generator=g))
    y = torch.cat([raw, mag * torch.sign(torch.randn(4096, 256,
                                                     generator=g))]).to(DEV)
    fs = fs_values(torch.float32)
    for r in range(0, fs.numel(), 7):
        f = torch.roll(fs, r)
        ref = quantize_uniform(y, bits, full_scale=f)
        out = fused.row_stage(y, bits=bits, fs_col=f.contiguous())
        assert_same(out, ref, f"fp32 bits={bits} roll={r}")


# --- G15b ------------------------------------------------------------------

def _ref_dynamic(y, bits):
    fs = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return quantize_uniform(y, bits, full_scale=fs)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8, 10, 13, 15])
def test_g15b_dynamic(dt, bits):
    g = torch.Generator().manual_seed(100 + bits)
    for N in (1, 7, 256, 1000, 50257):
        R = max(1, 200_000 // N)
        y = (torch.randn(R, N, generator=g)
             * torch.exp(torch.empty(R, 1).uniform_(-30, 30, generator=g)))
        y[0] = 0.0                                  # all-zero row
        if R > 2:
            y[1, 0] = float("inf")
            y[2, -1] = float("nan")
        y = y.to(dt).to(DEV)
        assert_same(fused.row_stage(y, bits=bits), _ref_dynamic(y, bits),
                    f"{dt} bits={bits} N={N}")
    if dt == torch.bfloat16:                        # every bf16 value
        y = all_bf16()
        for _ in range(20):
            y = y.flatten()[torch.randperm(65536, generator=g).to(DEV)]
            y = y.reshape(256, 256).contiguous()
            assert_same(fused.row_stage(y, bits=bits), _ref_dynamic(y, bits),
                        f"bf16 exhaustive-permuted bits={bits}")


# --- G15c ------------------------------------------------------------------

@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sr", [0.0, 1e-3, 0.02, 0.05, 1.0 / 3.0, 7.5])
@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("frozen", [False, True])
def test_g15c_noise_acc_bias(dt, sr, bits, frozen):
    g = torch.Generator().manual_seed(7)
    R, N = 333, 777
    y = (torch.randn(R, N, generator=g) * 3).to(dt).to(DEV)
    y[0, :5] = torch.tensor([0.0, -0.0, float("inf"), 1e-40, -1e-39])
    n = torch.randn(R, N, generator=g).to(dt).to(DEV)
    xn = torch.exp(torch.empty(R, 1).uniform_(-10, 10, generator=g)
                   ).to(dt).to(DEV)
    acc = (torch.randn(R, N, generator=g) * 5).to(dt).to(DEV)
    b = torch.randn(N, generator=g).to(dt).to(DEV)
    fs = (torch.rand(N, generator=g) * 10).to(dt).to(DEV) if frozen else None
    if bits == 0 and frozen:
        pytest.skip("no ADC")
    for use_noise in (False, True):
        for use_acc in (False, True):
            for use_b in (False, True):
                ref = y + n * (sr * xn) if use_noise else y
                if bits:
                    f = fs if frozen else ref.abs().amax(
                        dim=-1, keepdim=True).clamp(min=1e-12)
                    ref = quantize_uniform(ref, bits, full_scale=f)
                if use_acc:
                    ref = acc + ref
                if use_b:
                    ref = ref + b
                out = fused.row_stage(
                    y, n if use_noise else None, xn if use_noise else None,
                    sr, bits, fs, acc if use_acc else None,
                    b if use_b else None)
                assert_same(out, ref, f"{dt} sr={sr} bits={bits} frozen="
                            f"{frozen} noise={use_noise} acc={use_acc} "
                            f"bias={use_b}")


# --- G15d ------------------------------------------------------------------

def _presets():
    out = []
    for f in sorted(glob.glob(os.path.join(PRESETS, "*.yaml"))):
        p = Preset.from_yaml(f)
        if p.preset_id != "digital":
            out.append(p)
    return out


def _layer(K, N, bias, dt, periphery, rotate, seed):
    torch.manual_seed(seed)
    base = torch.nn.Linear(K, N, bias=bias).to(DEV).to(dt)
    with torch.no_grad():
        base.weight.mul_(3.0)
    nl = NoisyLinear(base, name="t", periphery=periphery,
                     rotate=rotate).to(DEV)
    return nl


def _run(nl, x, impl):
    NoisyLinear.impl = impl
    try:
        with torch.no_grad():
            y = nl(x)
        st = nl._read_gen.get_state() if nl._read_gen is not None else None
        return y, st
    finally:
        NoisyLinear.impl = "fused"


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("periphery", ["ideal", "realistic"])
@pytest.mark.parametrize("rotate", ["none", "hadamard"])
@pytest.mark.parametrize("adc", ["dynamic", "frozen"])
def test_g15d_layers_every_preset(dt, periphery, rotate, adc):
    shapes = [(960, 2560, (4, 1)), (600, 300, (2, 37)), (2048, 64, (3, 5))]
    for p in _presets():
        for bias in (False, True):
            for K, N, lead in shapes:
                g = torch.Generator().manual_seed(K + N)
                xs = [(torch.randn(*lead, K, generator=g)
                       * torch.exp(torch.empty(*lead, 1).uniform_(
                           -3, 3, generator=g))).to(dt).to(DEV)
                      for _ in range(3)]
                outs = {}
                for impl in ("reference", "fused"):
                    nl = _layer(K, N, bias, dt, periphery, rotate, K * 7 + N)
                    nl.read_seed = 3
                    nl.program(11, p)
                    a = p.default_age
                    nl.set_age(AGE_SECONDS.get(a, a) if isinstance(a, str)
                               else a)
                    nl.set_cadence(p.default_cadence)
                    if adc == "frozen":
                        nl.begin_fs_calibration(pct=None if K != 600 else 99.0)
                        with torch.no_grad():
                            nl(xs[0])
                        nl.freeze_adc_fs()
                    seq = [_run(nl, x, impl) for x in xs]
                    outs[impl] = seq
                for i, ((yf, sf), (yr, sr_)) in enumerate(
                        zip(outs["fused"], outs["reference"])):
                    what = (f"{p.preset_id} {dt} {periphery} {rotate} {adc} "
                            f"bias={bias} K={K} N={N} call={i}")
                    assert_same(yf, yr, what)
                    assert (sf is None) == (sr_ is None) and (
                        sf is None or torch.equal(sf, sr_)), \
                        f"random stream diverged: {what}"


def test_g15d_fused_path_is_actually_taken():
    """Guard against a test that passes because both sides ran the
    reference: the fused path must be the one exercised, with the class
    left exactly as imported (the other tests set NoisyLinear.impl
    themselves)."""
    import importlib
    import mas.noise.noisy_linear as nlmod
    assert "impl" in vars(nlmod.NoisyLinear), "no class-level default impl"
    assert nlmod.NoisyLinear.impl == ("reference" if os.environ.get(
        "MAS_SIM_IMPL", "").lower() == "reference" else "fused")
    p = _presets()[0]
    nl = _layer(512, 256, True, torch.bfloat16, "ideal", "none", 0)
    nl.program(1, p)
    x = torch.randn(2, 3, 512, device=DEV, dtype=torch.bfloat16)
    assert nl._fused_applies(x, nl._effective_weight())
    NoisyLinear.impl = "reference"
    try:
        assert not nl._fused_applies(x, nl._effective_weight())
    finally:
        NoisyLinear.impl = "fused"


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("R,N", [(1, 7), (8, 4096), (8, 12288), (37, 1000),
                                 (1880, 4096), (1880, 12289), (9600, 2048)])
@pytest.mark.parametrize("stage", ["adc_frozen", "noise_adc_acc_bias",
                                   "noise_acc", "acc_bias"])
def test_g15e_layouts_bit_identical(dt, R, N, stage):
    g = torch.Generator(device=DEV).manual_seed(R * 131 + N)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=dt) * 3
    y = r(R, N)
    y.view(-1)[:: max(1, y.numel() // 97)] = float("nan") if R > 1 else 0.0
    kw = {}
    if "noise" in stage:
        kw.update(noise=r(R, N), xnorm=r(R).abs(), sr=0.0073)
    if "adc" in stage:
        # a row of a per-tile table, as _forward_realistic_fused passes it
        kw.update(bits=6, fs_col=(r(3, N).abs() + 0.01)[1])
    if "acc" in stage:
        kw["acc"] = r(R, N)
    if "bias" in stage:
        kw["bias"] = r(N)
    new = fused.row_stage(y, force_row=False, **kw)
    old = fused.row_stage(y, force_row=True, **kw)
    sca = fused.row_stage(y, force_row=False, force_scalar=True, **kw)
    assert_same(new, old, f"layout vec/elem vs row {stage} {dt} {R}x{N}")
    assert_same(sca, old, f"layout scalar elem vs row {stage} {dt} {R}x{N}")
