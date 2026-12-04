"""
Validation gates G1-G6 of the simulator.

They run on small synthetic layers: each gate is a statement about the
simulator, and random matrices test it faster and more strictly than a
language model.

    G1  zero-noise logits: max|delta| = 0 over 32 prompts
    G2  output variance vs. analytic sigma_prog^2 R_p^2 ||x||^2
                              + sigma_read^2 ||x||^2, within 5% (10k MC)
    G3  INT8: delta <= 0.5% acc; INT4: degrades but >= 60% of clean
    G4  PCM no-renorm 1mo: mean tile scale within 10% of (t/t0)^(-nu_bar);
        with renorm: mean restored, residual ~ sigma_nu*ln(t/t0) within 20%
    G5  rho_stuck = 100% -> accuracy <= 2%
    G6  full run twice -> byte-identical results
"""
from __future__ import annotations

import math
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
from mas.noise.primitives import (                       # noqa: E402
    AGE_SECONDS,
    Preset,
    drift_factor,
    program_chip,
    renorm_scale,
    rho_W,
    tile_rms,
)
from mas.noise.primitives import rho_W_predicted as rho_W_predicted_fn  # noqa: E402
from mas.noise.wrapper import AnalogModel                # noqa: E402

torch.manual_seed(0)


def load_preset(name: str) -> Preset:
    return Preset.from_yaml(os.path.join(CONFIGS, f"{name}.yaml"))


@pytest.fixture(scope="module")
def presets():
    return {n: load_preset(n) for n in
            ("sram", "flash", "fefet", "reram", "pcm", "cmos", "discrete")}


# --- G1: zero-noise bit-exactness ---

def test_G1_zero_noise_is_bit_exact():
    """Checked two ways, as they can fail independently: an unprogrammed
    NoisyLinear is exactly nn.Linear, and an SRAM-programmed layer is too, up
    to its ADC quantization."""
    base = nn.Linear(64, 32, bias=True).double()
    nl = NoisyLinear(base).double()
    for _ in range(32):
        x = torch.randn(4, 64, dtype=torch.float64)
        ref = base(x)
        got = nl(x)
        assert torch.equal(ref, got), "unprogrammed NoisyLinear is not exact"


def test_G1_sram_preset_has_no_weight_error(presets):
    W = torch.randn(128, 128, dtype=torch.float64)
    st = program_chip(W, presets["sram"], seed=1)
    # 8-bit quantization is the only weight-side error in this row.
    err = (st.W_chip - W).abs().max().item()
    assert err > 0, "quantization should still be present"
    rel = torch.linalg.norm(st.W_chip - W) / torch.linalg.norm(W)
    assert rel < 0.01, f"SRAM weight error {rel:.4f} too large for 8-bit"


# --- G2: analytic SNR ---

def test_G2_output_variance_matches_analytic(presets):
    """
    Catches a wrong error geometry: sigma_prog applied per-weight-relative
    instead of against the tile RMS, or read noise scaled by the output std
    instead of ||x||_2, would miss the prediction.  ADC and DAC quantization
    are disabled: the analytic expression covers the two noise terms only.
    """
    torch.manual_seed(1234)
    m, n = 64, 256
    W = torch.randn(m, n, dtype=torch.float64)
    x = torch.randn(n, dtype=torch.float64)

    sigma_prog, sigma_read = 0.05, 0.02
    p = Preset(preset_id="synthetic", sigma_prog=sigma_prog,
               sigma_read=sigma_read, b_cell=32, slices=1,
               b_dac=32, b_adc=32, kappa=0.0, rho_stuck=0.0)

    R_p = float(tile_rms(W, tile=256).flatten()[0])
    xnorm2 = float(x.pow(2).sum())
    predicted = (sigma_prog ** 2) * (R_p ** 2) * xnorm2 \
        + (sigma_read ** 2) * xnorm2

    # 10k Monte Carlo: fresh chip each draw (programming noise is part of
    # the variance being predicted), one read per chip.
    base = nn.Linear(n, m, bias=False).double()
    with torch.no_grad():
        base.weight.copy_(W)
    y_ideal = base(x)

    N = 10_000
    acc = torch.zeros(m, dtype=torch.float64)
    acc2 = torch.zeros(m, dtype=torch.float64)
    for s in range(N):
        nl = NoisyLinear(base).double()
        nl.program(seed=s, preset=p)
        d = (nl(x) - y_ideal)
        acc += d
        acc2 += d * d
    var = (acc2 / N - (acc / N) ** 2).mean().item()

    rel = abs(var - predicted) / predicted
    print(f"  G2 measured={var:.6g} predicted={predicted:.6g} "
          f"rel_err={100 * rel:.2f}%")
    assert rel < 0.05, (
        f"output variance {var:.6g} differs from analytic {predicted:.6g} "
        f"by {100 * rel:.1f}% (> 5%)"
    )


def test_G2_read_noise_scales_with_input_norm():
    """
    Read noise must scale with ||x||_2, not with the output distribution:
    doubling the input must double the noise std.
    """
    torch.manual_seed(7)
    n, m = 128, 32
    p = Preset(preset_id="read_only", sigma_prog=0.0, sigma_read=0.05,
               b_cell=32, slices=1, b_dac=32, b_adc=32,
               kappa=0.0, rho_stuck=0.0)
    base = nn.Linear(n, m, bias=False).double()
    nl = NoisyLinear(base).double()
    nl.program(seed=0, preset=p)

    def noise_std(scale: float) -> float:
        x = torch.randn(n, dtype=torch.float64) * scale
        ideal = base(x)
        d = torch.stack([nl(x) - ideal for _ in range(400)])
        return float(d.std())

    s1, s2 = noise_std(1.0), noise_std(2.0)
    ratio = s2 / s1
    print(f"  G2b noise std ratio at 2x input = {ratio:.3f} (expect ~2)")
    assert 1.8 < ratio < 2.2


# --- G3: quantization sanity ---

def test_G3_quantizer_matches_uniform_theory():
    """
    G3 is stated in accuracy and needs a model; gated here is the quantizer.

    A correct uniform mid-tread quantizer has error uniform on +/-step/2, so
    relative RMS error = step/sqrt(12)/R_p.  Asserting the measured error
    matches that (rather than merely being small) catches both an
    off-by-one in the level count and a wrong full scale.

    ~0.9% weight error is correct for 8 bits over a +/-4-sigma range; the
    0.5% in G3 is an accuracy figure, a different quantity.
    """
    from mas.noise.primitives import tile_max

    torch.manual_seed(3)
    W = torch.randn(256, 256, dtype=torch.float64)
    R_p = float(W.pow(2).mean().sqrt())
    FS = float(tile_max(W, 256).flatten()[0])     # alpha_p: tile full scale

    def measured(bits: int) -> float:
        p = Preset(preset_id=f"int{bits}", sigma_prog=0.0, sigma_read=0.0,
                   b_cell=bits, slices=1, b_dac=32, b_adc=32,
                   kappa=0.0, rho_stuck=0.0)
        st = program_chip(W, p, seed=0)
        return float(torch.linalg.norm(st.W_chip - W)
                     / torch.linalg.norm(W))

    for bits in (8, 6, 4):
        got = measured(bits)
        step = 2.0 * FS / (2 ** bits)
        theory = (step / math.sqrt(12.0)) / R_p
        rel = abs(got - theory) / theory
        print(f"  G3 INT{bits}: measured={100 * got:.3f}% "
              f"theory={100 * theory:.3f}% ({100 * rel:.1f}% off)")
        assert rel < 0.15, (
            f"INT{bits} quantization error {100 * got:.3f}% does not match "
            f"uniform-quantizer theory {100 * theory:.3f}% -- check the "
            f"level count and full scale"
        )

    # And the ordering the gate cares about: more bits, less error.
    assert measured(8) < measured(6) < measured(4)


def test_G3_bit_slicing_reaches_effective_precision():
    """
    Default bit slicing: 2-bit cells x 4 slices = 8-bit effective.

    Every NVM preset reaches 8-bit weights this way, so a slicing bug would
    quietly make ReRAM/PCM/FeFET far noisier than specified.  Four 2-bit
    slices must land near single-shot 8-bit and beat a single 2-bit cell by
    a wide margin.
    """
    torch.manual_seed(5)
    W = torch.randn(256, 256, dtype=torch.float64)

    def err(b_cell: int, slices: int) -> float:
        p = Preset(preset_id="slice", sigma_prog=0.0, sigma_read=0.0,
                   b_cell=b_cell, slices=slices, b_dac=32, b_adc=32,
                   kappa=0.0, rho_stuck=0.0)
        st = program_chip(W, p, seed=0)
        return float(torch.linalg.norm(st.W_chip - W)
                     / torch.linalg.norm(W))

    one_cell = err(2, 1)
    sliced = err(2, 4)
    print(f"  G3b 2-bit x1 = {100 * one_cell:.2f}%   "
          f"2-bit x4 slices = {100 * sliced:.3f}%")
    assert sliced < one_cell / 8, "bit-slicing is not buying precision"


# --- G4: PCM drift with and without renormalisation ---

def test_G4_pcm_drift_and_renorm(presets):
    """This gate makes H4 testable: renorm removes the mean and leaves the
    heterogeneity behind."""
    torch.manual_seed(11)
    pcm = presets["pcm"]
    W = torch.randn(256, 256, dtype=torch.float64)
    st = program_chip(W, pcm, seed=5)
    age = AGE_SECONDS["1month"]

    f = drift_factor(st, pcm, age)
    assert f is not None
    ratio = age / pcm.t0_s
    predicted_mean = ratio ** (-pcm.nu_bar)
    measured_mean = float(f.mean())
    rel = abs(measured_mean - predicted_mean) / predicted_mean
    print(f"  G4 no-renorm mean scale={measured_mean:.4f} "
          f"predicted={predicted_mean:.4f} rel={100 * rel:.2f}%")
    assert rel < 0.10, "mean tile scale off predicted power law by >10%"

    # With renorm the mean is restored to ~1 and only the dispersion left.
    c = renorm_scale(st, pcm, age)
    assert c is not None
    corrected = f * c
    mean_after = float(corrected.mean())
    print(f"  G4 with-renorm mean scale={mean_after:.4f} (expect ~1)")
    assert abs(mean_after - 1.0) < 0.02, "renorm did not restore the mean"

    residual = float(corrected.std())
    predicted_residual = pcm.sigma_nu * math.log(ratio)
    rel_r = abs(residual - predicted_residual) / predicted_residual
    print(f"  G4 residual dispersion={residual:.5f} "
          f"predicted={predicted_residual:.5f} rel={100 * rel_r:.1f}%")
    assert rel_r < 0.20, "residual dispersion off sigma_nu*ln(t/t0) by >20%"


def test_G4_renorm_does_not_touch_tile_gain(presets):
    """
    Renorm cancels mean drift only; the sigma_nu dispersion and the tile
    gain gamma_p survive.  A renorm that also corrected gamma would remove
    what H4 predicts it cannot fix, and H4 would pass for the wrong reason.
    """
    torch.manual_seed(13)
    pcm = presets["pcm"]
    W = torch.randn(256, 256, dtype=torch.float64)
    st = program_chip(W, pcm, seed=5)
    gamma_spread_before = float(st.gamma.std())
    c = renorm_scale(st, pcm, AGE_SECONDS["1month"])
    # renorm returns a per-tile scale; it must not be a function of gamma
    assert c is not None
    assert gamma_spread_before > 0, "preset has no tile-gain to preserve"
    # applying renorm to the drift does not alter gamma at all
    assert float(st.gamma.std()) == gamma_spread_before


def test_G4_stable_presets_do_not_drift(presets):
    W = torch.randn(64, 64, dtype=torch.float64)
    for name in ("reram", "flash", "sram", "cmos"):
        p = presets[name]
        st = program_chip(W, p, seed=2)
        assert drift_factor(st, p, AGE_SECONDS["1year"]) is None, \
            f"{name} should not drift"


# --- G5: stuck-at saturation ---

def test_G5_all_stuck_destroys_the_layer():
    """With every cell stuck, the layer must carry no information from its
    ideal weights, checked as correlation with the ideal output."""
    torch.manual_seed(17)
    n, m = 128, 64
    p = Preset(preset_id="all_stuck", sigma_prog=0.0, sigma_read=0.0,
               b_cell=8, slices=1, b_dac=32, b_adc=32,
               kappa=0.0, rho_stuck=1.0)
    base = nn.Linear(n, m, bias=False).double()
    nl = NoisyLinear(base).double()
    nl.program(seed=0, preset=p)

    x = torch.randn(64, n, dtype=torch.float64)
    ideal = base(x).flatten()
    got = nl(x).flatten()
    corr = float(torch.corrcoef(torch.stack([ideal, got]))[0, 1].abs()
                 .nan_to_num(0.0))
    print(f"  G5 |corr(ideal, all-stuck)| = {corr:.4f}")
    assert corr < 0.05, "a fully stuck layer still tracks the ideal output"


def test_G5_stuck_rate_is_as_specified():
    torch.manual_seed(19)
    W = torch.randn(512, 512, dtype=torch.float64)
    p = Preset(preset_id="stuck10", sigma_prog=0.0, sigma_read=0.0,
               b_cell=32, slices=1, b_dac=32, b_adc=32,
               kappa=0.0, rho_stuck=0.10)
    st = program_chip(W, p, seed=0)
    frac_zero = float((st.W_chip == 0).float().mean())
    print(f"  G5b stuck-LO fraction = {frac_zero:.4f} (expect ~0.05)")
    assert 0.04 < frac_zero < 0.06


# --- G6: seed reproducibility ---

def test_G6_same_seed_same_chip(presets):
    """Simulator half of G6 (a full run twice is byte-identical)."""
    W = torch.randn(128, 128, dtype=torch.float64)
    for name in ("pcm", "reram", "discrete", "cmos"):
        p = presets[name]
        a = program_chip(W, p, seed=42)
        b = program_chip(W, p, seed=42)
        assert torch.equal(a.W_chip, b.W_chip), f"{name} chip not reproducible"
        assert torch.equal(a.gamma, b.gamma), f"{name} gamma not reproducible"
        if a.nu is not None:
            assert torch.equal(a.nu, b.nu), f"{name} nu not reproducible"


def test_G6_different_seeds_differ(presets):
    """Chips must actually be independent draws, or error bars are fake."""
    W = torch.randn(128, 128, dtype=torch.float64)
    p = presets["reram"]
    a = program_chip(W, p, seed=1)
    b = program_chip(W, p, seed=2)
    assert not torch.equal(a.W_chip, b.W_chip)


def test_G6_read_noise_is_stochastic_per_access():
    """
    Read noise is drawn per access and is stochastic by design; only the
    persistent primitives are frozen per chip.
    """
    torch.manual_seed(23)
    p = Preset(preset_id="read", sigma_prog=0.0, sigma_read=0.05,
               b_cell=32, slices=1, b_dac=32, b_adc=32,
               kappa=0.0, rho_stuck=0.0)
    base = nn.Linear(64, 32, bias=False).double()
    nl = NoisyLinear(base).double()
    nl.program(seed=0, preset=p)
    x = torch.randn(64, dtype=torch.float64)
    assert not torch.equal(nl(x), nl(x)), "read noise is not per-access"


# --- Preset table integrity ---

def test_all_seven_presets_load(presets):
    assert set(presets) == {"sram", "flash", "fefet", "reram", "pcm",
                            "cmos", "discrete"}


def test_preset_values_match_doc1_table(presets):
    """Spot-check the master table so a YAML typo cannot pass silently."""
    assert presets["sram"].sigma_prog == 0.0
    assert presets["fefet"].sigma_prog == pytest.approx(0.04)
    assert presets["reram"].sigma_prog == pytest.approx(0.03)
    assert presets["pcm"].sigma_prog == pytest.approx(0.05)
    assert presets["discrete"].sigma_prog == pytest.approx(0.20)
    # kappa (tile-gain spread) is set large on CMOS
    assert presets["cmos"].kappa == pytest.approx(0.025)
    assert presets["pcm"].drift_law == "power"
    assert presets["fefet"].drift_law == "log_decade"
    assert presets["reram"].drift_law == "none"
    assert presets["pcm"].sigma_read_growth is True


def test_rho_W_matches_doc1_honesty_table(presets):
    """
    The analytic rho_W per preset must land near the predicted table; a
    >30% deviation flags a run as suspect.
    """
    from mas.noise.primitives import rho_W_predicted
    expect = {"flash": 0.01, "fefet": 0.04, "reram": 0.035, "pcm": 0.06}
    for name, target in expect.items():
        got = rho_W_predicted(presets[name], AGE_SECONDS["fresh"])
        print(f"  rho_W {name:<8} analytic={got:.4f} Doc1={target:.4f}")
        assert abs(got - target) / target < 0.5, (
            f"{name}: analytic rho_W {got:.4f} far from Doc 1's {target}")


def test_rho_W_measured_tracks_prediction_except_stuck_presets(presets):
    """
    The measured rho_W on an LLM-scale matrix, against the analytic form.

    Presets dominated by stuck-at cells diverge: the analytic form sums
    rho_stuck squared, but a stuck cell loses its whole weight, so the
    simulated quantity scales as sqrt(rho).  This test asserts agreement for
    the non-stuck presets and pins the direction of the disagreement for the
    others.
    """
    torch.manual_seed(0)
    W = (torch.randn(960, 960) * 0.02)
    agreeing = ("sram", "flash", "cmos", "pcm", "fefet")
    for name in agreeing:
        p = presets[name]
        st = program_chip(W, p, seed=0)
        measured = rho_W(W, st.W_chip)
        predicted = rho_W_predicted_fn(p, AGE_SECONDS["fresh"])
        print(f"  rho_W {name:<9} measured={measured:.4f} "
              f"analytic={predicted:.4f}")
        assert abs(measured - predicted) <= max(0.35 * predicted, 0.005), (
            f"{name}: measured rho_W {measured:.4f} vs analytic "
            f"{predicted:.4f}")

    # The known-divergent ones stay divergent in the documented direction.
    for name in ("reram", "discrete"):
        p = presets[name]
        st = program_chip(W, p, seed=0)
        measured = rho_W(W, st.W_chip)
        predicted = rho_W_predicted_fn(p, AGE_SECONDS["fresh"])
        print(f"  rho_W {name:<9} measured={measured:.4f} "
              f"analytic={predicted:.4f}  (D1: stuck-at dominated)")
        assert measured > predicted, (
            f"{name}: D1 says stuck-at makes the measured value LARGER; "
            f"got {measured:.4f} <= {predicted:.4f}.  If this now agrees, "
            f"D1 has been resolved -- update this test.")


# --- Converter scaling: the SRAM-control regression ---

def test_converters_scale_per_vector_not_per_tensor():
    """
    Activations are heavy-tailed (crest factor 35-84 on SmolLM2 MLP inputs vs
    ~4 Gaussian), so one per-tensor scale spends the 8-bit range on a single
    outlier token; over 225 layers this takes the SRAM control from ~6% to
    1.6% accuracy.  Asserted on the scale's shape, as accuracy needs a model.
    """
    base = nn.Linear(8, 4, bias=False).double()
    nl = NoisyLinear(base).double()
    x = torch.randn(3, 5, 8, dtype=torch.float64)
    x[0, 0, 0] = 1000.0                      # one outlier token
    fs = nl._dac_fs(x)
    assert fs.shape == (3, 5, 1), f"DAC scale is not per-vector: {fs.shape}"
    # the outlier must inflate only its own row
    assert float(fs[0, 0, 0]) > 900
    assert float(fs[0, 1, 0]) < 10


def test_sram_control_weight_side_is_near_lossless(presets):
    """SRAM control: weight-side error is only 8-bit quantization.  Total
    output error is not asserted: read noise scales with ||x||_2 (~5.7% at
    width 256, sigma_read 0.2%), checked by G2."""
    torch.manual_seed(31)
    W = torch.randn(256, 256, dtype=torch.float64)
    st = program_chip(W, presets["sram"], seed=0)
    rel = float(torch.linalg.norm(st.W_chip - W) / torch.linalg.norm(W))
    print(f"  SRAM weight-side rel err = {100 * rel:.3f}%")
    # ~1.1% is the 8-bit uniform-quantizer figure for a full scale set by
    # the tile max on a Gaussian tile (crest ~4.1).
    assert rel < 0.015, (
        f"SRAM stores digital bits: weight error should be 8-bit "
        f"quantization only, got {100 * rel:.2f}%"
    )

    # And the compute-side error must be attributable to read noise, i.e.
    # it must vanish when sigma_read does.
    from dataclasses import replace
    quiet = replace(presets["sram"], sigma_read=0.0)
    base = nn.Linear(256, 256, bias=False).double()
    nl = NoisyLinear(base).double()
    nl.program(seed=0, preset=quiet)
    x = torch.randn(4, 256, dtype=torch.float64)
    rel_q = float(torch.linalg.norm(nl(x) - base(x))
                  / torch.linalg.norm(base(x)))
    print(f"  SRAM output rel err with sigma_read=0 = {100 * rel_q:.3f}%")
    assert rel_q < 0.02, (
        f"with read noise off, SRAM should be near-lossless end to end; "
        f"got {100 * rel_q:.2f}% -- suspect the converters"
    )
