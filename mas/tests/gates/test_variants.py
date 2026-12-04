"""
Gates G10-G14 -- the variant settings.

    G10  realistic periphery: with every converter at 16 bits and no noise
         it computes the same product as the ideal path; with a real ADC
         it quantises once per K-tile, against a frozen per-(tile, column)
         reference that clips and does not survive re-programming.
    G11  Hadamard rotation: exact with no noise (x Wᵀ is unchanged), rho_W
         is measured in the programmed basis, and a layer whose width has
         no power-of-two factor >= 16 is left unrotated.
    G12  placement policy: the module classifier, including LLaDA's head
         (not named lm_head, so not matched by is_lm_head's suffix test),
         and digital classes really stay digital.
    G13  run_id: every setting at its default reproduces the untagged
         run_id byte for byte; any non-default setting adds a distinct tag.
    G14  read noise is drawn from a seeded per-layer stream:
         the same chip and read_seed reproduce; another read_seed re-reads
         the same chip under fresh noise.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, SRC)

from mas.harness.runner import run_id_for, variant_tag   # noqa: E402
from mas.noise.noisy_linear import NoisyLinear            # noqa: E402
from mas.noise.primitives import Preset                   # noqa: E402
from mas.noise.wrapper import AnalogModel, module_class   # noqa: E402


def _preset(**over):
    p = Preset(preset_id="t", sigma_prog=0.0, sigma_read=0.0,
               b_cell=16, slices=1, b_dac=16, b_adc=16,
               kappa=0.0, rho_stuck=0.0)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def _layer(in_f=512, out_f=48, seed=0, dtype=torch.float64, **kw):
    torch.manual_seed(seed)
    base = nn.Linear(in_f, out_f, bias=False).to(dtype)
    return NoisyLinear(base, **kw)


# --- G10: realistic periphery ----------------------------------------

def test_realistic_equals_ideal_with_no_converters_and_no_noise():
    ideal = _layer(periphery="ideal")
    real = _layer(periphery="realistic")
    for nl in (ideal, real):
        nl.program(seed=0, preset=_preset())
    x = torch.randn(5, 512, dtype=torch.float64)
    assert torch.allclose(ideal(x), real(x), atol=1e-10)


def test_realistic_quantises_each_k_tile_separately():
    """Two K-tiles, 4-bit ADC: the result is the sum of two quantised
    partial sums, not one quantised total."""
    p = _preset(b_adc=4)
    nl = _layer(in_f=512, periphery="realistic")
    nl.program(seed=0, preset=p)
    x = torch.randn(3, 512, dtype=torch.float64)
    W = nl._effective_weight()
    from mas.noise.primitives import quantize_uniform
    parts = []
    for k0 in (0, 256):
        yt = x[:, k0:k0 + 256] @ W[:, k0:k0 + 256].T
        fs = yt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        parts.append(quantize_uniform(yt, 4, full_scale=fs))
    assert torch.allclose(nl(x), parts[0] + parts[1], atol=1e-12)
    whole = x @ W.T
    one_adc = quantize_uniform(
        whole, 4, full_scale=whole.abs().amax(dim=-1, keepdim=True))
    assert not torch.allclose(nl(x), one_adc)


def test_realistic_frozen_reference_is_per_tile_per_column_and_clips():
    p = _preset(b_adc=6)
    nl = _layer(in_f=512, out_f=48, periphery="realistic")
    nl.program(seed=0, preset=p)
    nl.begin_fs_calibration(pct=None)
    calib = torch.randn(200, 512, dtype=torch.float64)
    nl(calib)
    nl.freeze_adc_fs()
    ref = nl._fs_adc_tiles
    assert ref is not None and ref.shape == (2, 48)
    W = nl._effective_weight()
    for t, k0 in enumerate((0, 256)):
        want = (calib[:, k0:k0 + 256] @ W[:, k0:k0 + 256].T).abs().amax(0)
        assert torch.allclose(ref[t], want, atol=1e-12)
    # Over-range input clips against the frozen reference.
    big = 50 * torch.randn(2, 512, dtype=torch.float64)
    y = nl(big)
    assert y.abs().max() <= ref.sum(0).max() * (1 + 1e-9)


def test_realistic_percentile_reads_the_right_rank():
    nl = _layer(in_f=256, out_f=4, periphery="realistic")
    nl.program(seed=0, preset=_preset(b_adc=8))
    nl.begin_fs_calibration(pct=99.0)
    calib = torch.randn(1000, 256, dtype=torch.float64)
    nl(calib)
    nl.freeze_adc_fs()
    a = (calib @ nl._effective_weight().T).abs()
    rank = 10                              # ceil(0.01 * 1000)
    want = a.topk(rank, dim=0).values[-1]
    assert torch.allclose(nl._fs_adc_tiles[0], want, atol=1e-12)
    assert not nl.cal_clamped


def test_realistic_reference_does_not_survive_reprogramming():
    nl = _layer(periphery="realistic")
    nl.program(seed=0, preset=_preset(b_adc=6))
    nl.begin_fs_calibration()
    nl(torch.randn(20, 512, dtype=torch.float64))
    nl.freeze_adc_fs()
    assert nl._fs_adc_tiles is not None
    nl.program(seed=1, preset=_preset(b_adc=6))
    assert nl._fs_adc_tiles is None


# --- G11: Hadamard rotation ------------------------------------------

def test_rotation_algebra_is_exact():
    """(x Hᵀ)(W Hᵀ)ᵀ = x Wᵀ: the rotation itself adds no error at all."""
    rot = _layer(in_f=512, rotate="hadamard")
    assert rot.rot_block == 256
    W = rot.weight_ideal
    x = torch.randn(7, 512, dtype=torch.float64)
    assert torch.allclose(rot._rot(x) @ rot._rot(W).T, x @ W.T, atol=1e-10)


def test_rotated_layer_matches_unrotated_to_quantisation_error():
    """End to end the two differ only by the 16-bit weight quantiser,
    which acts in a different basis in each case -- not by the rotation."""
    ref = _layer(in_f=512)
    rot = _layer(in_f=512, rotate="hadamard")
    for nl in (ref, rot):
        nl.program(seed=0, preset=_preset())
    x = torch.randn(7, 512, dtype=torch.float64)
    scale = ref(x).abs().max()
    assert (ref(x) - rot(x)).abs().max() < 1e-3 * scale


def test_rotation_programs_the_rotated_weight_and_measures_rho_there():
    rot = _layer(in_f=512, rotate="hadamard")
    rot.program(seed=0, preset=_preset(sigma_prog=0.05, b_cell=8))
    W_rot = rot._ideal_programmed()
    assert torch.allclose(W_rot, rot._rot(rot.weight_ideal))
    from mas.noise.primitives import rho_W
    assert rot.rho_W == pytest.approx(
        rho_W(W_rot, rot._effective_weight()), rel=1e-12)


def test_rotation_block_and_disable_rule():
    assert _layer(in_f=960, rotate="hadamard").rot_block == 64   # 960 = 64*15
    assert _layer(in_f=2560, rotate="hadamard").rot_block == 256
    assert _layer(in_f=24, rotate="hadamard").rot_block == 0     # 8 < 16


# --- G12: placement policy -------------------------------------------

@pytest.mark.parametrize("name, cls", [
    ("lm_head", "head"),
    ("model.transformer.ff_out", "head"),                   # LLaDA head
    ("model.transformer.blocks.3.ff_out", "mlp"),           # LLaDA block
    ("model.transformer.blocks.3.attn_out", "attn_full"),
    ("model.transformer.blocks.3.q_proj", "attn_full"),
    ("model.layers.2.self_attn.o_proj", "attn_full"),
    ("model.layers.2.mlp.down_proj", "mlp"),
    ("model.language_model.layers.0.linear_attn.in_proj_qkv", "attn_linear"),
    ("model.language_model.layers.0.linear_attn.out_proj", "attn_linear"),
    ("model.language_model.layers.0.linear_attn.in_proj_a", "linear_gates"),
    ("model.language_model.layers.0.linear_attn.in_proj_b", "linear_gates"),
])
def test_module_class(name, cls):
    assert module_class(name) == cls


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        blk = self.model.layers[0]
        blk.self_attn = nn.Module()
        blk.self_attn.q_proj = nn.Linear(8, 8)
        blk.mlp = nn.Module()
        blk.mlp.up_proj = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 16)


def test_digital_modules_stay_digital():
    m = _Tiny()
    with AnalogModel(m, digital_modules="head,mlp") as am:
        assert set(am.layers) == {"model.layers.0.self_attn.q_proj"}
        assert isinstance(m.lm_head, nn.Linear)
        assert not isinstance(m.lm_head, NoisyLinear)
    assert not any(isinstance(x, NoisyLinear) for x in m.modules())


def test_unknown_module_class_is_refused():
    with pytest.raises(ValueError):
        AnalogModel(_Tiny(), digital_modules="mlp,attention")


# --- G13: run_id -------------------------------------------------------

def test_defaults_reproduce_legacy_run_id():
    legacy = "MAS-A-smollm2_360m-sram-afresh-rnever-s0002"
    assert run_id_for("A", "smollm2_360m", "sram", "fresh", None, 2) == legacy
    assert variant_tag() == ""
    # adc_fs under the ideal periphery stays out of the hash: run_ids unchanged.
    assert variant_tag(adc_fs="frozen", adc_fs_pct=99.9) == ""


def test_variant_tags_are_distinct_and_order_insensitive():
    a = variant_tag(thinking="off")
    b = variant_tag(thinking="on")
    c = variant_tag(digital_modules="mlp,head")
    d = variant_tag(digital_modules="head,mlp")
    e = variant_tag(periphery="realistic", adc_fs="frozen")
    f = variant_tag(periphery="realistic", adc_fs="frozen", adc_fs_pct=99.9)
    assert len({a, b, c, e, f}) == 5 and all(t.startswith("v") for t in
                                             (a, b, c, e, f))
    assert c == d


# --- G14: read noise is seeded -------------------------

def _noisy(read_seed=0, periphery="ideal"):
    nl = _layer(in_f=512, periphery=periphery)
    nl.read_seed = read_seed
    nl.program(seed=7, preset=_preset(sigma_read=0.05, b_cell=8))
    return nl


@pytest.mark.parametrize("periphery", ["ideal", "realistic"])
def test_same_chip_same_read_seed_reproduces(periphery):
    x = torch.randn(4, 512, dtype=torch.float64)
    a, b = _noisy(periphery=periphery), _noisy(periphery=periphery)
    # Two accesses in a row differ (noise is per access) ...
    ya1, ya2 = a(x), a(x)
    assert not torch.equal(ya1, ya2)
    # ... but the whole sequence of accesses reproduces on a fresh layer.
    assert torch.equal(ya1, b(x)) and torch.equal(ya2, b(x))


def test_read_seed_rereads_the_same_chip_under_fresh_noise():
    x = torch.randn(4, 512, dtype=torch.float64)
    a, b = _noisy(read_seed=0), _noisy(read_seed=1)
    assert torch.equal(a._effective_weight(), b._effective_weight())
    assert not torch.equal(a(x), b(x))


def test_reprogramming_restarts_the_read_stream():
    x = torch.randn(4, 512, dtype=torch.float64)
    a = _noisy()
    first = a(x)
    a(x)
    a.program(seed=7, preset=_preset(sigma_read=0.05, b_cell=8))
    assert torch.equal(a(x), first)


def test_read_seed_enters_the_run_id_only_when_nonzero():
    assert variant_tag(read_seed=0) == ""
    assert variant_tag(read_seed=1).startswith("v")
    assert variant_tag(read_seed=1) != variant_tag(read_seed=2)
