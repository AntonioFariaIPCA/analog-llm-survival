"""
Gate G20 -- the Buechel et al. 2025 HERMES PCM noise law (external anchor).

`hermes_pcm_noise` must be the reference implementation, not a paraphrase
of it.  The reference below is add_PCM_noise from IBM/analog-foundation-
models apply_noise_model.py @4f4c505b9d9a, copied verbatim (untiled path;
the tiled branch is kept so the copy stays a copy).  Comparisons use the
same two standard-normal draws in the same order.
"""
from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass
from typing import List, Literal

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.noise import primitives as P                           # noqa: E402

PRESETS = os.path.abspath(os.path.join(HERE, "..", "..", "configs", "presets"))


# ---- reference, verbatim (IBM/analog-foundation-models @4f4c505) ----------
@dataclass
class NoiseConfig:
    noise_type: Literal["pcm", "additive"]
    additive_std_multiplier: float = 0.05
    max_inp_size: int = -1


def polyval(p, x):
    p = torch.as_tensor(p)
    if isinstance(x, torch.Tensor):
        y = torch.zeros_like(x)
    else:
        x = torch.as_tensor(x)
        y = torch.zeros_like(x)
    for pv in p:
        y = y * x + pv
    y = y.to(torch.float16)
    if torch.any(torch.isinf(y)) or torch.any(torch.isnan(y)):
        raise RuntimeError(f"Overflow/NaN detected after FP16 conversion: {y}")
    return y


def get_split_sizes(size: int, split_max_size: int) -> List[int]:
    if split_max_size <= 0:
        return [size]
    n_splits = (size + split_max_size - 1) // split_max_size
    base, extra = divmod(size, n_splits)
    return [base + (i < extra) for i in range(n_splits)]


def add_PCM_noise(weights: torch.Tensor, noise_config: NoiseConfig) -> torch.Tensor:
    GMAX = 180
    OD_TD_DIVERGENCE = 52.5
    WEIGHT_NOISE_MODEL_OD = torch.tensor(
        [2.939751381126213e-05, -0.00371581208142707,
         0.22419685954327148, 2.5797410660159494], dtype=torch.float64)
    WEIGHT_NOISE_MODEL_TD = torch.tensor(
        [1.2329755395573392e-05, -0.003054993405157235,
         0.2453487119885723, 2.110295720240385], dtype=torch.float64)
    epsilon = torch.finfo(torch.float16).tiny
    if noise_config.max_inp_size <= 0:
        scale = 1 / (weights.abs().amax(1).view(-1, 1) + epsilon)
    else:
        _, cols = weights.shape
        split_sizes = get_split_sizes(cols, noise_config.max_inp_size)
        weight_tiles = torch.split(weights, split_sizes, dim=1)
        tile_scales = []
        for tile in weight_tiles:
            tile_max = tile.abs().amax(dim=1, keepdim=True)
            tile_scale = 1 / (tile_max + epsilon)
            tile_scale_expanded = tile_scale.expand(-1, tile.size(1))
            tile_scales.append(tile_scale_expanded)
        scale = torch.cat(tile_scales, dim=1)
    weights = weights * scale * GMAX
    noisy_weights = weights + torch.randn_like(weights) * polyval(
        WEIGHT_NOISE_MODEL_OD, weights.abs())
    noisy_weights[torch.abs(weights) < 0.6] = 0
    replace = weights + torch.randn_like(weights) * polyval(
        WEIGHT_NOISE_MODEL_TD, weights.abs())
    noisy_weights[weights.abs() > OD_TD_DIVERGENCE] = replace[
        weights.abs() > OD_TD_DIVERGENCE]
    noisy_weights = noisy_weights / GMAX / scale
    return noisy_weights
# ---------------------------------------------------------------------------


def _weights(dtype, seed=0, rows=96, cols=300):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, cols, generator=g) * 0.02
    W[:, 5] *= 30                     # outlier column: most |G| fall < 52.5
    W[3] = 0                          # an all-zero row (eps path)
    return W.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bit_identical_to_reference(dtype, seed):
    W = _weights(dtype, seed)
    torch.manual_seed(seed)
    ref = add_PCM_noise(W.clone(), NoiseConfig(noise_type="pcm"))
    torch.manual_seed(seed)
    z_od, z_td = torch.randn_like(W), torch.randn_like(W)
    ours = P.hermes_pcm_noise(W, z_od, z_td)
    assert ours.dtype == ref.dtype == dtype
    assert torch.equal(ours, ref)


def test_all_three_regions_are_exercised():
    G = (_weights(torch.float32).abs()
         / _weights(torch.float32).abs().amax(1, keepdim=True).clamp(min=1e-30)
         * P.HERMES_GMAX)
    assert (G < 0.6).any() and ((G >= 0.6) & (G <= 52.5)).any() and (G > 52.5).any()


def test_bf16_is_float32_rounded():
    W = _weights(torch.bfloat16)
    torch.manual_seed(7)
    z_od, z_td = torch.randn(W.shape), torch.randn(W.shape)
    got = P.hermes_pcm_noise(W, z_od, z_td)
    want = P.hermes_pcm_noise(W.float(), z_od, z_td).to(torch.bfloat16)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)


def test_preset_programs_exactly_the_law_and_nothing_else():
    pre = P.Preset.from_yaml(os.path.join(PRESETS, "hermes_pcm_buechel.yaml"))
    assert pre.prog_law == "hermes_pcm" and pre.b_cell >= 32
    assert (pre.b_dac, pre.b_adc) == (16, 16)
    assert pre.sigma_read == pre.kappa == pre.rho_stuck == 0.0
    assert pre.drift_law == "none"
    W = _weights(torch.float32, rows=700, cols=300)
    st = P.program_chip(W, pre, seed=11)
    gen = torch.Generator(device=W.device).manual_seed(11)
    z_od = torch.randn(W.shape, generator=gen, dtype=torch.float32)
    z_td = torch.randn(W.shape, generator=gen, dtype=torch.float32)
    assert torch.equal(st.W_chip, P.hermes_pcm_noise(W, z_od, z_td))


def test_row_chunking_changes_nothing(monkeypatch):
    pre = P.Preset.from_yaml(os.path.join(PRESETS, "hermes_pcm_buechel.yaml"))
    W = _weights(torch.float32, rows=1024, cols=256)
    whole = P.program_chip(W, pre, seed=5).W_chip
    orig = P._chunked_rows
    monkeypatch.setattr(P, "_chunked_rows",
                        lambda r, c, max_elems=0: orig(r, c, max_elems=256 * 256))
    assert len(list(P._chunked_rows(1024, 256))) > 1
    # Same draws are needed for equality: chunked programming draws per
    # chunk, so compare against the law applied chunk by chunk.
    chunked = P.program_chip(W, pre, seed=5).W_chip
    gen = torch.Generator().manual_seed(5)
    parts = []
    for r0, r1 in orig(1024, 256, max_elems=256 * 256):
        z1 = torch.randn((r1 - r0, 256), generator=gen)
        z2 = torch.randn((r1 - r0, 256), generator=gen)
        parts.append(P.hermes_pcm_noise(W[r0:r1], z1, z2))
    assert torch.equal(chunked, torch.cat(parts))
    assert whole.shape == chunked.shape


def test_every_existing_preset_keeps_the_legacy_law():
    for f in sorted(glob.glob(os.path.join(PRESETS, "*.yaml"))):
        p = P.Preset.from_yaml(f)
        # *_aihwkit_drift* presets: the AIHWKit PCM law
        # (gate test_aihwkit_pcm_law.py).
        want = ("hermes_pcm" if p.preset_id == "hermes_pcm_buechel"
                else "aihwkit_pcm" if "aihwkit_drift" in os.path.basename(f)
                else "tile_rms")
        assert p.prog_law == want, p.preset_id
