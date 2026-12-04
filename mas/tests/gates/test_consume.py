"""
Gate G16 -- freeing the original weights during programming changes nothing.

With AnalogModel.program(consume_originals=True), large models (drop_ideal)
borrow the original weights and free each as soon as its layer is
programmed, instead of keeping a second full weight set alive for restore().
Both ways must give bit-identical programmed weights, rho_W and logits; a tied
LM head's storage is never freed, and no layer keeps a dead weight-sized
tensor after finalize.

MAS_G16_MODELS overrides the models (comma-separated HF ids).
"""
from __future__ import annotations

import gc
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.noise.primitives import Preset                          # noqa: E402
from mas.noise.wrapper import AnalogModel                        # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs CUDA")
PRESETS = os.environ.get("MAS_PRESET_DIR", os.path.join(
    HERE, "..", "..", "configs", "presets"))
MODELS = os.environ.get(
    "MAS_G16_MODELS",
    "HuggingFaceTB/SmolLM2-360M-Instruct,Qwen/Qwen3.5-0.8B").split(",")


def _load(mid):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        mid, dtype=torch.bfloat16).cuda().eval()


def _program(mid, consume, preset):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = _load(mid)
    base = torch.cuda.memory_allocated()
    emb = model.get_input_embeddings().weight
    emb_ptr, emb_sum = emb.data_ptr(), emb.float().sum().item()
    ids = torch.arange(3, 67, device="cuda")[None].repeat(2, 1)
    with AnalogModel(model, clone_ideal=not consume) as am:
        am.program(seed=5, preset=preset, streaming=True, age=None,
                   cadence=None, consume_originals=consume)
        with torch.no_grad():
            logits = model(ids).logits.float().cpu()
        peak = torch.cuda.max_memory_allocated() - base
        weff = {n: l._effective_weight().cpu() for n, l in am.layers.items()}
        rho = am.rho_W_perlayer()
        rho_g = am.rho_W_global()
        n_consumed = getattr(am, "n_consumed", 0)
        n_layers = len(am.layers)
        # After finalize, a layer may hold one weight-sized tensor (the
        # effective weight); R / full_scale / nu are dead after programming.
        leftover = sum(t.numel() for l in am.layers.values()
                       for t in (l.state.R, l.state.full_scale, l.state.nu)
                       if t is not None)
    emb_after = model.get_input_embeddings().weight
    intact = (emb_after.data_ptr() == emb_ptr and emb_after.numel() > 0
              and emb_after.float().sum().item() == emb_sum)
    del model
    return dict(weff=weff, rho=rho, rho_g=rho_g, logits=logits, peak=peak,
                n_consumed=n_consumed, n_layers=n_layers, emb_intact=intact,
                leftover=leftover)


@pytest.mark.parametrize("mid", MODELS)
@pytest.mark.parametrize("preset_id", ["pcm_v2", "grid_b2_r069"])
def test_g16_consume_is_bit_identical(mid, preset_id):
    p = Preset.from_yaml(os.path.join(PRESETS, f"{preset_id}.yaml"))
    old = _program(mid, consume=False, preset=p)
    new = _program(mid, consume=True, preset=p)
    assert old["weff"].keys() == new["weff"].keys()
    for n in old["weff"]:
        assert torch.equal(old["weff"][n], new["weff"][n]), n
        assert old["rho"].get(n) == new["rho"].get(n), n
    assert old["rho_g"] == new["rho_g"]
    assert torch.equal(old["logits"], new["logits"])
    assert new["emb_intact"] and old["emb_intact"]
    assert new["n_consumed"] > 0.9 * new["n_layers"]
    assert old["leftover"] == 0 and new["leftover"] == 0
    print(f"\n{mid} {preset_id}: {new['n_consumed']}/{new['n_layers']} "
          f"originals freed; peak above load: old "
          f"{old['peak'] / 2**30:.2f} GiB -> new {new['peak'] / 2**30:.2f} GiB")
    assert new["peak"] < old["peak"]
