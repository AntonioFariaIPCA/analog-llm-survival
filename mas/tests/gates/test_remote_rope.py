"""
Gate G24 -- 4.x-era remote code under transformers 5 (Dream-7B).

transformers 5 dropped ROPE_INIT_FUNCTIONS["default"] and leaves a remote
model's non-persistent `inv_freq` buffer uninitialised; Dream loaded that
way decoded garbage.  Pinned: our "default" initialiser is bit-identical to
Qwen2RotaryEmbedding.compute_default_rope_parameters (Dream is a Qwen2.5
derivative); restore_rope_buffers repairs a 4.x-style rotary module and leaves
every native model class untouched (run_mas calls it after every load).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

transformers = pytest.importorskip("transformers")
from mas.harness.llada_gen import _default_rope, restore_rope_buffers  # noqa


def _qwen2_cfg():
    return transformers.Qwen2Config(hidden_size=256, num_attention_heads=2,
                                    num_key_value_heads=1, num_hidden_layers=1,
                                    intermediate_size=64, vocab_size=64,
                                    rope_theta=1_000_000.0)


def test_default_rope_matches_transformers_5():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    cfg = _qwen2_cfg()
    ours, s1 = _default_rope(cfg, device="cpu")
    ref, s2 = Qwen2RotaryEmbedding.compute_default_rope_parameters(cfg, "cpu")
    assert torch.equal(ours, ref) and s1 == s2 == 1.0


class _OldRotary(torch.nn.Module):
    """A 4.x-style rotary module, as in Dream's modeling code."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_init_fn = _default_rope
        inv, self.attention_scaling = self.rope_init_fn(config, "cpu")
        self.register_buffer("inv_freq", inv, persistent=False)
        self.original_inv_freq = self.inv_freq


def test_restore_repairs_an_uninitialised_table():
    cfg = _qwen2_cfg()
    m = torch.nn.Sequential(_OldRotary(cfg))
    good = m[0].inv_freq.clone()
    m[0].inv_freq.copy_(torch.tensor([-1.15e-16, 3.1e-41] + [0.0] * (good.numel() - 2)))
    assert restore_rope_buffers(m) == 1
    assert torch.equal(m[0].inv_freq, good)
    assert torch.equal(m[0].original_inv_freq, good)


@pytest.mark.parametrize("name", ["llama", "qwen2", "phi3"])
def test_native_models_are_untouched(name):
    torch.manual_seed(0)
    small = dict(hidden_size=64, num_attention_heads=2, num_key_value_heads=1,
                 num_hidden_layers=1, intermediate_size=32, vocab_size=64,
                 pad_token_id=0)
    cfg = {"llama": transformers.LlamaConfig, "qwen2": transformers.Qwen2Config,
           "phi3": transformers.Phi3Config}[name](**small)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    before = {k: v.clone() for k, v in model.named_buffers()}
    assert restore_rope_buffers(model) == 0
    for k, v in model.named_buffers():
        assert torch.equal(v, before[k]), k


def test_qwen35_rotary_is_untouched():
    """Qwen3.5 names `rope_init_fn` only as a local in __init__, never as
    an attribute, so the repair must not see it."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    cfg = q.Qwen3_5TextConfig(hidden_size=64, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=32,
                              num_hidden_layers=4, intermediate_size=32,
                              vocab_size=64)
    rot = q.Qwen3_5TextRotaryEmbedding(cfg)
    assert not hasattr(rot, "rope_init_fn")
    before = rot.inv_freq.clone()
    assert restore_rope_buffers(torch.nn.Sequential(rot)) == 0
    assert torch.equal(rot.inv_freq, before)
