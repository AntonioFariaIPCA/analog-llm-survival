"""
diffugpt_gen.py -- load DiffuGPT and run its masked-diffusion loop.

"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# Mask sentinel [¨M¨] (added_tokens.json), one past GPT-2's 50257-token vocab.
DIFFUGPT_MASK_ID = 50257


def _make_bidirectional(model) -> None:
    """
    Remove GPT-2's causal mask (required for correctness).

    A diffusion LM denoises the whole block at once, so every position must
    attend to every other.  With the causal mask kept, the next-token
    distribution collapses to near-uniform (top-1 probability 0.04-0.08) and
    generation degenerates into repeated single tokens.

    Patches transformers 5.x's module-level `create_causal_mask` (process-wide)
    and, for 4.x, fills each attention's causal `bias` buffer.
    """
    import transformers.models.gpt2.modeling_gpt2 as _gpt2

    if not getattr(_gpt2, "_mas_bidirectional_patched", False):
        _gpt2.create_causal_mask = lambda *a, **k: None
        _gpt2._mas_bidirectional_patched = True

    # 4.x fallback, harmless when the buffers do not exist.
    import torch as _t
    for block in model.transformer.h:
        attn = block.attn
        if getattr(attn, "bias", None) is not None and \
                attn.bias.dtype == _t.bool:
            attn.bias = _t.ones_like(attn.bias, dtype=_t.bool)
        if hasattr(attn, "is_causal"):
            attn.is_causal = False
    model.config._attn_implementation = "eager"


def remap_state_dict(sd: dict) -> dict:
    """checkpoint names -> GPT2LMHeadModel names."""
    out = {}
    for k, v in sd.items():
        if k.startswith("denoise_model."):
            out["transformer." + k[len("denoise_model."):]] = v
        elif k == "embed_tokens.weight":
            out["transformer.wte.weight"] = v
            out["lm_head.weight"] = v          # tied
        else:
            out[k] = v
    return out


def load_diffugpt(model_id: str, dtype=torch.float32):
    """
    Load a DiffuGPT checkpoint into GPT2LMHeadModel with the keys remapped.

    Returns (model, tokenizer).  Raises if the remap did not cover the
    checkpoint, so a silent random init is never reachable.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer, GPT2LMHeadModel

    cfg = AutoConfig.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)

    sd = remap_state_dict(load_file(hf_hub_download(model_id,
                                                    "model.safetensors")))
    # The checkpoint's embedding carries the extra mask row; size the
    # model to match rather than truncating it.
    cfg.vocab_size = sd["transformer.wte.weight"].shape[0]

    model = GPT2LMHeadModel(cfg)
    _make_bidirectional(model)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing
                    if not k.endswith(".attn.bias")      # causal masks
                    and not k.endswith(".attn.masked_bias")]
    if real_missing:
        raise RuntimeError(
            f"DiffuGPT remap incomplete: {len(real_missing)} keys still "
            f"missing, e.g. {real_missing[:5]}.  Loading would have "
            f"produced randomly-initialised weights.")
    return model.to(dtype), tok


def top_p_logits(logits: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    """Nucleus filter, transcribed from the reference implementation."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumulative > p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    scatter_remove = remove.scatter(-1, sorted_indices, remove)
    return logits.masked_fill(scatter_remove, float("-inf"))


@torch.no_grad()
def generate_diffugpt(model, prompt_ids: torch.Tensor, *,
                      gen_length: int = 256, steps: int = 64,
                      mask_id: int = DIFFUGPT_MASK_ID,
                      logits_temp: float = 0.95,
                      topp_temp: float = 0.9,
                      shift: bool = True) -> torch.Tensor:
    """
    DiffuGPT's own sampler, transcribed from the authors' `generate_samples`
    (HKUNLP/DiffuLLaMA, model.py).  Three details differ from LLaDA's loop
    and each one destroys the output if changed:

    * The shift: DiffuGPT was adapted from a causal GPT-2, so the prediction
      for position i appears at index i-1 (the reference's `--shift`).
    * Random unmasking: at step t each still-masked position is committed
      independently with probability 1/(t+1).  Committing the most confident
      positions (LLaDA's rule) fills the block with one repeated token.
    * Sampling: categorical sampling from top-p filtered, temperature-scaled
      logits.  Greedy decoding is not this model's trained sampler and
      collapses the same way; determinism comes from seeding.

    Positions outside the prompt start as `mask_id`; the prompt itself is
    never remasked (`src_mask`).
    """
    B, P = prompt_ids.shape
    dev = prompt_ids.device
    total = P + gen_length

    x = torch.zeros((B, total), dtype=torch.long, device=dev)
    x[:, :P] = prompt_ids
    src_mask = torch.zeros((B, total), dtype=torch.bool, device=dev)
    src_mask[:, :P] = True

    maskable = ~src_mask
    xt = x.masked_fill(maskable, mask_id)

    def _predict(cur: torch.Tensor) -> torch.Tensor:
        logits = model(cur).logits
        scores = torch.log_softmax(
            top_p_logits(logits / logits_temp, p=topp_temp), dim=-1)
        x0 = torch.distributions.Categorical(logits=scores).sample()
        if shift:
            x0 = torch.cat([cur[:, 0:1], x0[:, :-1]], dim=1)
        return x0

    x0 = _predict(xt)
    x0 = xt.masked_scatter(maskable, x0[maskable])

    for t in range(steps - 1, 0, -1):
        p_to_x0 = 1.0 / (t + 1)
        commit = maskable & (torch.rand_like(x0, dtype=torch.float)
                             < p_to_x0)
        xt.masked_scatter_(commit, x0[commit])
        maskable = maskable.masked_fill(commit, False)

        x0 = _predict(xt)
        x0 = xt.masked_scatter(maskable, x0[maskable])

    return x0
