"""
dream_gen.py -- Dream-7B's native diffusion generation, on the LLaDA contract.

Dream-v0-Instruct-7B (initialised from Qwen2.5-7B, the study's AR parent in
the diffusion pair) ships its own `diffusion_generate`.  This wraps it so
generate.run_one can treat it exactly like llada_generate: returns
(sequences, n_steps_taken), and calls `on_step(run_global_step)` once per
denoising step -- one full forward pass, i.e. one read-noise draw -- which is
where the renormalisation cadence hooks in (renorm counted in steps).

Frozen choices (manual s. 2.2: greedy, the model's own defaults otherwise):
  * temperature 0 and alg="entropy", alg_temp=0: deterministic, confidence-
    ordered unmasking.  Dream's DEFAULT alg ("origin") picks positions to
    unmask at random even at temperature 0, which would add a stochastic
    source other than the analog noise.
  * gen_length / steps as for LLaDA (256 tokens, 128 steps), so the two
    diffusion models see the same number of noisy forward passes per answer.

Under transformers 5 Dream needs three adaptations, all in llada_gen /
run_mas and gated by G24: the "default" RoPE initialiser, the rotary tables
recomputed after loading (else uninitialised), and the generation config
built here from the model config (5.x's from_model_config cannot build it).
The last is what 4.x's DreamGenerationConfig.from_model_config produced.
"""
from __future__ import annotations

import sys

import torch


def dream_generate(model, prompt_ids: torch.Tensor,
                   attention_mask: torch.Tensor | None = None,
                   gen_length: int = 256, steps: int = 128,
                   on_step=None, step_offset: int = 0,
                   temperature: float = 0.0, top_p: float | None = None,
                   sample_seed: int | None = None
                   ) -> tuple[torch.Tensor, int]:
    """
    temperature/top_p > 0 is the Dream authors' protocol (README: T 0.2,
    top-p 0.95, 512 tokens / 512 steps).  Its sampling draws come from the
    GLOBAL torch generator, seeded here per batch (`sample_seed`) so every
    condition of the study sees the same sampling stream: the analog read
    noise uses its own seeded per-layer generators (LAB_RECORD E8), so the
    two never share draws and differences between conditions are analog.
    """
    if sample_seed is not None:
        torch.manual_seed(int(sample_seed))
    GC = sys.modules[type(model).__module__].DreamGenerationConfig
    c = model.config
    gc = GC(mask_token_id=c.mask_token_id, pad_token_id=c.pad_token_id,
            bos_token_id=c.bos_token_id, eos_token_id=c.eos_token_id,
            max_new_tokens=gen_length, steps=steps, temperature=temperature,
            top_p=top_p, alg="entropy", alg_temp=0.0,
            return_dict_in_generate=True)
    taken = {"n": 0}

    def _hook(i, x, logits):
        taken["n"] += 1
        if on_step is not None:
            on_step(step_offset + taken["n"])
        return logits

    out = model.diffusion_generate(prompt_ids, attention_mask=attention_mask,
                                   generation_config=gc,
                                   generation_logits_hook_func=_hook)
    return out.sequences, taken["n"]
