"""
llada_gen.py -- LLaDA's native masked-diffusion generation loop.


"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

# LLaDA's mask sentinel (fixed by the released checkpoints).
MASK_ID = 126336


def _default_rope(config, device=None, seq_len=None, **_):
    """
    The plain RoPE initialiser transformers 4.x registered as "default".

    5.x dropped the "default" entry from ROPE_INIT_FUNCTIONS (each model
    class now computes it itself), but 4.x-era remote code -- Dream's
    DreamRotaryEmbedding -- still looks it up.  Same arithmetic as 4.x's
    _compute_default_rope_parameters and as 5.x's per-class
    compute_default_rope_parameters (gate G24 checks the latter), reading
    rope_theta wherever the config keeps it.
    """
    import torch
    base = getattr(config, "rope_theta", None)
    if base is None:
        base = config.rope_parameters["rope_theta"]
    prf = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = (getattr(config, "head_dim", None)
                or config.hidden_size // config.num_attention_heads)
    dim = int(head_dim * prf)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64)
                               .to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def _register_default_rope() -> None:
    from transformers import modeling_rope_utils as mru
    mru.ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope)


def restore_rope_buffers(model) -> int:
    """
    Recompute 4.x-style rotary tables after loading; returns how many.

    transformers 5 builds a model without initialising memory and then
    fills only what the checkpoint holds.  A 4.x-era rotary module (it
    carries `rope_init_fn`, as Dream's does) keeps `inv_freq` as a
    NON-persistent buffer computed in __init__, so under 5.x it is left as
    uninitialised memory: Dream loaded that way decoded garbage (inv_freq
    read -1e-16, 3e-41, 0 ...).  Native 5.x models recompute their own; this
    touches only modules with `rope_init_fn`.
    """
    import torch
    n = 0
    for mod in model.modules():
        fn = getattr(mod, "rope_init_fn", None)
        buf = getattr(mod, "inv_freq", None)
        if fn is None or not isinstance(buf, torch.Tensor):
            continue
        inv_freq, scaling = fn(mod.config, buf.device)
        with torch.no_grad():
            buf.copy_(inv_freq.to(buf.dtype))
        if hasattr(mod, "original_inv_freq"):
            mod.original_inv_freq = buf.clone()
        if hasattr(mod, "attention_scaling"):
            mod.attention_scaling = scaling
        n += 1
    return n


def patch_for_transformers_v5() -> None:
    """
    Make LLaDA's bundled modelling code loadable under transformers 5.x.

    The released `modeling_llada.py` was written against transformers 4.x
    and does not define `all_tied_weights_keys`, which 5.x reads during
    `_finalize_model_loading`.  Loading therefore dies with

        AttributeError: 'LLaDAModelLM' object has no attribute
                        'all_tied_weights_keys'

    Downgrading transformers is not an option -- Qwen3.5 and the rest of
    the suite need 5.x -- so the missing attribute is supplied on the
    class instead.  An empty mapping is the correct value here, not a
    workaround: LLaDA's config sets weight_tying=false, so there are no
    tied weights to declare.  Called lazily, after the remote code has
    been imported by from_pretrained's first attempt.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from transformers import modeling_utils

    # The remote class is built during from_pretrained, so the attribute
    # has to be attached as the class object appears rather than
    # afterwards.  Wrapping the loader is the narrowest hook: it fires
    # once per dynamic class and touches nothing else in the stack.
    if getattr(get_class_from_dynamic_module, "_mas_patched", False):
        return
    _register_default_rope()
    _orig = get_class_from_dynamic_module

    def _adapt(cls):
        """Give a 4.x-era remote class the surface 5.x expects."""
        if not isinstance(cls, type):
            return cls
        if not hasattr(cls, "all_tied_weights_keys"):
            cls.all_tied_weights_keys = {}
        # `use_cache` was a PretrainedConfig default in 4.x and is not one
        # in 5.x, but modeling_llada.forward still reads
        # `self.config.use_cache` unconditionally.  LLaDAConfig.__init__
        # declares `use_cache: bool = False`, so False is the model's OWN
        # default -- and it is the right value regardless: masked-diffusion
        # decoding re-reads the whole block every step and has no
        # autoregressive KV cache to reuse.
        if cls.__name__.endswith("Config"):
            if "use_cache" not in getattr(cls, "attribute_map", {}) \
                    and not hasattr(cls, "use_cache"):
                cls.use_cache = False
        # 5.x calls tie_weights(missing_keys=..., recompute_mapping=...);
        # the 4.x signature takes neither.  Swallow the new kwargs rather
        # than reimplement tying: with weight_tying=false there is nothing
        # to tie, so the call is a no-op either way.
        tw = cls.__dict__.get("tie_weights")
        if tw is not None and not getattr(tw, "_mas_adapted", False):
            def tie_weights(self, *a, _orig_tw=tw, **kw):
                kw.pop("missing_keys", None)
                kw.pop("recompute_mapping", None)
                return _orig_tw(self, *a, **kw)
            tie_weights._mas_adapted = True
            cls.tie_weights = tie_weights
        return cls

    def _wrapped(*a, **kw):
        return _adapt(_orig(*a, **kw))

    _wrapped._mas_patched = True
    import transformers.dynamic_module_utils as _dmu
    _dmu.get_class_from_dynamic_module = _wrapped
    modeling_utils.get_class_from_dynamic_module = _wrapped
    # transformers.models.auto.* imported the symbol by value at import
    # time, so rebinding the module attribute alone would miss it.
    try:
        import transformers.models.auto.auto_factory as _af
        _af.get_class_from_dynamic_module = _wrapped
    except Exception:
        pass


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Reference-implementation sampling helper.

    At temperature 0 this is a plain argmax, which is what the manual's
    frozen decoding protocol (§2.2, greedy) requires -- so under the
    measurement protocol no Gumbel noise is added at all and every source
    of output variation is the analog noise, exactly as for the AR models.
    """
    if temperature <= 0.0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits)
    return logits / temperature + (-torch.log(-torch.log(noise)))


def get_num_transfer_tokens(mask_index: torch.Tensor,
                            steps: int) -> torch.Tensor:
    """
    How many tokens to unmask at each step, spread as evenly as possible.

    Reference behaviour: the masked count is divided by the number of
    steps, and the remainder is distributed one-per-step over the first
    few steps so the totals add up exactly.
    """
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = torch.div(mask_num, steps, rounding_mode="floor")
    remainder = mask_num % steps
    out = torch.zeros(mask_num.size(0), steps, device=mask_index.device,
                      dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        out[i, : remainder[i]] += 1
    return out


@torch.no_grad()
def llada_generate(
    model,
    prompt_ids: torch.Tensor,
    gen_length: int = 256,
    steps: int = 128,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = MASK_ID,
    on_step=None,
    step_offset: int = 0,
) -> tuple[torch.Tensor, int]:
    """
    Masked-diffusion generation.

    Returns (sequence, n_steps_taken).  `n_steps_taken` is the
    noise_exposures figure Doc 2 §2.8 asks to log: the number of forward
    passes, i.e. the number of times P3 was resampled.

    `on_step` is called once per denoising step, which is where the
    renormalisation cadence hooks in -- §2.2 counts LLaDA's renorm
    interval in STEPS, not tokens.

    `step_offset` is the number of steps already taken in this run before
    this call.  The hook's cadence is counted against a RUN-GLOBAL step
    index, not a per-call one: without it a cadence larger than `steps`
    (FeFET specifies 1024 against 128 steps) could never be reached,
    because the counter restarted on every batch.  See error E2 in the lab
    record -- the bug had no effect on published results, since renorm is
    applied at programming time and age is fixed for a run, but the
    counter is wrong and would bite any cadence or age sweep.

    The returned count is still the steps taken by THIS call, which is
    what `noise_exposures` logs per item (Doc 2 §2.8).
    """
    B, P = prompt_ids.shape
    x = torch.full((B, P + gen_length), mask_id, dtype=torch.long,
                   device=model.device)
    x[:, :P] = prompt_ids.clone()
    prompt_index = x != mask_id

    assert gen_length % block_length == 0, \
        "gen_length must be a whole number of blocks"
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0, \
        "steps must divide evenly across blocks"
    steps_per_block = steps // num_blocks

    taken = 0
    for b in range(num_blocks):
        lo = P + b * block_length
        hi = P + (b + 1) * block_length
        block_mask_index = x[:, lo:hi] == mask_id
        num_transfer = get_num_transfer_tokens(block_mask_index,
                                               steps_per_block)
        for i in range(steps_per_block):
            mask_index = x == mask_id
            if not bool(mask_index.any()):
                break

            logits = model(x).logits
            taken += 1
            if on_step is not None:
                on_step(step_offset + taken)

            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1,
                                 index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]),
                                  device=x0.device)
            else:
                raise NotImplementedError(remasking)

            # Never revisit tokens outside the current block.
            x0_p[:, hi:] = float("-inf")

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p,
                                     torch.tensor(float("-inf"),
                                                  device=x0.device,
                                                  dtype=x0_p.dtype))

            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                k = int(num_transfer[j, i])
                if k > 0:
                    _, idx = torch.topk(confidence[j], k=k)
                    transfer_index[j, idx] = True
            x[transfer_index] = x0[transfer_index]

    return x, taken
