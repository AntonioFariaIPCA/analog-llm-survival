"""
linattn.py -- pin the linear-attention kernels of hybrid models explicitly.

Qwen3.5 is a hybrid model: three of every four layers are Gated DeltaNet
linear attention.  transformers decides at IMPORT time how to run them:

  * if `flash-linear-attention` (fla) is importable, the chunked and
    recurrent delta rules and the gated RMSNorm come from fla's Triton
    kernels;
  * otherwise they fall back to the pure-PyTorch reference functions in
    the modelling file.

The two are the same mathematics but not the same floating-point
arithmetic (measured: ~5e-3 relative difference in bf16, the size of one
bf16 ulp).  Leaving the choice to whatever happens to be installed would
let a package install silently change the numerics of every later Qwen3.5
cell -- including replicate seeds of a cell whose earlier seeds ran on the
other kernel.  So the choice is made HERE, per run, from the run
configuration, and recorded:

    "torch"  the pure-PyTorch reference -- what every Qwen3.5 run made
             before 2026-09-23 used.  The default, so legacy cells keep
             their run_id and their numerics even with fla installed.
    "fla"    fla's kernels (and its fused gated RMSNorm), as transformers
             wires them when fla is installed.  Hashed into the variant tag.

The short causal convolution stays on the PyTorch path under both, because
the `causal-conv1d` CUDA package is not installed; that is recorded too.

LAB_RECORD E9 documents the equivalence evidence for the two kernels.

Host round trip in the "torch" reference (LAB_RECORD E11)
---------------------------------------------------------
transformers' reference delta rules build their zero buffers with
`torch.zeros(...).to(value)`: allocated and zero-filled on the HOST, then
copied to the GPU.  The recurrent rule runs once per generated token in
every linear-attention layer, so each decode step made 24 blocking
host->device copies (Qwen3.5-4B: 37.5 % of wall time on that one line,
GPU utilisation 1-5 %).  The "torch" kernel therefore installs:

  * `recurrent_delta_rule` -- the transformers function verbatim except
    that both zero buffers are created directly on `value`'s device and
    dtype.  `.to(value)` of a float32 zero tensor IS a zero tensor of
    value's dtype on value's device, so the arithmetic is unchanged;
  * the transformers chunked rule (prefill, once per batch) run under
    `with value.device:` so its one host-side `torch.zeros` lands on the
    GPU directly.

Gate G19 checks both are bit-identical (torch.equal) to the transformers
originals, and `_check_source` refuses to run if transformers' source for
them is not the one this copy was made from.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import sys

import torch
import torch.nn as nn

KERNELS = ("torch", "fla")

# sha256 of inspect.getsource() of the transformers 5.5.0 functions this
# module replaces or wraps.  A different transformers must be re-checked
# (G19) before these hashes are updated.
_SOURCE_SHA256 = {
    "torch_recurrent_gated_delta_rule":
        "0764d99b2091eb050b0d8009d97167a4b0f67f7452a3530b6c8cbc49f530e28e",
    "torch_chunk_gated_delta_rule":
        "3cf91cd1d7af6970672f5b78dd7889b54b24568c16326e73259e57bc32a4a361",
    "l2norm":
        "6bfc53d1a491d0ae3856b85cb7fde1ea2198d5e3ed427953652cf2ede696e6fd",
}


def _check_source(src) -> None:
    for name, want in _SOURCE_SHA256.items():
        got = hashlib.sha256(
            inspect.getsource(getattr(src, name)).encode()).hexdigest()
        if got != want:
            raise RuntimeError(
                f"{src.__name__}.{name} is not the source the device-fixed "
                f"reference was copied from (sha256 {got[:12]} != "
                f"{want[:12]}); re-verify gate G19 before running")


def recurrent_delta_rule(src, query, key, value, g, beta, initial_state,
                         output_final_state, use_qk_l2norm_in_kernel=False):
    """transformers' torch_recurrent_gated_delta_rule, zeros on device."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = src.l2norm(query, dim=-1, eps=1e-6)
        key = src.l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim,
                                dtype=value.dtype, device=value.device)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim,
                    dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def chunk_delta_rule(src, query, key, value, *args, **kwargs):
    """transformers' torch_chunk_gated_delta_rule under value's device."""
    with value.device:
        return src.torch_chunk_gated_delta_rule(query, key, value,
                                                *args, **kwargs)


def reference_kernels(src):
    """The device-fixed "torch" pair, bound to the modelling module."""
    _check_source(src)
    return (functools.partial(chunk_delta_rule, src),
            functools.partial(recurrent_delta_rule, src))


def _delta_modules(model: nn.Module) -> list[nn.Module]:
    """Every Gated DeltaNet block (it owns both delta-rule callables)."""
    return [m for m in model.modules()
            if hasattr(m, "chunk_gated_delta_rule")
            and hasattr(m, "recurrent_gated_delta_rule")]


def pin_linear_attention(model: nn.Module, kernel: str) -> dict:
    """
    Force every linear-attention block of `model` onto `kernel`.

    Returns a record for the registry.  A model with no linear-attention
    blocks accepts only the default, so a non-default request cannot create
    a variant that changes nothing.
    """
    if kernel not in KERNELS:
        raise ValueError(f"linear-attention kernel {kernel!r}; "
                         f"expected one of {KERNELS}")
    mods = _delta_modules(model)
    if not mods:
        if kernel != "torch":
            raise ValueError(f"lin_attn={kernel!r} requested, but the model "
                             "has no linear-attention layers")
        return {"lin_attn": "n/a", "n_linear_attn_layers": 0}

    src = sys.modules[type(mods[0]).__module__]
    ref_norm_cls = next(getattr(src, n) for n in dir(src)
                        if n.endswith("RMSNormGated")
                        and not n.startswith("Fused"))
    if kernel == "fla":
        from fla.modules import FusedRMSNormGated
        from fla.ops.gated_delta_rule import (chunk_gated_delta_rule,
                                              fused_recurrent_gated_delta_rule)
        import fla
        chunk, recur = chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        version = getattr(fla, "__version__", "?")
    else:
        chunk, recur = reference_kernels(src)     # E11: zeros on device
        version = None

    for m in mods:
        m.chunk_gated_delta_rule = chunk
        m.recurrent_gated_delta_rule = recur
        # Causal conv: PyTorch path under both kernels (see module doc).
        m.causal_conv1d_fn = None
        m.causal_conv1d_update = src.torch_causal_conv1d_update
        old = m.norm
        w = old.weight.detach()
        eps = getattr(old, "variance_epsilon", getattr(old, "eps", None))
        if kernel == "fla":
            if not isinstance(old, FusedRMSNormGated):
                # Constructed exactly as transformers does when fla is
                # installed (activation = config.hidden_act).
                new = FusedRMSNormGated(w.shape[0], eps=eps,
                                        activation=getattr(m, "activation", "silu"),
                                        device=w.device, dtype=w.dtype)
                new.weight.data.copy_(w)
                m.norm = new
        elif type(old) is not ref_norm_cls:
            new = ref_norm_cls(w.shape[0], eps=eps).to(device=w.device,
                                                       dtype=w.dtype)
            new.weight.data.copy_(w)
            m.norm = new
    return {"lin_attn": kernel, "lin_attn_version": version,
            "causal_conv": "torch", "n_linear_attn_layers": len(mods)}


def _fn_name(f) -> str:
    f = getattr(f, "func", f)                  # unwrap functools.partial
    return f"{f.__module__}.{f.__name__}"


def describe(model: nn.Module) -> dict:
    """What the linear-attention blocks are running right now."""
    mods = _delta_modules(model)
    if not mods:
        return {"lin_attn": "n/a"}
    m = mods[0]
    return {"chunk": _fn_name(m.chunk_gated_delta_rule),
            "recurrent": _fn_name(m.recurrent_gated_delta_rule),
            "norm": type(m.norm).__name__}
