"""
fused.py -- loader for the fused converter kernel (csrc/convert.cu).

The reference NoisyLinear path is a chain of small PyTorch kernels; at
decode batch sizes the GPU spends most of its time waiting for the CPU to
launch them (measured on SmolLM2: 4.5 s CPU against 1.1 s GPU per 32
tokens).  `row_stage` does one converter stage -- read noise, ADC or DAC,
K-tile accumulation, bias -- in a single launch, BIT-IDENTICALLY to the
reference (gate G15; LAB_RECORD E9).

Which implementation ran is recorded per run as `sim_impl`:
"reference", or "fused-<hash of convert.cu>".  MAS_SIM_IMPL=reference
forces the reference path; a failed build falls back to it loudly.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "csrc", "convert.cu")
_ext = None
_tried = False
_err: str | None = None


def source_hash() -> str:
    with open(_SRC, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:8]


def _load():
    global _ext, _tried, _err
    if _tried:
        return _ext
    _tried = True
    try:
        if not os.environ.get("CUDA_HOME"):
            nvcc = shutil.which("nvcc")
            if nvcc:
                os.environ["CUDA_HOME"] = os.path.dirname(os.path.dirname(nvcc))
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
        from torch.utils.cpp_extension import load
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _ext = load(name=f"mas_convert_{source_hash()}", sources=[_SRC],
                        extra_cuda_cflags=["-O3", "--fmad=false"],
                        extra_cflags=["-O3"], verbose=False)
    except Exception as e:                    # noqa: BLE001
        _err = f"{type(e).__name__}: {e}"
        print(f"[mas.fused] fused kernel unavailable, using the reference "
              f"path: {_err[:300]}", file=sys.stderr, flush=True)
        _ext = None
    return _ext


def wanted() -> bool:
    return os.environ.get("MAS_SIM_IMPL", "fused").lower() != "reference"


def available() -> bool:
    return wanted() and _load() is not None


def impl_name() -> str:
    return f"fused-{source_hash()}" if available() else "reference"


def row_stage(y, noise=None, xnorm=None, sr=0.0, bits=0, fs_col=None,
              acc=None, bias=None, force_row=None,
              force_scalar=None):
    """See convert.cu.  All tensors contiguous, same dtype as y.

    `force_row` (default: MAS_STAGE_LAYOUT=row) keeps the one-block-per-row
    layout everywhere; otherwise stages that need no row reduction use the
    (row, column-chunk) layout, with 16-byte bf16 accesses where aligned
    (`force_scalar`, MAS_STAGE_LAYOUT=scalar, disables those) -- all
    bit-identical (gate G15e)."""
    lay = os.environ.get("MAS_STAGE_LAYOUT", "")
    if force_row is None:
        force_row = lay == "row"
    if force_scalar is None:
        force_scalar = lay == "scalar"
    return _load().row_stage(y, noise, xnorm, float(sr), int(bits), fs_col,
                             acc, bias, bool(force_row), bool(force_scalar))


# All K-tiles of a realistic layer in one launch (convert.cu tiles_stage,
# LAB_RECORD E22); at most MAX_TILES tiles.
MAX_TILES = 96


def tiles_wanted() -> bool:
    return os.environ.get("MAS_TILE_STAGE", "1") != "0"


def tiles_stage(ys, noises=None, xnorms=None, sr=0.0, bits=0, fs_tiles=None,
                bias=None, force_scalar=None):
    """The output of row_stage called once per tile (acc = previous output,
    bias on the last tile) -- bit-identical (gate G15f).  Frozen reference
    (fs_tiles: one row per tile) or no ADC only."""
    if force_scalar is None:
        force_scalar = os.environ.get("MAS_STAGE_LAYOUT", "") == "scalar"
    return _load().tiles_stage(list(ys), None if noises is None else list(noises),
                               None if xnorms is None else list(xnorms),
                               float(sr), int(bits), fs_tiles, bias,
                               bool(force_scalar))
