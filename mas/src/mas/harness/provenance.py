"""
provenance.py -- which simulator build produced a cell.

`sim_impl` ("fused-<sha1[:8] of convert.cu>", noise/fused.py) identifies the
CUDA kernel only; a change to any other file on the numeric path is
invisible to it.  `build_record()` adds to every registry record, without
touching run_id or the variant hash:

  sim_src        sha1[:8] over the per-file hashes below (one identifier);
  sim_src_files  {path: sha1[:8]} for every file in NUMERIC_SOURCES;
  git_commit     HEAD of the repository the code was loaded from (None if
                 not a git checkout);
  git_dirty      True if any NUMERIC_SOURCES file differs from HEAD
                 (None if unknown); a dirty build is not reproducible
                 from the commit alone;
  env            torch, its CUDA, cuDNN and transformers versions.
"""
from __future__ import annotations

import functools
import hashlib
import os
import subprocess

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/mas
_MAS = os.path.dirname(os.path.dirname(_SRC))                       # mas/

# Paths relative to mas/.  Everything that can change a completion or a
# scored field; tests, analysis scripts and presets (which are hashed into
# the run_id through the preset) are not listed.
NUMERIC_SOURCES = (
    "src/mas/noise/csrc/convert.cu",
    "src/mas/noise/fused.py",
    "src/mas/noise/noisy_linear.py",
    "src/mas/noise/primitives.py",
    "src/mas/noise/wrapper.py",
    "src/mas/noise/pcm_drift_aihwkit.py",
    "src/mas/harness/generate.py",
    "src/mas/harness/runner.py",
    "src/mas/harness/scoring.py",
    "src/mas/harness/linattn.py",
    "src/mas/harness/llada_gen.py",
    "src/mas/harness/dream_gen.py",
    "src/mas/harness/incoherence.py",
    "run_mas.py",
)


def _sha1(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return None


def source_hashes(root: str = _MAS,
                  files: tuple[str, ...] = NUMERIC_SOURCES) -> dict:
    """{relative path: sha1[:8] or None if missing}."""
    out = {}
    for rel in files:
        h = _sha1(os.path.join(root, rel))
        out[rel] = h[:8] if h else None
    return out


def combined_hash(per_file: dict) -> str:
    """One identifier for the whole set (order-independent, path-aware)."""
    blob = "\n".join(f"{k}={per_file[k]}" for k in sorted(per_file))
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def _git(root: str, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True,
                           text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _env() -> dict:
    import torch
    try:
        import transformers
        tv = transformers.__version__
    except ImportError:                                  # pragma: no cover
        tv = None
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": cudnn, "transformers": tv}


@functools.lru_cache(maxsize=None)
def build_record(root: str = _MAS) -> dict:
    """Cached per process: the code a process runs is the code it loaded."""
    files = source_hashes(root)
    commit = _git(root, "rev-parse", "HEAD")
    dirty = None
    if commit is not None:
        st = _git(root, "status", "--porcelain", "--", *NUMERIC_SOURCES)
        dirty = None if st is None else bool(st)
    return {"sim_src": combined_hash(files), "sim_src_files": files,
            "git_commit": commit, "git_dirty": dirty, "env": _env()}
