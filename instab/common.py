"""Shared utilities: paths, devices, determinism, environment capture, atomic file writes."""

from __future__ import annotations

import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def setup_logging(level=logging.INFO, logfile: str | Path | None = None) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    root = logging.getLogger("instab")
    root.setLevel(level)
    root.handlers.clear()
    for h in [logging.StreamHandler(sys.stdout)] + ([logging.FileHandler(logfile)] if logfile is not None else []):
        h.setFormatter(fmt)
        root.addHandler(h)
    root.propagate = False


# ----------------------------------------------------------------------------
# Paths

def data_root() -> Path:
    """Root for downloaded/prepared data. Override with $INSTAB_DATA_DIR."""
    return Path(os.environ.get("INSTAB_DATA_DIR", Path.home() / ".cache" / "instab"))


def resolve_dataset(dataset: str) -> Path:
    """data.dataset -> folder holding train.bin / val.bin / meta.json.
    A bare name ("climbmix") is a folder in $INSTAB_DATA_DIR; anything with a slash or ~ is a path."""
    if not dataset:
        raise ValueError("data.dataset is empty: give a prepared dataset's name or path")
    if "/" in dataset or dataset.startswith(("~", ".")):
        return Path(dataset).expanduser()
    return data_root() / dataset


def list_datasets() -> list[str]:
    root = data_root()
    return sorted(p.parent.name for p in root.glob("*/meta.json")) if root.exists() else []


def runs_root(cfg_runs_dir: str = "") -> Path:
    return Path(cfg_runs_dir or os.environ.get("INSTAB_RUNS_DIR", REPO_ROOT / "runs"))


# ----------------------------------------------------------------------------
# Devices and determinism

def autodetect_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def compute_dtype_for(device: str) -> torch.dtype:
    # bf16 everywhere (CPU supports it too), so tests exercise the same numerics path as the GPU.
    if device == "cuda" and torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("bf16 needs an Ampere or newer GPU")
    return torch.bfloat16


def configure_determinism(deterministic: bool) -> None:
    """Call before any CUDA work. Bitwise-reproducible training is required for checkpoint replay."""
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    # Numerics (not determinism): keep fp32 accumulation in bf16 GEMMs so emulated FP8 matches
    # a hardware FP8 GEMM with fp32 accumulation, and allow TF32 (exact for FP8-grid inputs).
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


_compile_on = False
_compiled: dict = {}


def set_compile(enabled: bool) -> None:
    """Whether maybe_compiled() compiles the fused kernels (the FP8 quantiser and the optimizer steps)."""
    global _compile_on
    _compile_on = enabled
    if enabled:
        import torch._dynamo.config as dcfg
        # The quantiser is compiled once per (shape, role); there are ~10 of each in a model.
        dcfg.recompile_limit = 64
        dcfg.accumulated_recompile_limit = 1024


def maybe_compiled(fn, on_cuda: bool):
    """`fn` through torch.compile if compiling is on and the data is on a GPU, else `fn` itself."""
    if not (_compile_on and on_cuda):
        return fn
    if fn not in _compiled:
        _compiled[fn] = torch.compile(fn, dynamic=False, fullgraph=True)
    return _compiled[fn]


# ----------------------------------------------------------------------------
# Environment capture (written to every run directory as env.json)

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def git_info() -> dict:
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }


def git_diff() -> str:
    return _git("diff", "HEAD")


def environment_info(device: str) -> dict:
    info = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device": device,
        "argv": sys.argv,
        "git": git_info(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("INSTAB_", "CUBLAS_", "CUDA_VISIBLE", "TORCH_"))},
    }
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = {"name": p.name, "capability": f"{p.major}.{p.minor}", "memory_gb": round(p.total_memory / 2**30, 1),
                       "count": torch.cuda.device_count()}
        try:
            info["gpu"]["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:
            pass
    # Exact package versions (the equivalent of a lock file for this run).
    from importlib import metadata
    info["packages"] = dict(sorted((d.metadata["Name"].lower(), d.version) for d in metadata.distributions()
                                   if d.metadata["Name"]))
    return info


# ----------------------------------------------------------------------------
# Atomic writes (a preempted machine must never leave a half-written file that looks valid)

@contextmanager
def atomic_path(path: str | Path):
    """Yields a temporary path next to `path`; renames it to `path` once the block has written it."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    yield tmp
    os.replace(tmp, path)


def atomic_write_text(path: str | Path, text: str) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text)


def atomic_write_json(path: str | Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str))


def atomic_torch_save(obj, path: str | Path) -> None:
    with atomic_path(path) as tmp:
        torch.save(obj, tmp)
