"""Seeding, device/dtype selection, config loading and run logging."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stable_seed(*parts) -> int:
    """A seed derived from the given parts that is the same across runs and machines
    (Python's built-in hash() is randomized per process, so we don't use it)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16)


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device, pref: str = "auto", fp16_fallback: str | None = None) -> torch.dtype:
    """fp32 on CPU and on Apple MPS; bf16 on CUDA GPUs that support it; fp16 otherwise (e.g. T4).

    MPS uses fp32 on purpose: in bf16, padded batches drift from one-at-a-time scores by
    ~0.01 nats/token (checked with Qwen3-0.6B), enough to blur small history effects, and a 1B
    model in fp32 fits comfortably in unified memory.
    `fp16_fallback` lets a model that is unstable in fp16 (Gemma) use another dtype instead."""
    if pref != "auto":
        chosen = getattr(torch, pref)
    elif device.type in ("cpu", "mps"):
        chosen = torch.float32
    elif torch.cuda.is_bf16_supported(including_emulation=False):
        chosen = torch.bfloat16
    else:
        chosen = torch.float16
    if chosen == torch.float16 and fp16_fallback:
        chosen = getattr(torch, fp16_fallback)
    return chosen


def git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


TRACKED_PACKAGES = ["mlx", "mlx-lm", "torch", "transformers", "accelerate", "datasets", "huggingface-hub",
                    "sentence-transformers", "keybert", "pandas", "numpy", "pyarrow"]


def package_versions() -> dict:
    out = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def device_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor(), "device": str(pick_device())}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


class RunLog:
    """Context manager that creates results/<script>_<timestamp>/ and records the config,
    git hash, package versions, device and wall time in run_info.json.

        with RunLog("inspect_data", cfg) as run:
            run.save_json("stats.json", stats)
    """

    def __init__(self, script: str, cfg: dict, results_dir: str | Path | None = None):
        base = Path(results_dir or PROJECT_ROOT / cfg["paths"]["results_dir"])
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = base / f"{script}_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.script, self.cfg, self.extra = script, cfg, {}

    def __enter__(self):
        self.t0 = time.time()
        with open(self.dir / "config.yaml", "w") as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False)
        print(f"[run log] {self.dir}")
        return self

    def save_json(self, name: str, obj) -> Path:
        path = self.dir / name
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, default=str)
        return path

    def __exit__(self, exc_type, exc, tb):
        info = {"script": self.script, "git_hash": git_hash(), "packages": package_versions(),
                "device": device_info(), "wall_time_s": round(time.time() - self.t0, 2),
                "status": "ok" if exc is None else f"error: {exc_type.__name__}: {exc}", **self.extra}
        self.save_json("run_info.json", info)
        return False
