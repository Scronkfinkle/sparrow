# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Provenance: the environment a run was made in, saved with every run."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("sparrow", "torch", "transformers", "peft", "optuna", "safetensors", "datasets", "numpy")


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_info(repo: Path = REPO) -> dict:
    """{"sha", "dirty"} of the repo (None values when git or the repo is unavailable)."""

    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no") if sha else None
    return {"sha": sha, "dirty": None if status is None else bool(status)}


def gpus() -> list[dict]:
    """Visible CUDA devices (name, memory GiB); empty without CUDA. Does not initialize CUDA if it is unavailable."""
    import torch

    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append({"index": i, "name": p.name, "memory_gib": round(p.total_memory / 2**30, 1)})
    return out


def provenance(extra: dict | None = None) -> dict:
    """Versions, platform, GPUs and git state, plus any extra fields."""
    import torch

    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {p: _version(p) for p in PACKAGES},
        "torch_cuda": torch.version.cuda,
        "gpus": gpus(),
        "git": git_info(),
    }
    if extra:
        rec.update(extra)
    return rec
