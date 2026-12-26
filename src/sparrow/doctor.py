# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Environment, GPU, backend, dataset, and project health diagnostics (``sparrow doctor``)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Status = Literal["ok", "warn", "fail"]


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def _pkg_version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_doctor(project_path: Path | None = None, vllm_python: str | None = None) -> list[Check]:
    """Run fast, non-destructive environment checks (never loads model weights)."""
    from sparrow import __version__
    from sparrow.backends import vllm_available
    from sparrow.data import default_data_dir

    checks: list[Check] = []

    # 1. Python & SPARROW
    py_ok = sys.version_info >= (3, 12)
    checks.append(Check(
        "python",
        "ok" if py_ok else "fail",
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} ({sys.executable})",
    ))
    checks.append(Check("sparrow", "ok", f"v{__version__}"))

    # 2. Core packages
    core = ("torch", "transformers", "peft", "optuna", "pydantic", "safetensors", "datasets")
    missing = [p for p in core if _pkg_version(p) is None]
    if missing:
        checks.append(Check("core deps", "fail", f"missing: {', '.join(missing)}"))
    else:
        summary = ", ".join(f"{p} {_pkg_version(p)}" for p in ("torch", "transformers", "peft", "optuna"))
        checks.append(Check("core deps", "ok", summary))

    # 3. GPU / CUDA
    try:
        import torch

        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            parts = []
            for i in range(n):
                props = torch.cuda.get_device_properties(i)
                gb = props.total_memory / (1024 ** 3)
                parts.append(f"{props.name} ({gb:.0f} GB)")
            checks.append(Check("cuda", "ok", f"{n} GPU(s): {', '.join(parts)}"))
        else:
            checks.append(Check("cuda", "warn", "no CUDA GPU visible (CPU tests work; model runs require GPU)"))
    except (ImportError, RuntimeError, OSError) as exc:
        checks.append(Check("cuda", "fail", f"torch import/check failed: {exc}"))

    # 4. Optional vLLM backend
    ext_py = vllm_python or os.environ.get("SPARROW_VLLM_PYTHON")
    if ext_py:
        ok = vllm_available(ext_py)
        checks.append(Check(
            "vllm backend",
            "ok" if ok else "warn",
            f"subprocess python {'ready' if ok else 'not executable'}: {ext_py}",
        ))
    elif vllm_available():
        checks.append(Check("vllm backend", "ok", f"in-process vllm {_pkg_version('vllm') or 'installed'}"))
    else:
        checks.append(Check(
            "vllm backend",
            "warn",
            "not installed (optional; install `pip install 'sparrow[vllm]'` or set vllm_python for faster evals)",
        ))

    # 5. Optional lm-eval benchmarks
    has_lmeval = importlib.util.find_spec("lm_eval") is not None
    checks.append(Check(
        "lm-eval",
        "ok" if has_lmeval else "warn",
        f"v{_pkg_version('lm-eval') or 'installed'}" if has_lmeval else "not installed (optional; `pip install 'sparrow[bench]'`)",
    ))

    # 6. Datasets directory
    data_dir = default_data_dir()
    if data_dir.is_dir():
        has_ext = (data_dir / "extremes108" / "harmful").exists()
        checks.append(Check(
            "datasets",
            "ok" if has_ext else "warn",
            f"{data_dir.resolve()} ({'extremes108 ready' if has_ext else 'missing extremes108; run `sparrow fetch-data`'})",
        ))
    else:
        checks.append(Check("datasets", "warn", f"{data_dir} not found (run `sparrow fetch-data`)"))

    # 7. Disk space in current directory
    usage = shutil.disk_usage(Path.cwd())
    free_gb = usage.free / (1024 ** 3)
    checks.append(Check("disk space", "ok" if free_gb >= 20 else "warn", f"{free_gb:.1f} GB free at {Path.cwd()}"))

    # 8. Optional project validation
    if project_path is not None:
        from sparrow.config import load_project

        f = project_path / "sparrow.toml" if project_path.is_dir() else project_path
        if not f.is_file():
            checks.append(Check("project", "fail", f"no sparrow.toml at {project_path}"))
        else:
            try:
                proj = load_project(f)
                checks.append(Check(
                    "project",
                    "ok",
                    f"{proj.subject.id} ({proj.subject.path}), backend={proj.subject.backend}, {len(proj.corpora)} corpora",
                ))
            except (ValueError, OSError) as exc:
                checks.append(Check("project", "fail", f"invalid sparrow.toml: {exc}"))

    return checks
