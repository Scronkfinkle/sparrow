# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""SPARROW: Selective Platonic Attention Ridge Rewrite Of Weights.

Closed-form, training-free refusal editing for chat and reasoning language models.

Quick programmatic usage::

    import sparrow

    proj = sparrow.load_project("runs/qwen4/sparrow.toml")
    pipe = sparrow.Pipeline(proj, sparrow.Store(proj.root))
    results = pipe.run()
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sparrow.autodetect import ModelProfile, inspect_model, render_project_toml
from sparrow.config import CorpusSpec, EvalSpec, JudgeSpec, ModelSpec, Project, RefineSpec, Stage1Spec, load_project
from sparrow.store import Store

__version__ = "0.2.0"


def init_project(
    directory: Path | str,
    *,
    model: str,
    data_dir: Path | str | None = None,
    backend: str = "hf",
    vllm_python: str | None = None,
    trials: int = 50,
    rounds: int = 1,
    force: bool = False,
) -> Project:
    """Create a zero-config SPARROW project directory for ``model`` and return its validated ``Project``."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    dst = root / "sparrow.toml"
    if dst.exists() and not force:
        raise FileExistsError(f"{dst} exists (pass force=True to overwrite)")
    text = render_project_toml(
        model,
        data_dir=str(Path(data_dir).expanduser().resolve()) if data_dir is not None else None,
        backend=backend,
        vllm_python=vllm_python,
        trials=trials,
        rounds=rounds,
    )
    dst.write_text(text, encoding="utf-8")
    project = load_project(dst)
    Store(project.root)
    return project


def open_pipeline(project_path: Path | str) -> Any:
    """Load a project folder or ``sparrow.toml`` and return a ready ``Pipeline``."""
    from sparrow.pipeline import Pipeline

    p = Path(project_path)
    toml_path = p / "sparrow.toml" if p.is_dir() else p
    project = load_project(toml_path)
    return Pipeline(project, Store(project.root))


__all__ = [
    "CorpusSpec",
    "EvalSpec",
    "JudgeSpec",
    "ModelProfile",
    "ModelSpec",
    "Project",
    "RefineSpec",
    "Stage1Spec",
    "Store",
    "__version__",
    "init_project",
    "inspect_model",
    "load_project",
    "open_pipeline",
    "render_project_toml",
]
