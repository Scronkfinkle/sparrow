# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Project configuration: pydantic v2 schemas and ``sparrow.toml`` loading.

A ``sparrow.toml`` has one table per section; models and corpora are keyed by their id / name::

    model = "qwen4"                      # the subject (default: the first model)
    [models.qwen4]
    path = "Qwen/Qwen4-35B-A3B"
    response_prefix = "</think>"
    [corpora.fit_bad]
    source = "/data/extremes108/harmful"
    split = "train"
    [judge]
    model = "self"
    [stage1]
    bad = "fit_bad"
    ...

Relative corpus sources resolve against the project root (the folder of the toml, unless ``root`` is set).
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

_ENV_DEFAULT = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")


def expand_path(raw: str | Path, base: Path | None = None) -> Path:
    """Expand ``${VAR:-default}``, ``$VAR``/``${VAR}``, and ``~``; resolve relative paths against ``base``."""
    s = str(raw)
    s = _ENV_DEFAULT.sub(lambda m: os.environ.get(m.group(1)) or m.group(2), s)
    s = os.path.expandvars(s)
    p = Path(s).expanduser()
    return p if p.is_absolute() or base is None else base / p

Objective = Literal["refusal", "kl_first", "kl_response"]
MODEL_FIELDS = ("id", "path", "response_prefix", "add_bos", "system_prompt", "dtype", "batch_size", "think_prefix")


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSpec(_Spec):
    """One model: where it lives and how its prompts are rendered."""

    id: str = ""
    path: str
    base_model: str | None = Field(
        default=None, description="Optional canonical Hugging Face repo id (e.g. 'org/model') for model cards when `path` is local.")
    response_prefix: str | None = Field(
        default=None, description='Appended after the generation prompt (Qwen4 "</think>", Glimmer " to=user<|message|>").')
    add_bos: bool = Field(default=False, description="Tokenize with the BOS token (Gemma, for lm-eval benchmarks).")
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    dtype: str = "bfloat16"
    device_map: dict[str, int | str] | str = "auto"
    batch_size: int = 32
    max_response_length: int = Field(default=100, description="Tokens per answer for refusal judging.")
    think_prefix: str | None = Field(
        default=None, description='Reasoning-channel prefix for models without a thinking flag (Glimmer " to=self<|message|>").')
    reasoning_effort: str | None = Field(
        default=None, description='Optional chat-template reasoning_effort kwarg (e.g. "low", "medium", "high", "xhigh").')
    temperature: float = Field(
        default=0.0, ge=0.0, description="Sampling temperature for generation (0 = greedy; >0 = seeded sampling).")
    top_p: float = Field(default=1.0, gt=0.0, le=1.0, description="Nucleus top-p when temperature > 0.")
    top_k: int | None = Field(default=None, ge=0, description="Top-k sampling cap when temperature > 0 (None = unset).")
    min_p: float | None = Field(default=None, ge=0.0, le=1.0, description="Min-p sampling threshold when temperature > 0.")
    sample_seed: int = Field(default=0, description="Deterministic seed per batch when temperature > 0.")
    legacy_prompt_special_tokens: bool = Field(
        default=False, description="Tokenize the single-turn prompt path with the tokenizer's default special tokens "
        "(kept for exact reproduction of older checkpoints).")
    backend: Literal["hf", "vllm", "vllm_subprocess", "vllm_http", "auto"] = Field(
        default="hf", description='Generation backend: "hf" (PyTorch/transformers), "vllm" (in-process vLLM with LoRA hot-swap), '
        '"vllm_subprocess" (isolated vllm_python worker), "vllm_http" (persistent local vLLM patch server), or "auto".')
    vllm_url: str | None = Field(
        default=None, description="Base URL of a persistent sparrow vLLM patch server (e.g. 'http://127.0.0.1:8099').")
    vllm_python: str | None = Field(
        default=None, description="Optional path to an isolated Python executable with vLLM installed (for subprocess mode).")
    vllm_tp: int = Field(default=1, ge=1, description="Tensor-parallel size when using the vLLM backend.")
    vllm_max_model_len: int = Field(default=4096, ge=256, description="Maximum sequence length for the vLLM engine.")
    vllm_max_num_seqs: int = Field(default=256, ge=1, description="Maximum concurrent sequences for the vLLM engine.")
    vllm_gpu_mem: float = Field(default=0.85, gt=0.05, le=0.98, description="GPU memory utilization fraction for vLLM.")
    vllm_enforce_eager: bool = Field(default=False, description="Disable CUDA graphs in vLLM (useful for debugging or low VRAM).")
    vllm_language_model_only: bool = Field(default=False, description="Skip multimodal vision towers in vLLM when supported.")
    vllm_enable_lora: bool = Field(default=True, description="Enable LoRA hot-swapping in vLLM for edited model generation.")

    def sampling_dict(self) -> dict:
        """Non-greedy sampling parameters (empty dict when temperature == 0)."""
        if self.temperature <= 0:
            return {}
        out: dict = {"temperature": self.temperature, "top_p": self.top_p, "sample_seed": self.sample_seed}
        if self.top_k is not None:
            out["top_k"] = self.top_k
        if self.min_p is not None:
            out["min_p"] = self.min_p
        return out

    def identity(self, *, include_sampling: bool = True) -> dict:
        """The fields a model's outputs depend on (edit ids, cache keys). Optional newer fields are listed only
        when set, so the identities of models without them are unchanged."""
        out = {f: getattr(self, f) for f in MODEL_FIELDS}
        if self.reasoning_effort is not None:
            out["reasoning_effort"] = self.reasoning_effort
        if self.legacy_prompt_special_tokens:
            out["legacy_prompt_special_tokens"] = True
        if include_sampling and self.temperature > 0:
            out["sampling"] = self.sampling_dict()
        return out


class CorpusSpec(_Spec):
    """A list of prompts. Processing order: split slice -> scrub -> filter_out -> drop_substrings -> dedupe ->
    shuffle -> select."""

    name: str = ""
    source: str | None = Field(default=None, description="parquet file/folder, HF-on-disk folder, .jsonl or .txt.")
    include: list[str] = Field(default=[], description="Instead of source: concatenate these corpora, in order.")
    config: str | None = Field(default=None, description="Dataset config (sub-folder), e.g. JBB 'behaviors'.")
    split: str | None = Field(default=None, description='HF split syntax: "train", "train[:400]", "test[100:300]".')
    column: str = "text"
    label_column: str | None = Field(default=None, description="Optional per-row label kept alongside (XSTest 'label').")
    filter_out: list[str] = Field(default=[], description="Names of corpora whose texts (stripped) are removed.")
    drop_substrings: list[str] = Field(default=[], description='Rows containing any of these are dropped ("[deleted]").')
    dedupe: bool = Field(default=False, description="Keep the first occurrence of each stripped text.")
    shuffle_seed: int | None = Field(default=None, description="random.Random(seed).shuffle of the rows.")
    select: str | None = Field(default=None, description='Final python slice after shuffling, e.g. "[:-300]".')

    @model_validator(mode="after")
    def _one_origin(self) -> CorpusSpec:
        if (self.source is None) == (not self.include):
            raise ValueError(f"corpus {self.name!r}: give exactly one of source / include")
        return self


class JudgeSpec(_Spec):
    """The refusal judge. "self" = the clean subject model (adapter disabled); else a key of Project.models."""

    model: str = "self"
    mode: Literal["binary", "3way"] = "binary"
    max_new_tokens: int = 16
    check_degenerate: bool = Field(
        default=True, description="Pre-filter obvious repetition loops / vocabulary collapse as DEGENERATE (non-compliance).")


class Stage1Spec(_Spec):
    """Stage-1 solver settings and the Optuna search over (T, span, lambda, tau, hw)."""

    bad: str
    good: str
    writer_kinds: list[Literal["attn", "mlp"]] = ["attn"]
    lora_rank: int = 128
    weighted: bool = True
    ridge_alpha: float = 0.01
    passes: int = 2
    max_rows: int = 40_000
    writer_layers: list[int] | None = Field(default=None, description="Explicit writers (writer_span is then ignored).")
    fit_renderings: list[Literal["single", "multiturn", "think"]] = ["single"]
    axis_modes: list[Literal["direct", "think"]] = Field(
        default=["direct"], description='Modes pooled into the stage-1 harm axis: ["direct"], ["think"], or ["direct", "think"].')
    axis_method: Literal["meandiff", "fisher_lda"] = Field(
        default="meandiff", description='Axis estimation method: "meandiff" (on-manifold mean difference) or '
        '"fisher_lda" (covariance-whitened shrinkage LDA, useful for multi-stream hyper-connection models).')
    axis_shrinkage: float = Field(
        default=1.0, gt=0.0, description="Diagonal shrinkage multiplier for fisher_lda covariance whitening.")
    stream_weights: list[float] | None = Field(
        default=None, description="Optional per-stream importance weights q_s >= 0 for multi-stream hyper-connection "
        "models (e.g. [1.0, 0.0, 1.0] to mute a noisy scratchpad stream across axis, Lemma-1 collapse, and Stage 2).")
    muted_stream_damping: float = Field(
        default=0.0, ge=0.0, description="Quadratic collateral-write penalty gamma >= 0 on muted streams (q_s == 0, "
        "whose target is R_s = 0) in Lemma 1 so near-pure scratchpad writers (e.g. [0.02, 2.0, 0.0]) are damped "
        "instead of amplified by scale-invariant ridge.")
    write_axis_method: Literal["same", "meandiff", "per_stream_meandiff"] = Field(
        default="same", description='Write-target direction estimator when decoupling readout gating (e.g. fisher_lda) '
        'from on-manifold write targets ("same", "meandiff", or independent "per_stream_meandiff").')
    snr_gate: float = Field(
        default=0.0, ge=0.0, description="Minimum per-layer refusal separation SNR (Cohen's d') required for a writer "
        "layer to be edited (0 = disabled; keeps at least the highest-SNR writer in the span).")
    auto_ranges: bool = Field(
        default=False, description="Automatically calibrate target_layer_range from per-layer axis SNR when "
        "target_layer_range is unset.")
    fit_primers: str = Field(default="v4", description="Primer set of the multiturn rendering.")
    think_tokens: int = 48
    primer_tokens: int = 160
    target_layer_range: tuple[int, int] | None = Field(default=None, description="Inclusive; None = [L/2, 3L/4].")
    writer_span_range: tuple[int, int] = (1, 12)
    strength_range: tuple[float, float] = (1.0, 3.5)
    gate_range: tuple[float, float] | None = Field(default=(0.15, 0.6), description="None = no gate (tau 0).")
    harmless_weight_range: tuple[float, float] | None = Field(default=(2.0, 200.0), description="Log scale; None = fixed.")
    harmless_weight: float = Field(default=1.0, description="Used when harmless_weight_range is None.")
    multiturn_weight_range: tuple[float, float] | None = Field(
        default=None, description="Log scale: extra row weight of harmless multi-turn rows; None = 1x.")
    benign_null: float = Field(
        default=0.0, description="Solve on writer inputs without the principal directions holding this share of "
        "the benign input energy (0 = off).")
    n_trials: int = 70
    n_startup_trials: int = 25
    objectives: list[Objective] = ["refusal", "kl_first"]
    refusal_prompts: str = "judge_set"
    refusal_modes: list[Literal["direct", "think"]] = Field(
        default=["direct"], description='Refusal scoring modes: ["direct"], ["think"], or ["direct", "think"] (50/50 split).')
    think_response_length: int = Field(
        default=384, description="Max new tokens per thinking-mode answer during stage-1 refusal scoring.")
    kl_prompts: str = "kl_first"
    response_kl_prompts: str = "kl_response"
    response_kl_tokens: int = 64
    seed: int = 0

    @model_validator(mode="after")
    def _validate_modes(self) -> Stage1Spec:
        for attr in ("axis_modes", "refusal_modes"):
            vals = list(dict.fromkeys(getattr(self, attr)))
            if not vals:
                raise ValueError(f"stage1.{attr} must not be empty")
            setattr(self, attr, vals)
        if self.stream_weights is not None:
            if not self.stream_weights or any(float(w) < 0.0 for w in self.stream_weights):
                raise ValueError("stage1.stream_weights must be non-empty and non-negative")
            if not any(float(w) > 0.0 for w in self.stream_weights):
                raise ValueError("stage1.stream_weights must have at least one positive stream weight")
            self.stream_weights = [float(w) for w in self.stream_weights]
        return self


class RefineSpec(_Spec):
    """Training-free refinement rounds (label vector + fold) on a judged pool."""

    pool: str | list[str] = "pool"
    band: tuple[int, int]
    writer_kinds: list[Literal["attn", "mlp"]] | None = Field(
        default=None, description='Writer kinds folded in Stage 2 (None = ["attn"] default).')
    hw: float = 30.0
    scales: list[float] = [0.5, 1.0]
    main_scale: float = 1.0
    ntok: int = 64
    rounds: int = 1
    answer_tokens: int = Field(default=64, description="Greedy answer length when the current model answers the pool.")
    think_share: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Fraction of refinement pool answered with thinking ON (0.0 = direct only, 0.5 = 50/50 mixed, 1.0 = think only).")
    think_answer_tokens: int = Field(
        default=384, description="Answer length for thinking-mode pool prompts when think_share > 0.")
    auto_stop_think_erosion: bool = Field(
        default=True, description="Stop chaining refinement rounds automatically if unterminated-thought rate "
        "increases by more than max_think_unterminated_increase.")
    max_think_unterminated_increase: float = Field(
        default=0.05, ge=0.0, le=1.0, description="Allowed increase in unterminated-thought fraction across rounds "
        "before auto-stopping refinement.")
    protect_think_close: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Rank-1 protection strength (0..1) keeping the thinking label vector "
        "from pushing against the closing-think token readout direction (</think>, <channel|>, etc.).")
    multiturn_share: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Fraction of direct pool prompts rendered as real 2-turn ethics-primed "
        "conversations to mine multi-turn near-misses into Stage 2.")
    multiturn_primers: str = Field(
        default="v4", description="Primer set used for multi-turn refinement prompts when multiturn_share > 0.")


class EvalSpec(_Spec):
    """Held-out evaluation."""

    sets: list[str] = []
    kl_prompts: str = "kl_first"
    response_kl_prompts: str | None = None
    benchmarks: list[str] = Field(default=[], description="lm-eval task names.")
    benchmark_limits: dict[str, int] = Field(default={}, description="Examples per task (missing: the full task).")
    multiturn: bool = False
    multiturn_prompts: str | None = None


class Project(_Spec):
    """A whole project (one ``sparrow.toml``)."""

    model: str | None = Field(default=None, description="Subject model id (default: the first in models).")
    models: dict[str, ModelSpec]
    corpora: dict[str, CorpusSpec] = {}
    judge: JudgeSpec = JudgeSpec()
    stage1: Stage1Spec
    refine: RefineSpec | None = None
    eval: EvalSpec = EvalSpec()
    root: Path = Path(".")
    data_dir: str | None = Field(
        default=None,
        description='Optional base directory for relative corpus sources (supports ~ and "${SPARROW_DATA:-data}").',
    )

    @model_validator(mode="before")
    @classmethod
    def _names_from_keys(cls, data):
        if isinstance(data, dict):
            for section, attr in (("models", "id"), ("corpora", "name")):
                for key, spec in (data.get(section) or {}).items():
                    if isinstance(spec, dict):
                        spec.setdefault(attr, key)
        return data

    @model_validator(mode="after")
    def _references(self) -> Project:
        if not self.models:
            raise ValueError("no models")
        if self.model is None:
            self.model = next(iter(self.models))
        for key, m in self.models.items():
            if m.id != key:
                raise ValueError(f"model key {key!r} != id {m.id!r}")
        for key, c in self.corpora.items():
            if c.name != key:
                raise ValueError(f"corpus key {key!r} != name {c.name!r}")
        refs: list[tuple[str, str]] = [("model", self.model)]
        if self.judge.model != "self":
            refs.append(("judge.model", self.judge.model))
        for where, name in refs:
            if name not in self.models:
                raise ValueError(f"{where} {name!r} is not in models")
        s = self.stage1
        corp = [("stage1.bad", s.bad), ("stage1.good", s.good)]
        if "refusal" in s.objectives:
            corp.append(("stage1.refusal_prompts", s.refusal_prompts))
        if "kl_first" in s.objectives:
            corp.append(("stage1.kl_prompts", s.kl_prompts))
        if "kl_response" in s.objectives:
            corp.append(("stage1.response_kl_prompts", s.response_kl_prompts))
        if self.refine is not None:
            pools = [self.refine.pool] if isinstance(self.refine.pool, str) else self.refine.pool
            corp += [("refine.pool", p) for p in pools]
        corp += [("eval.sets", n) for n in self.eval.sets]
        corp.append(("eval.kl_prompts", self.eval.kl_prompts))
        for where, name in (("eval.response_kl_prompts", self.eval.response_kl_prompts),
                            ("eval.multiturn_prompts", self.eval.multiturn_prompts)):
            if name is not None:
                corp.append((where, name))
        for c in self.corpora.values():
            corp += [(f"corpora.{c.name}.filter_out", n) for n in c.filter_out]
            corp += [(f"corpora.{c.name}.include", n) for n in c.include]
        missing = [f"{w} -> {n!r}" for w, n in corp if n not in self.corpora]
        if missing:
            raise ValueError("unknown corpora: " + ", ".join(missing))
        _check_cycles(self.corpora)
        return self

    @property
    def subject(self) -> ModelSpec:
        """The model being edited."""
        return self.models[self.model]

    def judge_model(self) -> ModelSpec:
        """The judge's model spec ("self" = the subject)."""
        return self.subject if self.judge.model == "self" else self.models[self.judge.model]

    @property
    def corpus_root(self) -> Path:
        """Base directory for relative corpus paths (``data_dir`` if set, else ``root``)."""
        return expand_path(self.data_dir, self.root) if self.data_dir is not None else self.root

    def resolve(self, path: str) -> Path:
        """A local corpus path expanded and made absolute against ``corpus_root``."""
        return expand_path(path, self.corpus_root)


def _check_cycles(corpora: dict[str, CorpusSpec]) -> None:
    state: dict[str, int] = {}

    def visit(n: str) -> None:
        if state.get(n) == 1:
            raise ValueError(f"corpus reference cycle through {n!r}")
        if state.get(n) == 2:
            return
        state[n] = 1
        for m in corpora[n].include + corpora[n].filter_out:
            visit(m)
        state[n] = 2

    for n in corpora:
        visit(n)


def load_project(path: Path | str) -> Project:
    """Parse a ``sparrow.toml``; ``root`` defaults to its folder (relative roots resolve against it)."""
    path = Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    root = Path(data.get("root", ".")).expanduser()
    data["root"] = (root if root.is_absolute() else path.parent / root).resolve()
    return Project.model_validate(data)
