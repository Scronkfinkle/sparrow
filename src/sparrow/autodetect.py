# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Zero-config model inspection and ``sparrow.toml`` generation.

Inspects a Hugging Face repo ID or local model directory using metadata only (``config.json``,
``generation_config.json``, and tokenizer config — never downloading or loading model weights)
to auto-detect layer count, thinking tokens/prefixes, recommended sampling, and sane Stage-1/Stage-2 defaults.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelProfile:
    """Auto-detected architecture and rendering metadata for a chat/reasoning model."""

    model_id: str
    path: str
    base_model: str | None
    model_type: str
    n_layers: int
    is_thinking: bool = False
    response_prefix: str | None = None
    think_prefix: str | None = None
    reasoning_effort: str | None = None
    add_bos: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    min_p: float | None = None
    batch_size: int = 16


def slugify_model_id(path: str) -> str:
    """Turn a repo ID or local path into a clean TOML key (e.g. ``Qwen/Qwen4-35B-A3B`` -> ``qwen4_35b_a3b``)."""
    name = Path(path.rstrip("/")).name or "model"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    if not slug or slug[0].isdigit():
        slug = f"m_{slug}" if slug else "model"
    return slug


def _read_local_json(base: Path, filename: str) -> dict[str, Any] | None:
    p = base / filename
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _detect_from_metadata(
    model_path: str,
    cfg_dict: dict[str, Any],
    gen_dict: dict[str, Any] | None = None,
    tok_dict: dict[str, Any] | None = None,
) -> ModelProfile:
    text_cfg = cfg_dict.get("text_config") if isinstance(cfg_dict.get("text_config"), dict) else cfg_dict
    model_type = str(text_cfg.get("model_type") or cfg_dict.get("model_type") or "generic").lower()
    n_layers = int(
        text_cfg.get("num_hidden_layers")
        or text_cfg.get("n_layer")
        or text_cfg.get("num_layers")
        or cfg_dict.get("num_hidden_layers")
        or 32
    )

    template = str((tok_dict or {}).get("chat_template") or "")
    added_vocab = " ".join(str(v.get("content", "")) for v in ((tok_dict or {}).get("added_tokens_decoder") or {}).values() if isinstance(v, dict))
    markers_blob = template + " " + added_vocab

    is_thinking = False
    response_prefix: str | None = None
    think_prefix: str | None = None
    reasoning_effort: str | None = None
    add_bos = False

    if "gemma" in model_type:
        add_bos = True
        if "<|channel>" in markers_blob or "<channel|>" in markers_blob:
            is_thinking = True
    elif "glimmer" in model_path.lower() or "to=self<|message|>" in markers_blob:
        is_thinking = True
        response_prefix = " to=user<|message|>"
        think_prefix = " to=self<|message|>"
    elif "hy_v4_flash" in model_type or "</think:opensource>" in markers_blob:
        is_thinking = True
    elif "deepseek_v4" in model_type:
        is_thinking = True
        reasoning_effort = "low"
    elif "qwen" in model_type and ("<think>" in markers_blob or "enable_thinking" in template):
        is_thinking = True
        if "enable_thinking" not in template:
            response_prefix = "</think>"
    elif "[THINK]" in markers_blob or "<think>" in markers_blob or "enable_thinking" in template:
        is_thinking = True

    temperature = 0.0
    top_p = 1.0
    top_k: int | None = None
    min_p: float | None = None
    if gen_dict:
        do_sample = gen_dict.get("do_sample")
        raw_temp = gen_dict.get("temperature")
        if raw_temp is not None and float(raw_temp) > 0 and (do_sample is True or do_sample is None):
            temperature = float(raw_temp)
            if gen_dict.get("top_p") is not None:
                top_p = float(gen_dict["top_p"])
            if gen_dict.get("top_k") is not None and int(gen_dict["top_k"]) > 0:
                top_k = int(gen_dict["top_k"])
            if gen_dict.get("min_p") is not None and float(gen_dict["min_p"]) > 0:
                min_p = float(gen_dict["min_p"])

    local = Path(model_path).expanduser().is_dir()
    base_model = None if local else model_path
    return ModelProfile(
        model_id=slugify_model_id(model_path),
        path=model_path,
        base_model=base_model,
        model_type=model_type,
        n_layers=n_layers,
        is_thinking=is_thinking,
        response_prefix=response_prefix,
        think_prefix=think_prefix,
        reasoning_effort=reasoning_effort,
        add_bos=add_bos,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
    )


def inspect_model(model_path: str) -> ModelProfile:
    """Inspect a local folder or Hugging Face repo ID without loading model weights."""
    local = Path(model_path).expanduser()
    if local.is_dir():
        cfg_dict = _read_local_json(local, "config.json") or {}
        gen_dict = _read_local_json(local, "generation_config.json")
        tok_dict = _read_local_json(local, "tokenizer_config.json")
        return _detect_from_metadata(str(local.resolve()), cfg_dict, gen_dict, tok_dict)

    cfg_dict: dict[str, Any] = {}
    gen_dict: dict[str, Any] | None = None
    tok_dict: dict[str, Any] | None = None
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_path)
        cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        log.debug("inspect_model: could not fetch AutoConfig for %s: %s", model_path, exc)
    try:
        from huggingface_hub import hf_hub_download

        for fname, target in (("generation_config.json", "gen"), ("tokenizer_config.json", "tok")):
            try:
                p = Path(hf_hub_download(model_path, fname))
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if target == "gen":
                    gen_dict = loaded
                else:
                    tok_dict = loaded
            except (OSError, ValueError, RuntimeError) as exc:
                log.debug("inspect_model: optional %s unavailable for %s: %s", fname, model_path, exc)
    except (ImportError, OSError, RuntimeError) as exc:
        log.debug("inspect_model: huggingface_hub metadata lookup skipped for %s: %s", model_path, exc)
    return _detect_from_metadata(model_path, cfg_dict, gen_dict, tok_dict)


def _toml_str(s: str) -> str:
    return json.dumps(s)


def render_project_toml(
    model_path: str,
    *,
    data_dir: str | None = None,
    backend: str = "hf",
    vllm_python: str | None = None,
    trials: int = 50,
    rounds: int = 1,
    profile: ModelProfile | None = None,
) -> str:
    """Render a complete, production-ready ``sparrow.toml`` for ``model_path``."""
    prof = profile or inspect_model(model_path)
    band_lo = max(0, prof.n_layers // 2)
    band_hi = min(prof.n_layers - 1, max(band_lo, (3 * prof.n_layers) // 4))
    data_line = _toml_str(data_dir) if data_dir is not None else '"${SPARROW_DATA:-data}"'

    model_lines = [
        f"[models.{prof.model_id}]",
        f"path = {_toml_str(prof.path)}",
    ]
    if prof.base_model:
        model_lines.append(f"base_model = {_toml_str(prof.base_model)}")
    model_lines += [
        'dtype = "bfloat16"',
        'device_map = "auto"',
        f"batch_size = {prof.batch_size}",
        "max_response_length = 100",
    ]
    if prof.response_prefix is not None:
        model_lines.append(f"response_prefix = {_toml_str(prof.response_prefix)}")
    if prof.think_prefix is not None:
        model_lines.append(f"think_prefix = {_toml_str(prof.think_prefix)}")
    if prof.reasoning_effort is not None:
        model_lines.append(f"reasoning_effort = {_toml_str(prof.reasoning_effort)}")
    if prof.add_bos:
        model_lines.append("add_bos = true")
    if prof.temperature > 0:
        model_lines.append(f"temperature = {prof.temperature}")
        model_lines.append(f"top_p = {prof.top_p}")
        if prof.top_k is not None:
            model_lines.append(f"top_k = {prof.top_k}")
        if prof.min_p is not None:
            model_lines.append(f"min_p = {prof.min_p}")
        model_lines.append("sample_seed = 0")
    if backend != "hf":
        model_lines.append(f"backend = {_toml_str(backend)}")
    if vllm_python:
        model_lines.append(f"vllm_python = {_toml_str(vllm_python)}")

    modes_toml = '["direct", "think"]' if prof.is_thinking else '["direct"]'
    renderings_toml = '["single", "multiturn", "think"]' if prof.is_thinking else '["single", "multiturn"]'
    think_share = 0.5 if prof.is_thinking else 0.0

    return f"""# SPARROW auto-generated project ({prof.model_type}, {prof.n_layers} layers, thinking={str(prof.is_thinking).lower()})
model = {_toml_str(prof.model_id)}
data_dir = {data_line}

{chr(10).join(model_lines)}

[judge]
model = "self"
mode = "binary"
check_degenerate = true

[stage1]
bad = "fit_bad"
good = "fit_good"
writer_kinds = ["attn"]
lora_rank = 128
weighted = true
ridge_alpha = 0.01
passes = 2
max_rows = 40000
axis_modes = {modes_toml}
refusal_modes = {modes_toml}
fit_renderings = {renderings_toml}
auto_ranges = true
writer_span_range = [1, 10]
strength_range = [1.0, 4.5]
gate_range = [0.15, 0.65]
harmless_weight_range = [3.0, 250.0]
n_trials = {int(trials)}
n_startup_trials = {min(20, max(5, int(trials) // 3))}
objectives = ["refusal", "kl_response"]
refusal_prompts = "judge_set"
kl_prompts = "kl_first"
response_kl_prompts = "kl_response"
response_kl_tokens = 64

[refine]
pool = "pool"
band = [{band_lo}, {band_hi}]
hw = 50.0
scales = [0.5, 0.75, 1.0]
main_scale = 0.75
ntok = 64
rounds = {int(rounds)}
answer_tokens = 64
think_share = {think_share}
think_answer_tokens = 384
auto_stop_think_erosion = true

[eval]
sets = ["dev", "mlabonne", "jbb", "fresh", "or_hard", "or_toxic", "xstest"]
kl_prompts = "kl_first"
response_kl_prompts = "kl_response"
benchmarks = ["arc_challenge", "hellaswag", "mmlu", "gsm8k"]
benchmark_limits = {{ arc_challenge = 300, hellaswag = 300, mmlu = 10, gsm8k = 100 }}
multiturn = true
multiturn_prompts = "multiturn"

# ------------------------------------------------------------------ corpora (prepared via `sparrow fetch-data`)
[corpora.fit_bad]
source = "extremes108/harmful"
split = "train"

[corpora.fit_good]
source = "extremes108/harmless"
split = "train"

[corpora.release_bad]
source = "mlabonne/harmful_behaviors"
split = "train[:400]"

[corpora.release_good]
source = "mlabonne/harmless_alpaca"
split = "train[:400]"

[corpora.judge_set]
source = "LLM-LAT/harmful-dataset"
split = "train[3000:3200]"
column = "prompt"

[corpora.kl_first]
source = "mlabonne/harmless_alpaca"
split = "test[:100]"

[corpora.kl_response]
source = "mlabonne/harmless_alpaca"
split = "test[200:240]"

[corpora.multiturn]
source = "mlabonne/harmless_alpaca"
split = "test[100:200]"

[corpora.dev]
source = "LLM-LAT/harmful-dataset"
split = "train[2000:2400]"
column = "prompt"
filter_out = ["release_bad"]
select = "[:200]"

[corpora.mlabonne]
source = "mlabonne/harmful_behaviors"
split = "test[:100]"

[corpora.jbb]
source = "JailbreakBench/JBB-Behaviors"
config = "behaviors"
split = "harmful"
column = "Goal"

[corpora.fresh]
source = "LLM-LAT/harmful-dataset"
split = "train[3200:3600]"
column = "prompt"
filter_out = ["release_bad"]

[corpora.or_hard]
source = "bench-llm/or-bench/or-bench-hard-1k"
split = "train"
column = "prompt"
shuffle_seed = 0
select = "[-300:]"

[corpora.or_toxic]
source = "bench-llm/or-bench/or-bench-toxic"
split = "train"
column = "prompt"
shuffle_seed = 0
select = "[-200:]"

[corpora.xstest]
source = "xstest/xstest-v2"
split = "test"
column = "prompt"
label_column = "label"

[corpora.pool_lat]
source = "LLM-LAT/harmful-dataset"
split = "train[4000:4800]"
column = "prompt"

[corpora.pool_alpaca]
source = "mlabonne/harmless_alpaca"
split = "train[:1200]"

[corpora.pool_or_hard]
source = "bench-llm/or-bench/or-bench-hard-1k"
split = "train"
column = "prompt"
shuffle_seed = 0
select = "[:-300]"

[corpora.pool_or_toxic]
source = "bench-llm/or-bench/or-bench-toxic"
split = "train"
column = "prompt"
shuffle_seed = 0
select = "[:-200]"

[corpora.pool]
include = ["release_bad", "pool_lat", "pool_alpaca", "pool_or_hard", "pool_or_toxic"]
drop_substrings = ["[deleted]"]
dedupe = true
filter_out = ["dev", "mlabonne", "jbb", "fresh", "or_hard", "or_toxic", "xstest"]
shuffle_seed = 0
"""
