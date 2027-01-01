# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Adapter registry and `load_model(spec)`.

The adapter class is picked by the checkpoint's `model_type` (top-level, then the text config's), then by its
architecture names; GenericAdapter otherwise.
"""

from __future__ import annotations

import logging

import torch

from sparrow.models.base import ModelAdapter, ModelSpec
from sparrow.models.deepseek_v41 import MODEL_TYPES as DEEPSEEK_V41_TYPES
from sparrow.models.deepseek_v41 import DeepSeekV41Adapter
from sparrow.models.export import resolve_local
from sparrow.models.generic import GenericAdapter
from sparrow.models.hy41 import MODEL_TYPES as HY41_TYPES
from sparrow.models.hy41 import Hy41FlashAdapter, load_hy41_flash
from sparrow.models.nemochonk import MODEL_TYPES as NEMOCHONK_TYPES
from sparrow.models.nemochonk import NemoChonkAdapter

log = logging.getLogger(__name__)

_REGISTRY: dict[str, type[ModelAdapter]] = {}


def register(name: str, cls: type[ModelAdapter]) -> None:
    """Map a model_type or architecture name to an adapter class."""
    _REGISTRY[name] = cls


for _t in NEMOCHONK_TYPES:
    register(_t, NemoChonkAdapter)
for _t in DEEPSEEK_V41_TYPES:
    register(_t, DeepSeekV41Adapter)
for _t in HY41_TYPES:
    register(_t, Hy41FlashAdapter)


def adapter_class(config) -> type[ModelAdapter]:
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    names = [getattr(config, "model_type", None), getattr(text, "model_type", None),
             *(getattr(config, "architectures", None) or [])]
    for n in names:
        if n in _REGISTRY:
            return _REGISTRY[n]
    return GenericAdapter


def _dtype(name: str):
    return "auto" if name == "auto" else getattr(torch, name)


def load_tokenizer(path: str):
    """The checkpoint's tokenizer. A `tokenizer-compat/` folder (Qwen4: the top level needs remote code) wins;
    native Mistral `tekken.json` checkpoints use `MistralCommonBackend` when available."""
    from transformers import AutoTokenizer

    local = resolve_local(path)
    if local is not None and (local / "tokenizer-compat").is_dir():
        return AutoTokenizer.from_pretrained(local / "tokenizer-compat")
    if local is not None and (local / "tekken.json").is_file() and not (local / "tokenizer.json").is_file():
        try:
            from transformers import MistralCommonBackend

            return MistralCommonBackend.from_pretrained(path)
        except (ImportError, OSError, RuntimeError) as e:
            log.warning("MistralCommonBackend unavailable for %s (%s); falling back to AutoTokenizer", path, e)
    return AutoTokenizer.from_pretrained(path)


def _deepseek_v41_balanced_device_map(config) -> dict[str, int | str] | None:
    """Explicit balanced multi-GPU device_map for DeepSeek-V4.1 keeping the ~189 GiB Engram tables on CPU.

    `accelerate`'s generic `device_map="auto"` mis-accounts `_no_placement_params` inside `_no_split_modules`
    (`DeepseekV41DecoderLayer`), leaving GPU 0 mostly empty and overflowing GPU 1 on 2x B200 (356 GiB).
    Leaf-splitting the Engram layers puts `ple.ngram_embedding` on `"cpu"` while balancing all 40 layers
    evenly (~143 GiB/GPU on 2x B200, leaving ~35 GiB headroom per GPU).
    """
    if adapter_class(config) is not DeepSeekV41Adapter:
        return None
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return None
    n_gpu = torch.cuda.device_count()
    total_vram_gib = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu)) / (1024**3)
    if total_vram_gib >= 540.0:
        return None
    tc = config.get_text_config() if hasattr(config, "get_text_config") else config
    n_layers = int(getattr(tc, "num_hidden_layers", 40) or 40)
    engram_layers = {int(x) for x in (getattr(tc, "engram_layer_ids", None) or (1, 14))}
    dm: dict[str, int | str] = {
        "model.vision_tower": "cpu",
        "model.multi_modal_projector": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.ngram_hasher": "cpu",
        "model.language_model.norm": n_gpu - 1,
        "lm_head": n_gpu - 1,
    }
    for L in range(n_layers):
        gpu = min(n_gpu - 1, (L * n_gpu) // n_layers)
        if L in engram_layers:
            for sub in (
                "self_attn",
                "mlp",
                "input_layernorm",
                "post_attention_layernorm",
                "attn_hc",
                "ffn_hc",
                "ple.q_weight",
                "ple.k_weight",
                "ple.kv_proj",
            ):
                dm[f"model.language_model.layers.{L}.{sub}"] = gpu
            dm[f"model.language_model.layers.{L}.ple.ngram_embedding"] = "cpu"
        else:
            dm[f"model.language_model.layers.{L}"] = gpu
    return dm


def load_hf_model(spec: ModelSpec):
    """AutoModelForCausalLM, or AutoModelForImageTextToText for multimodal-only configs (Muse Glimmer, Hy4.1-flash)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(spec.path)
    if getattr(config, "model_type", None) in HY41_TYPES and resolve_local(spec.path) is not None:
        return load_hy41_flash(spec)
    dm = spec.device_map
    if dm == "auto":
        bal = _deepseek_v41_balanced_device_map(config)
        if bal is not None:
            log.info("using balanced %d-GPU device_map with CPU-resident Engram for DeepSeek-V4.1",
                     torch.cuda.device_count())
            dm = bal
    kw = {"dtype": _dtype(spec.dtype), "device_map": dm}
    try:
        model = AutoModelForCausalLM.from_pretrained(spec.path, config=config, **kw)
    except ValueError as e:
        if "Unrecognized configuration class" not in str(e):
            raise
        model = AutoModelForImageTextToText.from_pretrained(spec.path, config=config, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_model(spec: ModelSpec) -> ModelAdapter:
    """Load the model and tokenizer of spec and wrap them in the registered adapter."""
    model = load_hf_model(spec)
    tok = load_tokenizer(spec.path)
    cls = adapter_class(model.config)
    log.info("loaded %s (%s) with %s", spec.id, type(model).__name__, cls.__name__)
    return cls(spec, model, tok)

