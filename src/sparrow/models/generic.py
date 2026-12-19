# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The default adapter: finds layers, writers, streams and norms by module names (port of plato/heretic_plugin.py).

Covers dense pre-norm models (Qwen3, Llama), sandwich-norm models (Gemma 2-4 with `layer_scalar`, Muse Glimmer's
centered norm), MoE blocks with a gated shared expert (the shared expert's down projection is the "mlp" writer)
and Qwen4's hyper-connections (`attn_hyper_connection` / `mlp_hyper_connection` return (mixed, hyper_input,
injection_weights); the writer reaches stream s with weight injection_weights[..., s]). Multimodal wrappers
(Gemma4ForConditionalGeneration, MuseGlimmerForConditionalGeneration, Qwen4MoeForConditionalGeneration) are
handled by looking for the language model's layers first.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from sparrow.models.base import ModelAdapter, WriterKey

# Decoder-layer containers, most specific first (the multimodal wrappers also hold vision-encoder layers).
LAYER_PATHS = (
    "model.language_model.layers",
    "model.language_model.model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.text_model.layers",
    "model.layers",
    "model.decoder.layers",
    "transformer.h",
    "backbone.layers",
)
WRITER_PATHS = {
    "attn": ("self_attn.o_proj", "linear_attn.out_proj", "self_attn.out_proj", "attention.o_proj", "attn.o_proj",
             "mixer.out_proj"),
    "mlp": ("mlp.down_proj", "mlp.shared_expert.down_proj", "feed_forward.down_proj", "mlp.shared_experts.down_proj"),
}
HC_NAMES = {"attn": "attn_hyper_connection", "mlp": "mlp_hyper_connection"}


def get_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


class GenericAdapter(ModelAdapter):
    def find_layers(self) -> nn.ModuleList:
        for path in LAYER_PATHS:
            layers = get_path(self.model, path)
            if isinstance(layers, nn.ModuleList) and len(layers):
                return layers
        raise LookupError(f"no decoder layers found in {type(self.model).__name__}")

    def find_streams(self) -> int:
        return int(getattr(self.text_config, "hc_count", 1) or 1)

    def writer(self, key: WriterKey) -> nn.Module:
        L, kind = key
        layer = self._layers[L]
        for path in WRITER_PATHS[kind]:
            m = get_path(layer, path)
            if isinstance(m, nn.Module):
                return m
        raise LookupError(f"no {kind} writer in layer {L} ({type(layer).__name__})")

    def injection(self, L: int, kind: str) -> tuple[nn.Module, Any] | None:
        hc = getattr(self._layers[L], HC_NAMES[kind], None)
        return None if hc is None else (hc, lambda o: o[2])

    def shared_expert_gate(self, L: int) -> nn.Module | None:
        return getattr(getattr(self._layers[L], "mlp", None), "shared_expert_gate", None)

    def post_norm(self, L: int, kind: str) -> nn.Module | None:
        """Sandwich-norm layers (Gemma 2-4, Glimmer): the writer's output is normalized before the residual add.
        Pre-norm-only layers (Qwen, Llama) have a `post_attention_layernorm` that is the MLP's pre-norm: None."""
        layer = self._layers[L]
        if not hasattr(layer, "pre_feedforward_layernorm"):
            return None
        return getattr(layer, "post_attention_layernorm" if kind == "attn" else "post_feedforward_layernorm", None)
