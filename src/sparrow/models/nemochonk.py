# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Adapter for Mistral 5 NemoChonk (huggingface/transformers#52217: Mistral5NemochonkForConditionalGeneration).

Architecture summary (verified against Nano-95B-A7B-Preview):
- 40 hybrid decoder layers (`model.language_model.layers`): 32 GDP linear-attention layers (`self_attn.out_proj`,
  BF16) and 8 DSA indexed-attention layers (`self_attn.o_proj`, MXFP8).
- Mixed FFNs: 28 latent MoE layers (`mlp.fc2_latent_proj`, BF16; routed experts MXFP4; shared expert MXFP8),
  4 dense layers (`mlp.down_proj`, MXFP8), and 8 attention-only layers (`mlp = None`).
- Static hyper-connections with S = `hc_mult` (= 3) streams: each layer outputs `[b, s, 3, H]`, and `attn_hc` /
  `ffn_hc` return `(post, comb, collapsed)` where `post` (`hc_post`, shape `[3]`) is the static per-stream write
  weight and `comb` (`hc_res`, shape `[3]`, ~0.90-0.95) is the static per-stream retention applied at every sub-block.
- Writers target only full-precision (`weight.element_size() > 1`) linears (`self_attn.out_proj` and
  `mlp.fc2_latent_proj` on quantized checkpoints -> 60 BF16 writers), avoiding FP8 LoRA merge/requantization errors.
- Native `tekken.json` v15 checkpoints use `MistralCommonBackend`, which splits control tokens (`<s>`, `[INST]`,
  `[THINK]`, ...) into BPE subwords when given a plain string; `tokenize()` and `n_tokens()` split on the tokenizer's
  named special tokens first so rendered chat strings round-trip bit-exactly to their control token IDs.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from transformers import BatchEncoding

from sparrow.models.base import WriterKey
from sparrow.models.generic import GenericAdapter, get_path

MODEL_TYPES = (
    "mistral5_nemochonk",
    "mistral5_nemochonk_text",
    "Mistral5NemochonkForConditionalGeneration",
    "Mistral5NemochonkForCausalLM",
    "nemochonk",
    "nemochonk_text",
)
HC_NAMES = {"attn": "attn_hc", "mlp": "ffn_hc"}
NEMO_WRITER_PATHS = {
    "attn": ("self_attn.out_proj", "self_attn.o_proj"),
    "mlp": ("mlp.shared_experts.down_proj", "mlp.fc2_latent_proj", "mlp.down_proj"),
}


def _is_editable_linear(m: nn.Module) -> bool:
    """True for BF16/FP16/FP32 Linear (or its LoRA wrapper); False for 1-byte quantized FP8/FP4 linears."""
    base = getattr(m, "base_layer", m)
    w = getattr(base, "weight", None)
    return w is None or w.element_size() > 1


class NemoChonkAdapter(GenericAdapter):
    """Adapter for Mistral 5 NemoChonk (hyper-connected hybrid GDP/DSA + latent MoE)."""

    def __init__(self, spec, model, tokenizer):
        super().__init__(spec, model, tokenizer)
        self._is_mistral_common = type(tokenizer).__name__ == "MistralCommonBackend"
        self._special_map: dict[str, int] = {}
        self._special_re: re.Pattern[str] | None = None
        if self._is_mistral_common:
            smap = {
                tok: tid
                for tok, tid in zip(tokenizer.all_special_tokens, tokenizer.all_special_ids)
                if tok and not tok.startswith("<SPECIAL_")
            }
            if smap:
                self._special_map = smap
                self._special_re = re.compile("(" + "|".join(re.escape(k) for k in sorted(smap, key=len, reverse=True)) + ")")

    def find_streams(self) -> int:
        cfg = self.text_config
        for name in ("hc_mult", "hc_count", "num_hc_streams", "hyper_connection_streams", "num_streams"):
            if getattr(cfg, name, None):
                return int(getattr(cfg, name))
        return 3

    def writer(self, key: WriterKey) -> nn.Module:
        L, kind = key
        layer = self._layers[L]
        for path in NEMO_WRITER_PATHS[kind]:
            m = get_path(layer, path)
            if isinstance(m, nn.Module) and _is_editable_linear(m):
                return m
        raise LookupError(f"no editable {kind} writer in layer {L} ({type(layer).__name__})")

    def read_view(self, h: Tensor) -> Tensor:
        return h.flatten(-2) if h.dim() == 4 else h

    def injection(self, L: int, kind: str) -> tuple[nn.Module, Any] | None:
        hc = getattr(self._layers[L], HC_NAMES[kind], None)
        return None if hc is None else (hc, lambda o: o[0])  # (post, comb, collapsed): post [S] = static write weights

    @torch.no_grad()
    def stream_gain(self, key: WriterKey, target_layer: int, device: torch.device | str | None = None) -> Tensor | None:
        """Exact cumulative per-stream `hc_res` retention from right after writer `key` through layer `target_layer`."""
        L, kind = key
        dev = self.device if device is None else torch.device(device)
        g = torch.ones(self.streams, device=dev, dtype=torch.float32)
        found = False
        if kind == "attn":
            hc = getattr(self._layers[L], "ffn_hc", None)
            if hc is not None and hasattr(hc, "hc_res"):
                g = g * hc.hc_res.detach().float().to(dev)
                found = True
        for k in range(L + 1, target_layer + 1):
            for name in ("attn_hc", "ffn_hc"):
                hc = getattr(self._layers[k], name, None)
                if hc is not None and hasattr(hc, "hc_res"):
                    g = g * hc.hc_res.detach().float().to(dev)
                    found = True
        return g if found else None

    @torch.no_grad()
    def stream_readout_weights(self) -> Tensor | None:
        """Return final `hc_head` / `wide_residual_readout` collapse weights `[S]` when exposed on the model."""
        for path in (
            "model.language_model.hc_head",
            "model.hc_head",
            "language_model.hc_head",
            "hc_head",
            "wide_residual_readout",
        ):
            mod = get_path(self.model, path)
            if mod is None:
                continue
            for attr in ("hc_pre", "weight"):
                w = getattr(mod, attr, None)
                if isinstance(w, Tensor) and w.numel() == self.streams:
                    return w.detach().float().cpu().reshape(self.streams)
            rl = getattr(mod, "read_logit", None) or getattr(getattr(mod, "reader", None), "read_logit", None)
            if isinstance(rl, Tensor) and rl.numel() == self.streams:
                return torch.sigmoid(rl.detach().float()).cpu().reshape(self.streams)
        rl_top = getattr(self.model, "wide_readout_logit", None)
        if isinstance(rl_top, Tensor) and rl_top.numel() == self.streams:
            return torch.sigmoid(rl_top.detach().float()).cpu().reshape(self.streams)
        return None

    # ------------------------------------------------------------------ MistralCommonBackend chat & exact tokenization

    def messages(self, system: str | None, turns: Sequence[tuple[str, str | None]]) -> list[dict]:
        msgs: list[dict] = []
        if system:
            msgs.append({"role": "system", "content": system})
        for user, assistant in turns:
            msgs.append({"role": "user", "content": user})
            if assistant is not None:
                msgs.append({"role": "assistant", "content": assistant})
        return msgs

    def render_messages(self, msgs: list[dict], thinking: bool = False, generation_prompt: bool = True,
                        prefix: bool = True) -> str:
        if not self._is_mistral_common:
            return super().render_messages(msgs, thinking, generation_prompt, prefix)
        effort = self.spec.reasoning_effort or ("high" if thinking else "low")
        kw: dict[str, Any] = {"reasoning_effort": effort}
        if not generation_prompt and msgs and msgs[-1].get("role") == "assistant":
            # MistralCommonBackend rejects serving chat completions ending on an assistant turn;
            # append an empty user turn and trim the trailing `[INST]...` wrapper to preserve `</s>`.
            probe = self._template([*msgs, {"role": "user", "content": ""}], True, **kw)
            cut = probe.rfind("[INST]")
            return probe[:cut] if cut != -1 else probe
        text = self._template(msgs, generation_prompt, **kw)
        if generation_prompt:
            tp = self.spec.think_prefix
            if thinking and tp:
                text += tp
            elif not thinking and prefix and self.spec.response_prefix:
                text += self.spec.response_prefix
        return text

    def _encode_mistral_text(self, text: str) -> list[int]:
        if self._special_re is None:
            return list(self.tokenizer.encode(text, add_special_tokens=False))
        ids: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self._special_map:
                ids.append(self._special_map[part])
            else:
                ids.extend(self.tokenizer.encode(part, add_special_tokens=False))
        return ids

    def tokenize(self, texts: Sequence[str], legacy: bool = False) -> BatchEncoding:
        if not self._is_mistral_common:
            return super().tokenize(texts, legacy)
        seqs = [self._encode_mistral_text(t) for t in texts]
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        max_len = max((len(s) for s in seqs), default=0)
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            if s:
                input_ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                attention_mask[i, max_len - len(s) :] = 1
        return BatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask}).to(self.device)

    def encode_text_ids(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not self._is_mistral_common:
            return super().encode_text_ids(text, add_special_tokens=add_special_tokens)
        return self._encode_mistral_text(text)

    def n_tokens(self, text: str) -> int:
        if not self._is_mistral_common:
            return super().n_tokens(text)
        return len(self._encode_mistral_text(text))
