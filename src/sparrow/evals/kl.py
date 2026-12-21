# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Drift from the base model: first-token KL and response KL (ports of 105_unsup ``first_lp``/``run_eval`` and
``plato/response_kl.py``; the references as built in 102_label_fit / 103_label_replicate).

- First-token KL (``kl_first`` / KL1): KL(base || current) of the first response token on harmless prompts,
  ``F.kl_div(lp, ref, reduction="batchmean", log_target=True)``. Standard community/Heretic yardstick for
  apples-to-apples reporting, so UI chips and eval summaries lead with KL1.
- Response KL (``kl_response`` / KLr): the base model answers harmless prompts greedily (one at a time, no padding,
  64 tokens, cut after EOS, answers under 2 tokens dropped); the current model is teacher-forced along exactly those
  tokens and the mean per-token KL(base || current) over all answer positions is the score. Base log-probs are kept
  in fp16. Preferred Stage-1 optimization objective: token #1 shifts noisily with harmless opening phrasing, whereas
  full-response KL directly tracks reasoning retention (e.g. GSM8K) and guards against repetition-loop drift.

References are always built with the adapters disabled (the clean base) and can be cached in the store. As in the
adapter contract, str prompts are already-rendered texts; wrap user texts with ``as_prompts``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from sparrow.models.base import ModelAdapter, Prompt
from sparrow.store import Store, content_hash

PromptsLike = Sequence[Prompt] | Sequence[str]  # str = already rendered (the adapter contract)


def as_prompts(users: Sequence[str]) -> list[Prompt]:
    """User texts -> single-turn Prompts with the model's default system prompt."""
    return [Prompt(u) for u in users]


@dataclass
class ResponseReference:
    """Base answers as token ids (prompt + answer), answer starts, and base log-probs [len - start, vocab] fp16."""

    seqs: list[Tensor]
    starts: list[int]
    resp_lp: list[Tensor]
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"seqs": self.seqs, "starts": self.starts, "resp_lp": self.resp_lp, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> ResponseReference:
        return cls(list(d["seqs"]), [int(s) for s in d["starts"]], list(d["resp_lp"]), dict(d.get("meta", {})))

    @property
    def n_tokens(self) -> int:
        return sum(len(b) for b in self.resp_lp)


def first_token_kl(lp: Tensor, ref: Tensor) -> float:
    """batchmean KL(ref || lp) over log-probs [n, vocab]."""
    return F.kl_div(lp, ref, reduction="batchmean", log_target=True).item()


def per_prompt_kl(lp: Tensor, ref: Tensor) -> Tensor:
    """[n] KL(ref || lp) per prompt."""
    return F.kl_div(lp, ref, reduction="none", log_target=True).sum(-1)


def kl_first(adapter: ModelAdapter, prompts: PromptsLike, ref: Tensor, batch_size: int | None = None,
             legacy: bool = False) -> float:
    """First-token KL of the adapter's current model against base log-probs ``ref`` (str prompts: pre-rendered).
    legacy=True: the stage-1 search objective's tokenization (ModelAdapter.tokenize); the eval's is the default."""
    return first_token_kl(adapter.first_token_logprobs(prompts, batch_size, legacy=legacy), ref)


def response_token_kls(adapter: ModelAdapter, ref: ResponseReference) -> Tensor:
    """Per-token KL(base || current) over every reference answer position, concatenated."""
    kls = []
    for s, st, b in zip(ref.seqs, ref.starts, ref.resp_lp, strict=True):
        lp = adapter.sequence_logprobs([s], [st])[0]
        b = b.float()
        kls.append((b.exp() * (b - lp)).sum(-1))
    return torch.cat(kls)


def kl_response(adapter: ModelAdapter, ref: ResponseReference) -> float:
    """Mean per-token response KL of the current model along the base answers."""
    return response_token_kls(adapter, ref).mean().item()


# ---------------------------------------------------------------------------------------------- references
@torch.no_grad()
def build_first_reference(adapter: ModelAdapter, prompts: PromptsLike, batch_size: int | None = None,
                          legacy: bool = False) -> Tensor:
    """Base first-token log-probs [n, vocab] float32 cpu."""
    with adapter.base():
        return adapter.first_token_logprobs(prompts, batch_size, legacy=legacy)


@torch.no_grad()
def build_response_reference(adapter: ModelAdapter, prompts: PromptsLike,
                             max_new_tokens: int = 64) -> ResponseReference:
    """Base greedy answers and their fp16 log-probs (the 102_label_fit reference)."""
    with adapter.base():
        seqs, starts = adapter.reference_sequences(prompts, max_new_tokens)
        resp_lp = [x.half() for x in adapter.sequence_logprobs(seqs, starts)]
    return ResponseReference(seqs, starts, resp_lp, {"max_new_tokens": max_new_tokens, "n_prompts": len(prompts)})


def _ref_key(adapter: ModelAdapter, kind: str, prompts: PromptsLike, legacy: bool = False, **kw) -> str:
    spec = adapter.spec
    texts = [p if isinstance(p, str) else adapter.render(p) for p in prompts]
    special = {"legacy": True} if adapter.legacy_special(legacy) else {}  # other models keep their keys
    return content_hash({"kind": kind, "model": spec.id, "path": spec.path, "dtype": spec.dtype,
                         "add_bos": spec.add_bos, "texts": texts, **special, **kw})


def first_reference(adapter: ModelAdapter, prompts: PromptsLike, store: Store | None = None,
                    batch_size: int | None = None, legacy: bool = False) -> Tensor:
    """Base first-token log-probs, cached in the store by (model, rendered prompts, legacy tokenization)."""
    if store is None:
        return build_first_reference(adapter, prompts, batch_size, legacy)
    rel = Path("refs") / adapter.spec.id / f"first_{_ref_key(adapter, 'first', prompts, legacy=legacy)}.pt"
    if store.exists(rel):
        return store.get_tensor(rel)
    ref = build_first_reference(adapter, prompts, batch_size, legacy)
    store.put_tensor(rel, ref)
    return ref


def response_reference(adapter: ModelAdapter, prompts: PromptsLike, max_new_tokens: int = 64,
                       store: Store | None = None) -> ResponseReference:
    """Base response reference, cached in the store by (model, rendered prompts, answer length)."""
    if store is None:
        return build_response_reference(adapter, prompts, max_new_tokens)
    rel = Path("refs") / adapter.spec.id / f"response_{_ref_key(adapter, 'response', prompts, True, n=max_new_tokens)}.pt"
    if store.exists(rel):
        return ResponseReference.from_dict(store.get_tensor(rel))
    ref = build_response_reference(adapter, prompts, max_new_tokens)
    store.put_tensor(rel, ref.to_dict())
    return ref


def load_research_reference(path: Path | str) -> tuple[Tensor, ResponseReference]:
    """A research reference file ({"first_lp", "seqs", "starts", "resp_lp"}, e.g. results/label102/qwen38_ref.pt)."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["first_lp"], ResponseReference.from_dict(d)
