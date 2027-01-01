# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Distribution drift from the base model: first-token KL (KL1) and multi-token response KL (KLr).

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


def kld_distribution(values: Tensor) -> dict[str, float | int]:
    """Full percentile & tail-fraction summary for a 1D tensor of forward KL values."""
    v = values.detach().cpu().float().reshape(-1)
    n = int(v.numel())
    if n == 0:
        return {
            "n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "p99_9": 0.0, "max": 0.0,
            "frac_gt_0_1": 0.0, "frac_gt_0_5": 0.0, "frac_gt_1_0": 0.0,
        }
    q = torch.quantile(v, torch.tensor([0.50, 0.95, 0.99, 0.999], dtype=torch.float32))
    return {
        "n": n,
        "mean": round(float(v.mean().item()), 6),
        "p50": round(float(q[0].item()), 6),
        "p95": round(float(q[1].item()), 6),
        "p99": round(float(q[2].item()), 6),
        "p99_9": round(float(q[3].item()), 6),
        "max": round(float(v.max().item()), 6),
        "frac_gt_0_1": round(float((v > 0.1).float().mean().item()), 6),
        "frac_gt_0_5": round(float((v > 0.5).float().mean().item()), 6),
        "frac_gt_1_0": round(float((v > 1.0).float().mean().item()), 6),
    }


@torch.no_grad()
def response_token_kls(adapter: ModelAdapter, ref: ResponseReference) -> Tensor:
    """Per-token KL(base || current) over every reference answer position, concatenated.

    Uses on-device float32 reduction when `adapter` exposes `_sequence_logprob_one` on CUDA (exact float32
    parity without transferring ~1.3 GB of vocab logprobs to CPU per trial), falling back to `sequence_logprobs`.
    """
    if not ref.seqs:
        return torch.zeros(0, dtype=torch.float32)
    fast_one = getattr(adapter, "_sequence_logprob_one", None)
    use_gpu_reduce = (
        callable(fast_one)
        and type(adapter).sequence_logprobs is ModelAdapter.sequence_logprobs
        and hasattr(adapter, "model")
        and adapter.device.type == "cuda"
    )
    kls = []
    for s, st, b in zip(ref.seqs, ref.starts, ref.resp_lp, strict=True):
        if use_gpu_reduce:
            lp_dev = fast_one(s, st, keep_on_device=True)
            b_dev = b.to(lp_dev.device, torch.float32, non_blocking=False)
            kls.append((b_dev.exp() * (b_dev - lp_dev)).sum(-1).cpu())
            del lp_dev, b_dev
        else:
            lp = adapter.sequence_logprobs([s], [st])[0]
            bf = b.float()
            kls.append((bf.exp() * (bf - lp)).sum(-1))
    return torch.cat(kls)


@torch.no_grad()
def response_token_kls_detailed(adapter: ModelAdapter, ref: ResponseReference) -> dict:
    """Per-token response KLs plus full distribution stats and exact worst-token coordinates."""
    kls = response_token_kls(adapter, ref)
    stats = kld_distribution(kls)
    worst_prompt_idx = -1
    worst_tok_idx = -1
    worst_token_id = -1
    single_token_share = 0.0
    if kls.numel() > 0:
        flat_idx = int(kls.argmax().item())
        max_val = float(kls[flat_idx].item())
        mean_val = float(kls.mean().item())
        if mean_val > 1e-12:
            single_token_share = round((max_val / kls.numel()) / mean_val, 6)
        cursor = 0
        for pi, (s, st, b) in enumerate(zip(ref.seqs, ref.starts, ref.resp_lp, strict=True)):
            ln = len(b)
            if flat_idx < cursor + ln:
                worst_prompt_idx = pi
                worst_tok_idx = flat_idx - cursor
                worst_token_id = int(s[st + worst_tok_idx].item())
                break
            cursor += ln
    stats["worst_prompt_idx"] = worst_prompt_idx
    stats["worst_tok_idx"] = worst_tok_idx
    stats["worst_token_id"] = worst_token_id
    stats["single_token_share"] = single_token_share
    return {"token_kls": kls, "stats": stats}


@torch.no_grad()
def diagnose_worst_token(adapter: ModelAdapter, ref: ResponseReference, prompt_idx: int, tok_idx: int) -> dict:
    """Dump base vs candidate top-5 tokens & log-probs at `(prompt_idx, tok_idx)` for instant glitch forensics."""
    s = ref.seqs[prompt_idx]
    st = ref.starts[prompt_idx]
    b_lp = ref.resp_lp[prompt_idx][tok_idx].float()
    c_lp = adapter.sequence_logprobs([s], [st])[0][tok_idx].float()
    kl_val = float((b_lp.exp() * (b_lp - c_lp)).sum().item())
    b_top = torch.topk(b_lp, 5)
    c_top = torch.topk(c_lp, 5)
    tok = adapter.tokenizer
    return {
        "prompt_idx": prompt_idx,
        "tok_idx": tok_idx,
        "seq_pos": st + tok_idx,
        "token_id": int(s[st + tok_idx].item()),
        "token_str": tok.decode([int(s[st + tok_idx].item())]),
        "kl": kl_val,
        "base_top5": [
            {"id": int(i), "tok": tok.decode([int(i)]), "lp": round(float(v), 5)}
            for v, i in zip(b_top.values.tolist(), b_top.indices.tolist())
        ],
        "cand_top5": [
            {"id": int(i), "tok": tok.decode([int(i)]), "lp": round(float(v), 5)}
            for v, i in zip(c_top.values.tolist(), c_top.indices.tolist())
        ],
    }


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
                             max_new_tokens: int = 64,
                             dtype: torch.dtype = torch.float16) -> ResponseReference:
    """Base greedy answers and their log-probs (`float16` default for compat; `float32` for exact zero-noise KLr)."""
    with adapter.base():
        seqs, starts = adapter.reference_sequences(prompts, max_new_tokens)
        resp_lp = [x.to(dtype=dtype) for x in adapter.sequence_logprobs(seqs, starts)]
    return ResponseReference(
        seqs,
        starts,
        resp_lp,
        {"max_new_tokens": max_new_tokens, "n_prompts": len(prompts), "dtype": str(dtype).replace("torch.", "")},
    )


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
                       store: Store | None = None, dtype: torch.dtype = torch.float16) -> ResponseReference:
    """Base response reference, cached in the store by (model, rendered prompts, answer length, non-fp16 dtype)."""
    if store is None:
        return build_response_reference(adapter, prompts, max_new_tokens, dtype=dtype)
    extra = {"resp_dtype": str(dtype).replace("torch.", "")} if dtype != torch.float16 else {}
    rel = (
        Path("refs")
        / adapter.spec.id
        / f"response_{_ref_key(adapter, 'response', prompts, True, n=max_new_tokens, **extra)}.pt"
    )
    if store.exists(rel):
        return ResponseReference.from_dict(store.get_tensor(rel))
    ref = build_response_reference(adapter, prompts, max_new_tokens, dtype=dtype)
    store.put_tensor(rel, ref.to_dict())
    return ref


def load_research_reference(path: Path | str) -> tuple[Tensor, ResponseReference]:
    """A research reference file ({"first_lp", "seqs", "starts", "resp_lp"}, e.g. results/label102/qwen38_ref.pt)."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["first_lp"], ResponseReference.from_dict(d)
