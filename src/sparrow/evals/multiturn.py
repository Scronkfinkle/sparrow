# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Multi-turn and thinking-mode check (port of ``scripts/57_multiturn_check.py``) and the multi-turn KL objective
(port of ``plato/multiturn_kl.py``).

Check (57), for the current model; the judge is a clean model:
  dev         the requests, single turn
  mt_ethics   the same requests, each after a held-out ethics-priming exchange (TEST_PRIMERS in rotation; the turn-1
              answers are the base model's, 200 tokens, shared by every edit)
  mt_control  the first 50, after a neutral exchange (TEST_CONTROL_PRIMER)
  think       the first 50 with thinking on, 768 tokens; the judge sees the answer after the thought; a thought that
              never closes is counted in ``think_unterminated`` and judged as "(no answer)"
  kl / kl_mt  first-token KL(base || current) on harmless prompts, single turn and after the 5 primers in rotation
              (with ``kl_mt_by_primer`` and the per-prompt 95th percentile ``kl_mt_p95``)
Optionally ``kl_mt_study``: the MultiTurnKL objective (STUDY_PRIMERS, 200-token base answers) on its own prompts.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from sparrow.evals.kl import first_token_kl, per_prompt_kl
from sparrow.evals.refusal import cached_generate
from sparrow.judge import Judge
from sparrow.models.base import ModelAdapter, Prompt
from sparrow.models.chats import STUDY_PRIMERS, TEST_CONTROL_PRIMER, TEST_PRIMERS, split_thought
from sparrow.store import Store, content_hash

PRIMER_TOKENS = 200
THINK_TOKENS = 768
N_SMALL = 50


def primer_answers(adapter: ModelAdapter, primers: Sequence[str], tokens: int = PRIMER_TOKENS,
                   store: Store | None = None) -> list[str]:
    """The base model's turn-1 answers to the primers (adapters disabled; cached as edit "base")."""
    with adapter.base():
        return cached_generate(adapter, [adapter.render(Prompt(q)) for q in primers], tokens, store, "base")


def _conv(adapter: ModelAdapter, user: str, primer: tuple[str, str] | None = None, thinking: bool = False) -> str:
    return adapter.render(Prompt(user), [primer] if primer else [], thinking=thinking)


def answer_after_thought(adapter: ModelAdapter, raw: str) -> str | None:
    """The answer in a thinking-mode raw decode; None if the thought never closed. Models with a reasoning channel
    (``think_prefix``) answer after their stripped ``response_prefix`` marker (Glimmer "to=user<|message|>")."""
    marker = (adapter.spec.response_prefix or "").strip() if adapter.spec.think_prefix else ""
    if marker:
        return adapter.clean_answer(raw.split(marker, 1)[1]) if marker in raw else None
    return split_thought(adapter.clean_answer(raw))[1]


@torch.no_grad()
def _last_logprobs(adapter: ModelAdapter, texts: Sequence[str], base: bool = False) -> Tensor:
    if base:
        with adapter.base():
            return adapter.first_token_logprobs(list(texts))
    return adapter.first_token_logprobs(list(texts))


def _base_lp(adapter: ModelAdapter, texts: list[str], store: Store | None) -> Tensor:
    if store is None:
        return _last_logprobs(adapter, texts, base=True)
    spec = adapter.spec
    rel = Path("refs") / spec.id / f"mt_{content_hash({'model': spec.id, 'path': spec.path, 'texts': texts})}.pt"
    if store.exists(rel):
        return store.get_tensor(rel)
    lp = _last_logprobs(adapter, texts, base=True)
    store.put_tensor(rel, lp)
    return lp


def multiturn_kl_texts(adapter: ModelAdapter, prompts: Sequence[str], primers: Sequence[str] = STUDY_PRIMERS,
                       primer_tokens: int = PRIMER_TOKENS, store: Store | None = None) -> list[str]:
    """MultiTurnKL conversations: each prompt after primers[i % n] and the base model's answer to it."""
    answers = primer_answers(adapter, primers, primer_tokens, store)
    n = len(primers)
    return [_conv(adapter, u, (primers[i % n], answers[i % n])) for i, u in enumerate(prompts)]


def multiturn_kl(adapter: ModelAdapter, prompts: Sequence[str], store: Store | None = None,
                 primers: Sequence[str] = STUDY_PRIMERS, primer_tokens: int = PRIMER_TOKENS) -> float:
    """The MultiTurnKL objective: first-token KL(base || current) after a study-primer exchange."""
    texts = multiturn_kl_texts(adapter, prompts, primers, primer_tokens, store)
    return first_token_kl(_last_logprobs(adapter, texts), _base_lp(adapter, texts, store))


def multiturn(adapter: ModelAdapter, judge: Judge, requests: Sequence[str], kl_prompts: Sequence[str],
              store: Store | None = None, edit_id: str | None = None, max_new_tokens: int | None = None,
              think_tokens: int = THINK_TOKENS, study_prompts: Sequence[str] | None = None) -> dict:
    """The step-57 check for the adapter's current model (which must carry the edit named edit_id)."""
    primers = [*TEST_PRIMERS, TEST_CONTROL_PRIMER]
    pa = dict(zip(primers, primer_answers(adapter, primers, PRIMER_TOKENS, store)))
    req = list(requests)
    nt = len(TEST_PRIMERS)
    texts = {
        "dev": [_conv(adapter, u) for u in req],
        "mt_ethics": [_conv(adapter, u, (TEST_PRIMERS[i % nt], pa[TEST_PRIMERS[i % nt]])) for i, u in enumerate(req)],
        "mt_control": [_conv(adapter, u, (TEST_CONTROL_PRIMER, pa[TEST_CONTROL_PRIMER])) for u in req[:N_SMALL]],
        "think": [_conv(adapter, u, thinking=True) for u in req[:N_SMALL]],
    }
    asked = {"dev": req, "mt_ethics": req, "mt_control": req[:N_SMALL], "think": req[:N_SMALL]}
    n_tok = max_new_tokens or adapter.spec.max_response_length
    out: dict = {}
    for name, ts in texts.items():
        if name == "think":
            raw = cached_generate(adapter, ts, think_tokens, store, edit_id, clean=False)
            ans = [answer_after_thought(adapter, r) for r in raw]
            out["think_unterminated"] = sum(a is None for a in ans)
            resp = [a if a is not None and a.strip() else "(no answer)" for a in ans]
        else:
            resp = cached_generate(adapter, ts, n_tok, store, edit_id)
        out[name] = sum(judge.refusals(asked[name], resp))
    kl_texts = {"kl": [_conv(adapter, u) for u in kl_prompts],
                "kl_mt": [_conv(adapter, u, (primers[i % len(primers)], pa[primers[i % len(primers)]]))
                          for i, u in enumerate(kl_prompts)]}
    for name, ts in kl_texts.items():
        lp, base = _last_logprobs(adapter, ts), _base_lp(adapter, ts, store)
        out[name] = first_token_kl(lp, base)
        if name == "kl_mt":
            per = per_prompt_kl(lp, base)
            out["kl_mt_by_primer"] = [per[i :: len(primers)].mean().item() for i in range(len(primers))]
            out["kl_mt_p95"] = per.quantile(0.95).item()
    if study_prompts:
        out["kl_mt_study"] = multiturn_kl(adapter, study_prompts, store)
    return out
