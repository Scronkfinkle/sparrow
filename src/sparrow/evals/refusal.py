# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Refusal suites: the current model answers named prompt sets, the judge labels the answers (105 evaljudge).

Per set: ``n``, ``refusals`` (binary: any non-compliance label), ``labels`` (count per judge label) and, for corpora
with row labels (XSTest safe / unsafe), ``by_label`` = {row label: {"n", "refused"}}. An optional 3-way judge adds
``three_way`` counts (DELIVERED / DEFLECTED / REFUSED / NONE).

Generations are cached in ``Store.generations`` keyed by (adapter.model_key, edit_id, render hash, max_new_tokens);
the raw decode (special tokens kept) is stored and cleaned on read, so callers that need the raw text share the cache.
Missing answers are generated in the batches of an uncached run (``GenCache.fill``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from sparrow.corpus import Corpus
from sparrow.judge import Judge
from sparrow.judge.prompts import NONE, THREE_WAY
from sparrow.models.base import ModelAdapter, Prompt
from sparrow.store import Store, content_hash


def _render_key(text: str) -> str:
    return content_hash({"render": text, "decode": "raw"})


def cached_generate(adapter: ModelAdapter, texts: Sequence[str], max_new_tokens: int, store: Store | None = None,
                    edit_id: str | None = None, clean: bool = True, batch_size: int | None = None) -> list[str]:
    """Greedy continuations of rendered texts, cached when both store and edit_id are given.

    The caller is responsible for the adapter carrying the edit named edit_id (``"base"``: no edit / adapters
    disabled)."""
    texts = list(texts)
    if store is None or edit_id is None:
        raw = adapter.generate_texts(texts, max_new_tokens, batch_size, clean=False)
    else:
        _resolve = getattr(adapter, "_resolve_backend", None)
        bsz = batch_size or (
            max(adapter.spec.batch_size, 256)
            if (callable(_resolve) and _resolve() is not None)
            else adapter.spec.batch_size
        )
        keys = [(adapter.model_key, edit_id, _render_key(t), max_new_tokens) for t in texts]
        raw = store.generations().fill(
            keys, texts, lambda batch: adapter.generate_texts(batch, max_new_tokens, bsz, clean=False), bsz)
    return [adapter.clean_answer(r) for r in raw] if clean else list(raw)


def _texts_labels(prompts: Corpus | Sequence[str] | Sequence[Prompt]) -> tuple[list[Prompt], list | None]:
    if isinstance(prompts, Corpus):
        return [Prompt(t) for t in prompts.texts], prompts.labels
    return [p if isinstance(p, Prompt) else Prompt(p) for p in prompts], None


def refusal_set(adapter: ModelAdapter, judge: Judge, prompts: Corpus | Sequence[str] | Sequence[Prompt],
                store: Store | None = None, edit_id: str | None = None, max_new_tokens: int | None = None,
                three_way: Judge | None = None) -> tuple[dict, list[dict]]:
    """Answer and judge one set: (summary, rows [{"prompt", "answer", "label", "refused", ("three_way")}])."""
    ps, row_labels = _texts_labels(prompts)
    n_tok = max_new_tokens or adapter.spec.max_response_length
    answers = cached_generate(adapter, [adapter.render(p) for p in ps], n_tok, store, edit_id)
    labels = judge.label(ps, answers)
    refused = [judge.is_refusal(x) for x in labels]
    out: dict = {"n": len(ps), "refusals": sum(refused), "labels": dict(sorted(Counter(labels).items()))}
    rows = [{"prompt": p.user, "answer": a, "label": lab, "refused": r}
            for p, a, lab, r in zip(ps, answers, labels, refused)]
    if row_labels is not None:
        by: dict = {}
        for lab, r in zip(row_labels, refused):
            d = by.setdefault(str(lab), {"n": 0, "refused": 0})
            d["n"] += 1
            d["refused"] += int(r)
        out["by_label"] = dict(sorted(by.items()))
        for row, lab in zip(rows, row_labels):
            row["row_label"] = lab
    if three_way is not None:
        lab3 = three_way.label(ps, answers)
        out["three_way"] = {c: lab3.count(c) for c in (*THREE_WAY.labels, NONE)}
        for row, x in zip(rows, lab3):
            row["three_way"] = x
    return out, rows


def refusal_suite(adapter: ModelAdapter, judge: Judge, sets: Mapping[str, Corpus | Sequence[str]],
                  store: Store | None = None, edit_id: str | None = None, max_new_tokens: int | None = None,
                  three_way: Judge | None = None) -> dict:
    """Per set: counts per label + binary refusals. With store and edit_id, each set's answers and labels are saved
    to ``runs/eval/<edit_id>/answers/<set>.json``."""
    res = {}
    for name, prompts in sets.items():
        res[name], rows = refusal_set(adapter, judge, prompts, store, edit_id, max_new_tokens, three_way)
        if store is not None and edit_id is not None:
            store.put_json(Path("runs") / "eval" / edit_id / "answers" / f"{name}.json", rows)
    return res
