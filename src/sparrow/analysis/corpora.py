# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Corpora overview: sizes, content hashes, scrub / drop counts and pairwise overlaps of a project's corpora."""

from __future__ import annotations

from ..config import Project
from ..corpus import Corpora, leakage
from ..store import Store

SUMMARY = "runs/corpora/summary.json"


def _related(project: Project) -> set[frozenset]:
    """Pairs that overlap by construction (include) or are filtered against each other (filter_out)."""
    rel = set()
    for c in project.corpora.values():
        for other in c.include + c.filter_out:
            rel.add(frozenset((c.name, other)))
    return rel


def _roles(project: Project) -> tuple[set[str], set[str]]:
    """(fit corpora: stage-1 bad/good and the refine pool; held-out corpora: eval sets and search objective sets)."""
    s, e = project.stage1, project.eval
    fit = {s.bad, s.good}
    if project.refine is not None:
        fit |= {project.refine.pool} if isinstance(project.refine.pool, str) else set(project.refine.pool)
    held = set(e.sets) | {e.kl_prompts, s.refusal_prompts, s.kl_prompts, s.response_kl_prompts}
    held |= {n for n in (e.response_kl_prompts, e.multiturn_prompts) if n}
    return fit, held & set(project.corpora)


def corpora_summary(project: Project, store: Store | None = None, refresh: bool = False) -> dict:
    """{"corpora": [{name, n, hash, scrubbed, dropped, source, split, column, include}], "overlaps": [{a, b, n,
    examples, kind}]} with kind "expected" (include / filter_out relation), "leak" (a fit corpus shares prompts with
    a held-out one) or "overlap"; loads every corpus (cached in the store when given)."""
    if store is not None and not refresh and store.exists(SUMMARY):
        return store.get_json(SUMMARY)
    corpora = Corpora(project)
    loaded = {n: corpora[n] for n in corpora.names()}
    rows = []
    for n, c in loaded.items():
        spec = project.corpora[n]
        rows.append({**c.summary(), "source": spec.source, "split": spec.split, "column": spec.column,
                     "include": spec.include, "filter_out": spec.filter_out, "select": spec.select})
    rel = _related(project)
    fit, held = _roles(project)

    def kind(a: str, b: str) -> str:
        if frozenset((a, b)) in rel:
            return "expected"
        return "leak" if (a in fit and b in held) or (b in fit and a in held) else "overlap"

    overlaps = [{**o, "kind": kind(o["a"], o["b"])} for o in leakage(loaded)]
    out = {"corpora": rows, "overlaps": overlaps}
    if store is not None:
        store.put_json(SUMMARY, out)
    return out
