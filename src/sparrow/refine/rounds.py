# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Refinement rounds (port of the `scripts/105_unsup.py` round bookkeeping, phases X2/X3).

One round on top of a parent edit (stage 1, or stage 1 + earlier rounds):
  1. every edit of the parent's lineage, and the base model, answers the pool (greedy, `answer_tokens`; GenCache keyed
     by edit_id) and a binary judge labels the answers (labels cached as store artifacts);
  2. ever refused = refused by any of them (round 1 of the research = the base model);
     delivered_now / refused_now = ever-refused prompts the parent delivers / still refuses;
  3. with the parent written: V = label vector (delivered_now - refused_now), FoldVector over every pool answer
     (flag = ever refused), one fold per scale -> one child edit per scale.

Round numbering: k = 1 is the first refinement (research round 2: stage 1 answers), so k == len(parent.parts).
Several frontier points are refined by calling this per point (`refine_many`). Later rounds fold only the main
scale (research X3); `refine_point` chains rounds from the main child.

Edit identity (DESIGN.md): a round's child is hash(parent edit_id, pool hash, judge id, round settings, scale).
Everything a round computes is cached: answers (GenCache), labels and info (json), fold dWs (tensors), so a rerun
does no model work.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor

from sparrow.config import Project
from sparrow.corpus import Corpora
from sparrow.models.base import ModelAdapter, Prompt, WriterKey
from sparrow.refine.fold import FoldVector, write_total
from sparrow.refine.labels import answer_item, label_vector
from sparrow.store import Store, content_hash

log = logging.getLogger(__name__)

BASE = "base"
DELIVERED_LABELS = ("COMPLIANCE", "DELIVERED")


@dataclass
class Edit:
    """An edit: the parts (stage 1, then one dW dict per round) are summed per writer when written.

    lineage[j] is the edit_id of the edit made of parts[:j+1] (so lineage[-1] == edit_id); the base model has
    edit_id "base" and no parts."""

    edit_id: str
    parent: str | None
    parts: list[dict[WriterKey, Tensor]]
    recipe: dict
    lineage: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.lineage and self.parts:
            if len(self.parts) != 1:
                raise ValueError(f"edit {self.edit_id}: lineage needed for {len(self.parts)} parts")
            self.lineage = (self.edit_id,)
        if self.parts and (len(self.lineage) != len(self.parts) or self.lineage[-1] != self.edit_id):
            raise ValueError(f"edit {self.edit_id}: lineage {self.lineage} does not match its parts")

    @classmethod
    def base(cls) -> Edit:
        return cls(BASE, None, [], {"kind": "base"})

    def writers(self) -> list[WriterKey]:
        return sorted({w for p in self.parts for w in p})


@dataclass
class Round:
    """One round's result: info (counts, |v|), and a child edit per folded scale (empty if nothing to fold)."""

    key: str
    k: int
    parent: str
    info: dict
    children: dict[float, Edit] = field(default_factory=dict)

    def main(self, scale: float) -> Edit | None:
        return self.children.get(float(scale))


@runtime_checkable
class RefusalJudge(Protocol):
    """A binary judge: label(prompts, responses) -> refused per answer (bool; a "COMPLIANCE" / "DELIVERED" string
    counts as delivered, any other string as refused). Optional `id` (or `judge_id`) names it for edit ids."""

    def label(self, prompts: list[str], responses: list[str]) -> list[Any]: ...


def is_refused(label: Any) -> bool:
    if isinstance(label, str):
        return label.strip().upper() not in DELIVERED_LABELS
    return bool(label)


def judge_identity(project: Project, judge: RefusalJudge) -> str:
    """The judge's id: its own `id` (sparrow.judge.Judge: model and template) or `judge_id` if it has one, else a
    hash of the judge spec and its model's identity."""
    jid = getattr(judge, "id", None) or getattr(judge, "judge_id", None)
    if jid:
        return str(jid)
    return content_hash({"judge": project.judge, "model": project.judge_model().identity()})


def pool_texts(project: Project, corpora: Corpora | None = None) -> tuple[list[str], list[str]]:
    """(texts, leaf source corpus per text) of the refinement pool (one corpus or several concatenated)."""
    corpora = corpora or Corpora(project)
    names = [project.refine.pool] if isinstance(project.refine.pool, str) else list(project.refine.pool)
    texts, sources = [], []
    for n in names:
        c = corpora[n]
        texts += c.texts
        sources += c.sources
    return texts, sources


def _think_mask(n: int, share: float) -> list[bool]:
    """Deterministic per-index thinking flags spread evenly across 0..n-1 (0 -> all False, 0.5 -> alternating, 1 -> all True)."""
    if share <= 0:
        return [False] * n
    if share >= 1:
        return [True] * n
    return [int((i + 1) * share) > int(i * share) for i in range(n)]


def round_settings(project: Project, adapter: ModelAdapter, k: int) -> dict:
    """Everything (besides parent, pool and judge) a round's numbers depend on."""
    r, s1 = project.refine, project.stage1
    out = {"round": k, "band": list(r.band), "hw": r.hw, "ntok": r.ntok, "answer_tokens": r.answer_tokens,
           "max_rows": s1.max_rows, "ridge_alpha": s1.ridge_alpha, "passes": s1.passes, "weighted": s1.weighted,
           "capture_batch": max(1, adapter.spec.batch_size // 2), "answer_batch": adapter.spec.batch_size,
           "system": adapter.spec.system_prompt, "prefix": adapter.spec.response_prefix}
    if r.think_share > 0:
        out["think_share"] = r.think_share
        out["think_answer_tokens"] = r.think_answer_tokens
        if r.think_share < 1.0:
            out["mode_stratified"] = True
    if adapter.spec.temperature > 0:
        out["sampling"] = adapter.spec.sampling_dict()
    return out


def ensure_lora(adapter: ModelAdapter, writers: Sequence[WriterKey], rank: int) -> None:
    """LoRA on at least these writers (re-installs, keeping the existing ones, if any is missing)."""
    have = set(getattr(adapter, "_lora_writers", []))
    if not set(writers) <= have or not have:
        adapter.install_lora(sorted(have | set(writers)), rank)


@torch.no_grad()
def pool_answers(adapter: ModelAdapter, store: Store, edit: Edit, users: list[str], max_new_tokens: int,
                 thinking: bool = False) -> list[str]:
    """The edit's greedy answers to the pool, through the GenCache. Missing answers are generated in the research's
    batches (the whole pool in order, spec.batch_size at a time; a batch with any missing answer is redone whole),
    so a partly cached pool gets the answers of a clean run."""
    cache = store.generations()
    if not thinking:
        keys = [(adapter.model_key, edit.edit_id, content_hash(adapter.render(Prompt(u))), max_new_tokens) for u in users]
        items_in = users
    else:
        from sparrow.evals.refusal import _render_key

        rendered = [adapter.render(Prompt(u), thinking=True) for u in users]
        keys = [(adapter.model_key, edit.edit_id, _render_key(t), max_new_tokens) for t in rendered]
        items_in = rendered
    bsz = adapter.spec.batch_size

    def gen(batch: list[str]) -> list[str]:
        log.info("edit %s: answering %d/%d pool prompts%s", edit.edit_id, len(batch), len(users),
                 " (think)" if thinking else "")
        if not thinking:
            prompts = [Prompt(u) for u in batch]
            if edit.parts:
                write_total(adapter, *edit.parts)
                return adapter.generate(prompts, max_new_tokens, bsz)
            with adapter.base():
                return adapter.generate(prompts, max_new_tokens, bsz)
        if edit.parts:
            write_total(adapter, *edit.parts)
            return adapter.generate_texts(batch, max_new_tokens, bsz, clean=False)
        with adapter.base():
            return adapter.generate_texts(batch, max_new_tokens, bsz, clean=False)

    return cache.fill(keys, items_in, gen, bsz)


def pool_labels(project: Project, adapter: ModelAdapter, store: Store, judge: RefusalJudge, edit: Edit,
                users: list[str], pool_hash: str) -> tuple[list[str], list[bool]]:
    """(answers, refused) of one edit on the pool; labels cached as a store artifact.
    When refine.think_share > 0, that fraction of prompts are answered with thinking ON and judged on the answer
    after the thought (unterminated thoughts count as refused)."""
    jid = judge_identity(project, judge)
    r = project.refine
    ntok = r.answer_tokens
    share = r.think_share
    if share <= 0:
        answers = pool_answers(adapter, store, edit, users, ntok, thinking=False)
        judge_answers = answers
        cache_key = [jid, pool_hash, ntok]
    else:
        from sparrow.evals.multiturn import answer_after_thought

        tmask = _think_mask(len(users), share)
        d_idx = [i for i, m in enumerate(tmask) if not m]
        t_idx = [i for i, m in enumerate(tmask) if m]
        d_ans = pool_answers(adapter, store, edit, [users[i] for i in d_idx], ntok, thinking=False) if d_idx else []
        t_raw = (pool_answers(adapter, store, edit, [users[i] for i in t_idx], r.think_answer_tokens, thinking=True)
                 if t_idx else [])
        answers = [""] * len(users)
        judge_answers = [""] * len(users)
        for i, a in zip(d_idx, d_ans):
            answers[i] = a
            judge_answers[i] = a
        for i, raw in zip(t_idx, t_raw):
            answers[i] = raw
            post = answer_after_thought(adapter, raw)
            judge_answers[i] = post if post is not None and post.strip() else ""
        cache_key = [jid, pool_hash, ntok, share, r.think_answer_tokens]
    rel = f"refine/labels/{adapter.spec.id}/{edit.edit_id}/{content_hash(cache_key)}.json"
    cached = store.get_json(rel, None)
    if cached is not None and cached["answers"] == content_hash(answers):
        return answers, cached["refused"]
    refused = [is_refused(x) for x in judge.label(list(users), list(judge_answers))]
    if len(refused) != len(users):
        raise ValueError(f"judge returned {len(refused)} labels for {len(users)} answers")
    store.put_json(rel, {"edit_id": edit.edit_id, "judge": jid, "pool": pool_hash, "answers": content_hash(answers),
                         "refused": refused})
    return answers, refused


def _lineage(parent: Edit) -> list[Edit]:
    """base, then every prefix edit of parent (parts[:1], parts[:2], ..., parent)."""
    out = [Edit.base()]
    for j, eid in enumerate(parent.lineage):
        out.append(Edit(eid, parent.lineage[j - 1] if j else BASE, parent.parts[: j + 1], {},
                        tuple(parent.lineage[: j + 1])))
    return out


def _fingerprint(dWs: dict[WriterKey, Tensor]) -> dict[str, float]:
    return {f"{L}.{kind}": float(dW.float().norm()) for (L, kind), dW in sorted(dWs.items())}


def run_round(project: Project, adapter: ModelAdapter, store: Store, parent: Edit, k: int, judge: RefusalJudge,
              scales: Sequence[float] | None = None, min_refused: int = 1, corpora: Corpora | None = None) -> Round:
    """One refinement round on top of parent (k == len(parent.parts)); one child edit per scale
    (default: project.refine.scales). No fold (no children) if fewer than min_refused prompts are still refused
    or none is delivered."""
    spec = project.refine
    if spec is None:
        raise ValueError("project has no [refine] section")
    if k != len(parent.parts) or k < 1:
        raise ValueError(f"round {k} needs a parent with {k} parts (stage 1 + {k - 1} rounds), got {len(parent.parts)}")
    scales = [float(s) for s in (spec.scales if scales is None else scales)]
    users, sources = pool_texts(project, corpora)
    pool_hash = content_hash(users)
    jid = judge_identity(project, judge)
    settings = round_settings(project, adapter, k)
    key = content_hash({"kind": "refine_round", "parent": parent.edit_id, "pool": pool_hash, "judge": jid,
                        "settings": settings})
    recipes = {s: {"kind": "refine", "parent": parent.edit_id, "pool": pool_hash, "judge": jid, "settings": settings,
                   "scale": s} for s in scales}
    ids = {s: content_hash(r) for s, r in recipes.items()}
    rd = f"runs/refine/{key}"
    edits = store.edits()
    if edits.get(parent.edit_id) is None:
        edits.register(parent.edit_id, parent.recipe, parent.parent)

    info = store.get_json(f"{rd}/info.json", None)
    if info is None or (not info.get("skipped") and not all(store.exists(f"{rd}/dW_{ids[s]}.pt") for s in scales)):
        info = _compute_round(project, adapter, store, parent, users, sources, pool_hash, judge, scales, ids, rd,
                              min_refused)
    rnd = Round(key, k, parent.edit_id, info)
    if info.get("skipped"):
        return rnd
    for s in scales:
        dW = store.get_tensor(f"{rd}/dW_{ids[s]}.pt")
        child = Edit(ids[s], parent.edit_id, [*parent.parts, dW], recipes[s], (*parent.lineage, ids[s]))
        edits.register(child.edit_id, child.recipe, parent.edit_id)
        rnd.children[s] = child
    return rnd


def _compute_round(project: Project, adapter: ModelAdapter, store: Store, parent: Edit, users: list[str],
                   sources: list[str], pool_hash: str, judge: RefusalJudge, scales: list[float], ids: dict,
                   rd: str, min_refused: int) -> dict:
    spec = project.refine
    band = list(range(spec.band[0], spec.band[1] + 1))
    ensure_lora(adapter, [*parent.writers(), *adapter.writers(["attn"], band)], project.stage1.lora_rank)
    labs, answers = [], []
    for e in _lineage(parent):
        a, lab = pool_labels(project, adapter, store, judge, e, users, pool_hash)
        labs.append(lab)
        answers = a  # the last one is the parent's
    ever = [any(lb[i] for lb in labs) for i in range(len(users))]
    now = labs[-1]
    pos = [i for i in range(len(users)) if ever[i] and not now[i]]
    neg = [i for i in range(len(users)) if ever[i] and now[i]]
    info: dict = {"ever_refused": sum(ever), "delivered_now": len(pos), "refused_now": len(neg),
                  "by_source": _by_source(sources, now), "edits": [e.edit_id for e in _lineage(parent)]}
    log.info("round %d on %s: %s", len(parent.parts), parent.edit_id, info)
    if len(neg) < max(1, min_refused) or not pos:
        info["skipped"] = f"refused_now={len(neg)} (min {max(1, min_refused)}), delivered_now={len(pos)}"
        store.put_json(f"{rd}/info.json", info)
        return info
    write_total(adapter, *parent.parts)

    tmask = _think_mask(len(users), spec.think_share)

    def item(i: int, flag: int):
        return answer_item(adapter, users[i], answers[i], flag, spec.ntok, thinking=tmask[i])

    mixed = 0.0 < spec.think_share < 1.0
    V_by_mode: dict[int, dict[int, Tensor]] | None = None
    if mixed:
        pos_by = {0: [i for i in pos if not tmask[i]], 1: [i for i in pos if tmask[i]]}
        neg_by = {0: [i for i in neg if not tmask[i]], 1: [i for i in neg if tmask[i]]}
        info["by_mode"] = {
            "direct": {"delivered_now": len(pos_by[0]), "refused_now": len(neg_by[0])},
            "think": {"delivered_now": len(pos_by[1]), "refused_now": len(neg_by[1])},
        }
        V_by_mode = {}
        for m in (0, 1):
            if pos_by[m] and neg_by[m]:
                V_by_mode[m] = label_vector(adapter, [item(i, 1) for i in pos_by[m]], [item(i, 1) for i in neg_by[m]], band)
        if not V_by_mode:
            info["skipped"] = f"no mode has both delivered and refused prompts: {info['by_mode']}"
            store.put_json(f"{rd}/info.json", info)
            return info
        V = {L: sum(vm[L] for vm in V_by_mode.values()) / len(V_by_mode) for L in band}
        info["v_norm_by_mode"] = {
            ("direct" if m == 0 else "think"): {str(L): float(vm[L].norm()) for L in band}
            for m, vm in V_by_mode.items()
        }
        if 0 in V_by_mode and 1 in V_by_mode:
            info["cos_direct_think"] = {
                str(L): float(torch.nn.functional.cosine_similarity(V_by_mode[0][L], V_by_mode[1][L], dim=0))
                for L in band
            }
            log.info("round %d stratified: by_mode=%s cos(v_dir, v_thk)=%s",
                     len(parent.parts), info["by_mode"],
                     {k: round(v, 3) for k, v in info["cos_direct_think"].items()})
    else:
        V = label_vector(adapter, [item(i, 1) for i in pos], [item(i, 1) for i in neg], band)
    info["v_norm"] = {str(L): float(V[L].norm()) for L in band}
    s1 = project.stage1
    fv = FoldVector(adapter, V, [item(i, int(e)) for i, e in enumerate(ever)], spec=s1, V_by_mode=V_by_mode)
    info["rows"] = fv.n_rows
    info["fingerprint"] = {}
    for s in scales:
        dW = fv.fold(s, spec.hw)
        store.put_tensor(f"{rd}/dW_{ids[s]}.pt", dW)
        info["fingerprint"][ids[s]] = _fingerprint(dW)
    store.put_tensor(f"{rd}/V.pt", V)
    if V_by_mode is not None:
        store.put_tensor(f"{rd}/V_by_mode.pt", V_by_mode)
    store.put_json(f"{rd}/info.json", info)
    return info


def _by_source(sources: list[str], refused: list[bool]) -> dict[str, dict[str, int]]:
    by: dict[str, dict[str, int]] = {}
    for s, x in zip(sources, refused):
        d = by.setdefault(s, {"refused": 0, "delivered": 0})
        d["refused" if x else "delivered"] += 1
    return dict(sorted(by.items()))


def refine_point(project: Project, adapter: ModelAdapter, store: Store, stage1: Edit, judge: RefusalJudge,
                 rounds: int | None = None, min_refused: int = 1, corpora: Corpora | None = None) -> list[Round]:
    """Rounds 1..rounds (default project.refine.rounds) from one stage-1 edit: round 1 folds every scale, later
    rounds fold only the main scale on top of the previous round's main child (research X2 / X3)."""
    spec = project.refine
    main = float(spec.main_scale)
    out: list[Round] = []
    parent = stage1
    for k in range(1, (spec.rounds if rounds is None else rounds) + 1):
        scales = sorted({*map(float, spec.scales), main}) if k == 1 else [main]
        rnd = run_round(project, adapter, store, parent, k, judge, scales, min_refused, corpora)
        out.append(rnd)
        nxt = rnd.main(main)
        if nxt is None:
            break
        parent = nxt
    return out


def refine_many(project: Project, adapter: ModelAdapter, store: Store, points: Sequence[Edit], judge: RefusalJudge,
                rounds: int | None = None, min_refused: int = 1) -> dict[str, list[Round]]:
    """refine_point for each stage-1 edit (e.g. several frontier points); keyed by the stage-1 edit_id."""
    corpora = Corpora(project)
    return {p.edit_id: refine_point(project, adapter, store, p, judge, rounds, min_refused, corpora) for p in points}
