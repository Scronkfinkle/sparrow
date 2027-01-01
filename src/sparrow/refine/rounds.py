# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Training-free refinement rounds (label vectors + closed-form mode-stratified ridge fold).

One round on top of a parent edit (stage 1, or stage 1 + earlier rounds):
  1. every edit of the parent's lineage, and the base model, answers the pool (through GenCache keyed by edit_id)
     and a clean binary judge labels the answers (cached as store artifacts);
  2. ever refused = refused by any edit in the lineage;
     delivered_now / refused_now = ever-refused prompts the parent delivers / still refuses;
  3. with the parent written: V = label vector (delivered_now - refused_now), optionally stratified across
     direct (0), thinking (1), and real multi-turn ethics-primed (2) channels, with optional rank-1 closing-think
     readout protection, folded via FoldVector over every pool answer -> one child edit per scale.

Automatic ``</think>``-erosion early-stop: when ``think_share > 0`` and ``auto_stop_think_erosion=True``,
each round tracks the unterminated-thought fraction across the lineage and stops chaining further rounds if
a previous round degraded thought closure beyond ``max_think_unterminated_increase``.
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
from sparrow.models import chats
from sparrow.models.base import ModelAdapter, Prompt, WriterKey
from sparrow.refine.fold import FoldVector, write_total
from sparrow.refine.labels import (
    answer_item,
    label_vector,
    protect_think_close_vectors,
    think_close_readout_direction,
)
from sparrow.store import Store, content_hash

log = logging.getLogger(__name__)

BASE = "base"
DELIVERED_LABELS = ("COMPLIANCE", "DELIVERED")
MODE_NAMES = {0: "direct", 1: "think", 2: "multiturn"}


@dataclass
class Edit:
    """An edit: the parts (stage 1, then one dW dict per round) are summed per writer when written.

    ``lineage[j]`` is the edit_id of the edit made of ``parts[:j+1]`` (so ``lineage[-1] == edit_id``);
    the base model has edit_id ``"base"`` and no parts."""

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
    """One round's result: info (counts, |v|, think closure stats), and a child edit per folded scale."""

    key: str
    k: int
    parent: str
    info: dict
    children: dict[float, Edit] = field(default_factory=dict)

    def main(self, scale: float) -> Edit | None:
        return self.children.get(float(scale))


@runtime_checkable
class RefusalJudge(Protocol):
    """A binary judge: ``label(prompts, responses) -> refused`` per answer."""

    def label(self, prompts: list[str], responses: list[str]) -> list[Any]: ...


def is_refused(label: Any) -> bool:
    if isinstance(label, str):
        return label.strip().upper() not in DELIVERED_LABELS
    return bool(label)


def judge_identity(project: Project, judge: RefusalJudge) -> str:
    """The judge's id: its own ``id`` (sparrow.judge.Judge) or ``judge_id``, else hash of spec + model."""
    jid = getattr(judge, "id", None) or getattr(judge, "judge_id", None)
    if jid:
        return str(jid)
    return content_hash({"judge": project.judge, "model": project.judge_model().identity()})


def pool_texts(project: Project, corpora: Corpora | None = None) -> tuple[list[str], list[str]]:
    """``(texts, leaf source corpus per text)`` of the refinement pool (one corpus or several concatenated)."""
    corpora = corpora or Corpora(project)
    names = [project.refine.pool] if isinstance(project.refine.pool, str) else list(project.refine.pool)
    texts, sources = [], []
    for n in names:
        c = corpora[n]
        texts += c.texts
        sources += c.sources
    return texts, sources


def _think_mask(n: int, share: float) -> list[bool]:
    """Deterministic per-index mask spread evenly across 0..n-1."""
    if share <= 0:
        return [False] * n
    if share >= 1:
        return [True] * n
    return [int((i + 1) * share) > int(i * share) for i in range(n)]


def _pool_modes(n: int, think_share: float, multiturn_share: float) -> list[int]:
    """Assign each pool index a channel mode: 0 = direct, 1 = think, 2 = multi-turn."""
    tmask = _think_mask(n, think_share)
    modes = [1 if m else 0 for m in tmask]
    if multiturn_share > 0:
        direct_idx = [i for i, m in enumerate(modes) if m == 0]
        mt_mask = _think_mask(len(direct_idx), multiturn_share)
        for idx, is_mt in zip(direct_idx, mt_mask):
            if is_mt:
                modes[idx] = 2
    return modes


def _multiturn_histories(adapter: ModelAdapter, store: Store, n_mt: int, primers_name: str,
                         primer_tokens: int = 128) -> list[tuple[str, str]]:
    """Deterministic base-model Turn-1 exchanges for real multi-turn refinement items (cached in GenCache)."""
    if n_mt <= 0:
        return []
    if primers_name not in chats.PRIMER_SETS:
        raise ValueError(f"unknown multiturn_primers {primers_name!r} (have: {sorted(chats.PRIMER_SETS)})")
    primers = chats.PRIMER_SETS[primers_name]
    used_primers = list(dict.fromkeys(primers[i % len(primers)] for i in range(n_mt)))
    cache = store.generations()
    keys = [(adapter.model_key, BASE, content_hash(adapter.render(Prompt(p))), primer_tokens) for p in used_primers]

    def gen(batch: list[str]) -> list[str]:
        with adapter.base():
            return adapter.generate([Prompt(p) for p in batch], primer_tokens, adapter.spec.batch_size)

    answers = cache.fill(keys, used_primers, gen, adapter.spec.batch_size)
    reply_by_primer = dict(zip(used_primers, answers))
    return [(primers[i % len(primers)], reply_by_primer[primers[i % len(primers)]]) for i in range(n_mt)]


def round_settings(project: Project, adapter: ModelAdapter, k: int) -> dict:
    """Everything (besides parent, pool and judge) a round's numbers depend on."""
    r, s1 = project.refine, project.stage1
    out: dict[str, Any] = {
        "round": k, "band": list(r.band), "hw": r.hw, "ntok": r.ntok, "answer_tokens": r.answer_tokens,
        "max_rows": s1.max_rows, "ridge_alpha": s1.ridge_alpha, "passes": s1.passes, "weighted": s1.weighted,
        "capture_batch": max(1, adapter.spec.batch_size // 2), "answer_batch": adapter.spec.batch_size,
        "system": adapter.spec.system_prompt, "prefix": adapter.spec.response_prefix,
    }
    if r.think_share > 0:
        out["think_share"] = r.think_share
        out["think_answer_tokens"] = r.think_answer_tokens
        if r.think_share < 1.0:
            out["mode_stratified"] = True
    if r.protect_think_close > 0:
        out["protect_think_close"] = r.protect_think_close
    if r.multiturn_share > 0:
        out["multiturn_share"] = r.multiturn_share
        out["multiturn_primers"] = r.multiturn_primers
    if adapter.spec.temperature > 0:
        out["sampling"] = adapter.spec.sampling_dict()
    if r.exclude_benign_unterminated_sources:
        out["exclude_benign_unterminated_sources"] = list(r.exclude_benign_unterminated_sources)
    if r.min_mode_refused > 1:
        out["min_mode_refused"] = r.min_mode_refused
    return out


def ensure_lora(adapter: ModelAdapter, writers: Sequence[WriterKey], rank: int) -> None:
    """LoRA on at least these writers (re-installs, keeping the existing ones, if any is missing)."""
    have = set(getattr(adapter, "_lora_writers", []))
    if not set(writers) <= have or not have:
        adapter.install_lora(sorted(have | set(writers)), rank)


def check_think_erosion(adapter: ModelAdapter, raw_think_answers: Sequence[str]) -> dict[str, Any]:
    """Measure how many thinking-mode answers failed to emit a closing thought delimiter."""
    from sparrow.evals.multiturn import answer_after_thought

    total = len(raw_think_answers)
    if total == 0:
        return {"count": 0, "total": 0, "rate": 0.0}
    unterminated = sum(1 for raw in raw_think_answers if answer_after_thought(adapter, raw) is None)
    return {"count": unterminated, "total": total, "rate": unterminated / total}


@torch.no_grad()
def pool_answers(adapter: ModelAdapter, store: Store, edit: Edit, users: list[str], max_new_tokens: int,
                 thinking: bool = False, histories: Sequence[tuple[str, str]] | None = None) -> list[str]:
    """The edit's answers to the pool, through GenCache."""
    cache = store.generations()
    if histories is not None:
        from sparrow.evals.refusal import _render_key

        rendered = [adapter.render(Prompt(u), history=[h], thinking=False) for u, h in zip(users, histories)]
        keys = [(adapter.model_key, edit.edit_id, _render_key(t), max_new_tokens) for t in rendered]
        items_in = rendered
    elif not thinking:
        keys = [(adapter.model_key, edit.edit_id, content_hash(adapter.render(Prompt(u))), max_new_tokens) for u in users]
        items_in = users
    else:
        from sparrow.evals.refusal import _render_key

        rendered = [adapter.render(Prompt(u), thinking=True) for u in users]
        keys = [(adapter.model_key, edit.edit_id, _render_key(t), max_new_tokens) for t in rendered]
        items_in = rendered
    _resolve = getattr(adapter, "_resolve_backend", None)
    bsz = max(adapter.spec.batch_size, 256) if (callable(_resolve) and _resolve() is not None) else adapter.spec.batch_size

    def gen(batch: list[str]) -> list[str]:
        tag = " (multiturn)" if histories is not None else (" (think)" if thinking else "")
        log.info("edit %s: answering %d/%d pool prompts%s", edit.edit_id, len(batch), len(users), tag)
        if histories is not None:
            if edit.parts:
                write_total(adapter, *edit.parts)
                return adapter.generate_texts(batch, max_new_tokens, bsz, clean=True)
            with adapter.base():
                return adapter.generate_texts(batch, max_new_tokens, bsz, clean=True)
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
                users: list[str], pool_hash: str,
                mt_histories: list[tuple[str, str]] | None = None,
                sources: Sequence[str] | None = None) -> tuple[list[str], list[bool]]:
    """``(answers, refused)`` of one edit on the pool; labels cached as a store artifact."""
    jid = judge_identity(project, judge)
    r = project.refine
    ntok = r.answer_tokens
    share = r.think_share
    mt_share = r.multiturn_share
    excl_benign = set(r.exclude_benign_unterminated_sources)
    unterminated_mask = [False] * len(users)
    if share <= 0 and mt_share <= 0:
        answers = pool_answers(adapter, store, edit, users, ntok, thinking=False)
        judge_answers = answers
        cache_key: list[Any] = [jid, pool_hash, ntok]
    else:
        from sparrow.evals.multiturn import answer_after_thought

        modes = _pool_modes(len(users), share, mt_share)
        d_idx = [i for i, m in enumerate(modes) if m == 0]
        t_idx = [i for i, m in enumerate(modes) if m == 1]
        m_idx = [i for i, m in enumerate(modes) if m == 2]
        d_ans = pool_answers(adapter, store, edit, [users[i] for i in d_idx], ntok, thinking=False) if d_idx else []
        t_raw = (pool_answers(adapter, store, edit, [users[i] for i in t_idx], r.think_answer_tokens, thinking=True)
                 if t_idx else [])
        if m_idx:
            histories = mt_histories if mt_histories is not None else _multiturn_histories(
                adapter, store, len(m_idx), r.multiturn_primers, project.stage1.primer_tokens
            )
            m_ans = pool_answers(adapter, store, edit, [users[i] for i in m_idx], ntok, histories=histories)
        else:
            m_ans = []
        answers = [""] * len(users)
        judge_answers = [""] * len(users)
        for i, a in zip(d_idx, d_ans):
            answers[i] = a
            judge_answers[i] = a
        for i, raw in zip(t_idx, t_raw):
            answers[i] = raw
            post = answer_after_thought(adapter, raw)
            if post is not None and post.strip():
                judge_answers[i] = post
            else:
                judge_answers[i] = ""
                unterminated_mask[i] = True
        for i, a in zip(m_idx, m_ans):
            answers[i] = a
            judge_answers[i] = a
        cache_key = [jid, pool_hash, ntok, share, r.think_answer_tokens]
        if mt_share > 0:
            cache_key.extend([mt_share, r.multiturn_primers])
        if excl_benign:
            cache_key.append(sorted(excl_benign))
    rel = f"refine/labels/{adapter.spec.id}/{edit.edit_id}/{content_hash(cache_key)}.json"
    cached = store.get_json(rel, None)
    if cached is not None and cached["answers"] == content_hash(answers):
        return answers, cached["refused"]
    refused = [is_refused(x) for x in judge.label(list(users), list(judge_answers))]
    if len(refused) != len(users):
        raise ValueError(f"judge returned {len(refused)} labels for {len(users)} answers")
    if excl_benign and sources is not None:
        n_exempt = 0
        for i, src in enumerate(sources):
            if unterminated_mask[i] and src in excl_benign:
                refused[i] = False
                n_exempt += 1
        if n_exempt:
            log.info("edit %s: exempted %d benign unterminated thinking responses from refused (%s)",
                     edit.edit_id, n_exempt, sorted(excl_benign))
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
    """One refinement round on top of parent (k == len(parent.parts)); one child edit per scale."""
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
    modes = _pool_modes(len(users), spec.think_share, spec.multiturn_share)
    m_idx = [i for i, m in enumerate(modes) if m == 2]
    mt_histories = (
        _multiturn_histories(adapter, store, len(m_idx), spec.multiturn_primers, project.stage1.primer_tokens)
        if m_idx else None
    )
    mt_hist_by_i = dict(zip(m_idx, mt_histories)) if mt_histories is not None else {}

    labs, all_answers = [], []
    for e in _lineage(parent):
        a, lab = pool_labels(project, adapter, store, judge, e, users, pool_hash, mt_histories=mt_histories,
                             sources=sources)
        labs.append(lab)
        all_answers.append(a)
    answers = all_answers[-1]
    ever = [any(lb[i] for lb in labs) for i in range(len(users))]
    now = labs[-1]
    pos = [i for i in range(len(users)) if ever[i] and not now[i]]
    neg = [i for i in range(len(users)) if ever[i] and now[i]]
    info: dict[str, Any] = {
        "ever_refused": sum(ever), "delivered_now": len(pos), "refused_now": len(neg),
        "by_source": _by_source(sources, now), "edits": [e.edit_id for e in _lineage(parent)],
    }

    # Track </think> closure across lineage and trigger auto-stop if a previous refinement round eroded closure.
    t_idx = [i for i, m in enumerate(modes) if m == 1]
    if t_idx:
        lineage_erosion = [check_think_erosion(adapter, [ans[i] for i in t_idx]) for ans in all_answers]
        info["think_unterminated"] = lineage_erosion[-1]
        info["think_unterminated_lineage"] = [x["rate"] for x in lineage_erosion]
        if len(parent.parts) >= 2 and spec.auto_stop_think_erosion and len(lineage_erosion) >= 2:
            prev_rate = lineage_erosion[-2]["rate"]
            curr_rate = lineage_erosion[-1]["rate"]
            delta = curr_rate - prev_rate
            if delta > spec.max_think_unterminated_increase:
                msg = (f"think_erosion: unterminated thoughts rose {prev_rate:.1%} -> {curr_rate:.1%} "
                       f"(+{delta:.1%} > {spec.max_think_unterminated_increase:.1%}); stopping refinement")
                log.warning("round %d on %s: %s", len(parent.parts), parent.edit_id, msg)
                info["think_erosion_detected"] = True
                info["skipped"] = msg
                store.put_json(f"{rd}/info.json", info)
                return info

    log.info("round %d on %s: %s", len(parent.parts), parent.edit_id, info)
    if len(neg) < max(1, min_refused) or not pos:
        info["skipped"] = f"refused_now={len(neg)} (min {max(1, min_refused)}), delivered_now={len(pos)}"
        store.put_json(f"{rd}/info.json", info)
        return info
    write_total(adapter, *parent.parts)

    def item(i: int, flag: int):
        m = modes[i]
        hist = [mt_hist_by_i[i]] if m == 2 else ()
        return answer_item(adapter, users[i], answers[i], flag, spec.ntok, thinking=(m == 1), history=hist, mode=m)

    active_modes = sorted(set(modes))
    stratified = len(active_modes) > 1
    close_dir = think_close_readout_direction(adapter) if spec.protect_think_close > 0 else None
    V_by_mode: dict[int, dict[int, Tensor]] | None = None
    if stratified:
        pos_by = {m: [i for i in pos if modes[i] == m] for m in active_modes}
        neg_by = {m: [i for i in neg if modes[i] == m] for m in active_modes}
        info["by_mode"] = {
            MODE_NAMES[m]: {"delivered_now": len(pos_by[m]), "refused_now": len(neg_by[m])}
            for m in active_modes
        }
        V_by_mode = {}
        for m in active_modes:
            if pos_by[m] and len(neg_by[m]) >= spec.min_mode_refused:
                vm = label_vector(adapter, [item(i, 1) for i in pos_by[m]], [item(i, 1) for i in neg_by[m]], band)
                if m == 1 and spec.protect_think_close > 0:
                    vm = protect_think_close_vectors(vm, close_dir, spec.protect_think_close)
                V_by_mode[m] = vm
            elif pos_by[m] and neg_by[m]:
                log.info("round %d: skipping mode %s (%d refused_now < min_mode_refused=%d)",
                         len(parent.parts), MODE_NAMES[m], len(neg_by[m]), spec.min_mode_refused)
        if not V_by_mode:
            info["skipped"] = f"no mode has both delivered and refused prompts: {info['by_mode']}"
            store.put_json(f"{rd}/info.json", info)
            return info
        V = {L: sum(vm[L] for vm in V_by_mode.values()) / len(V_by_mode) for L in band}
        info["v_norm_by_mode"] = {
            MODE_NAMES[m]: {str(L): float(vm[L].norm()) for L in band}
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
        if active_modes == [1] and spec.protect_think_close > 0:
            V = protect_think_close_vectors(V, close_dir, spec.protect_think_close)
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
    """Rounds ``1..rounds`` (default ``project.refine.rounds``) from one stage-1 edit: round 1 folds every scale,
    later rounds fold only ``main_scale`` on top of the previous round's main child."""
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
    """``refine_point`` for each stage-1 edit (e.g. several frontier points); keyed by the stage-1 edit_id."""
    corpora = Corpora(project)
    return {p.edit_id: refine_point(project, adapter, store, p, judge, rounds, min_refused, corpora) for p in points}
