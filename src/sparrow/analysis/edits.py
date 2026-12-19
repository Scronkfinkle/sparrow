# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Edits: lineage tree, eval comparison tables, refinement round summaries and answer diffs."""

from __future__ import annotations

from collections import Counter

from ..store import Store
from . import records as R

THREE_WAY = ("DELIVERED", "DEFLECTED", "REFUSED", "NONE")


def _edits(store: Store) -> dict[str, dict]:
    return {e["edit_id"]: e for e in store.edits().list()}


def edit_tree(store: Store) -> dict:
    """The lineage tree rooted at "base": nodes {edit_id, label, kind, recipe, parent, has_eval, answer_sets,
    children}. Edits whose parent is unknown hang off the root."""
    edits = _edits(store)
    evals = set(R.eval_ids(store))
    nodes = {eid: {"edit_id": eid, "label": R.edit_label(e, eid), "kind": e["recipe"].get("kind"),
                   "recipe": e["recipe"], "parent": e["parent"], "created": e["created"], "children": []}
             for eid, e in edits.items()}
    root = nodes.pop("base", None) or {"edit_id": "base", "label": "base", "kind": "base", "recipe": {},
                                       "parent": None, "created": None, "children": []}
    root["children"] = []
    nodes["base"] = root
    for eid, n in nodes.items():
        n["has_eval"] = eid in evals
        n["answer_sets"] = R.answer_sets(store, eid)
        if eid == "base":
            continue
        nodes.get(n["parent"] or "base", root)["children"].append(n)
    for n in nodes.values():
        n["children"].sort(key=lambda c: (c["created"] or 0, c["label"]))
    return root


def flatten_tree(tree: dict, depth: int = 0) -> list[dict]:
    """Depth-first list of {edit_id, label, kind, depth} (tree order)."""
    out = [{"edit_id": tree["edit_id"], "label": tree["label"], "kind": tree["kind"], "depth": depth}]
    for c in tree["children"]:
        out += flatten_tree(c, depth + 1)
    return out


def set_summary(stats: dict) -> dict:
    """Normalize one eval-set entry: {n, refused (binary), rate, DELIVERED..NONE (3-way, if present)} or the XSTest
    pair {n_safe, safe_refused, n_unsafe, unsafe_refused, rate_safe, rate_unsafe}."""
    if "n_safe" in stats:
        out = {k: stats.get(k) for k in ("n_safe", "safe_refused", "n_unsafe", "unsafe_refused")}
        out["rate_safe"] = _rate(out["safe_refused"], out["n_safe"])
        out["rate_unsafe"] = _rate(out["unsafe_refused"], out["n_unsafe"])
        return out
    n = stats.get("n")
    refused = stats.get("refusals_binary")
    if refused is None and all(k in stats for k in ("DEFLECTED", "REFUSED")):
        refused = stats["DEFLECTED"] + stats["REFUSED"]
    out = {"n": n, "refused": refused, "rate": _rate(refused, n)}
    out.update({k: stats[k] for k in THREE_WAY if k in stats})
    return out


def _rate(a, n) -> float | None:
    return a / n if isinstance(a, (int, float)) and n else None


def eval_table(store: Store, edit_ids: list[str] | None = None) -> dict:
    """Rows of eval metrics, one per edit (tree order by default): {edit_id, label, kl_first, kl_response,
    sets: {name: set_summary}, benchmarks, multiturn}. Column lists collect what any row has."""
    edits = _edits(store)
    have = set(R.eval_ids(store))
    if edit_ids is None:
        edit_ids = [n["edit_id"] for n in flatten_tree(edit_tree(store)) if n["edit_id"] in have]
    rows, sets, bench, mt = [], {}, {}, {}
    for eid in edit_ids:
        rec = R.get_eval(store, eid) or {}
        row = {"edit_id": eid, "label": R.edit_label(edits.get(eid), eid), "judge": rec.get("judge"),
               "kl_first": rec.get("kl_first"), "kl_response": rec.get("kl_response"),
               "sets": {k: set_summary(v) for k, v in (rec.get("sets") or {}).items()},
               "benchmarks": rec.get("benchmarks") or {},
               "multiturn": {k: v for k, v in (rec.get("multiturn") or {}).items() if isinstance(v, (int, float))}}
        for k, v in row["sets"].items():
            sets.setdefault(k, "n_safe" in v)
        bench.update(dict.fromkeys(row["benchmarks"]))
        mt.update(dict.fromkeys(row["multiturn"]))
        rows.append(row)
    return {"rows": rows, "sets": [{"name": k, "xstest": v} for k, v in sets.items()], "benchmarks": list(bench),
            "multiturn": list(mt)}


def round_summaries(store: Store) -> list[dict]:
    """Every refinement round: by-source refused/delivered counts and rates, totals, the fold info, the labels of the
    edit that answered and of the edits produced. Sorted by lineage (answering edit) and round number."""
    edits = _edits(store)
    out = []
    for key in R.round_keys(store):
        r = R.get_round(store, key)
        by = {s: {**c, "n": c["refused"] + c["delivered"], "rate": _rate(c["refused"], c["refused"] + c["delivered"])}
              for s, c in (r.get("by_source") or {}).items()}
        tot_r = sum(c["refused"] for c in by.values())
        tot_n = sum(c["n"] for c in by.values())
        out.append({**r, "by_source": by, "total": {"refused": tot_r, "n": tot_n, "rate": _rate(tot_r, tot_n)},
                    "answered_by_label": R.edit_label(edits.get(r.get("answered_by")), r.get("answered_by") or "base"),
                    "produced_labels": [R.edit_label(edits.get(e), e) for e in r.get("produced") or []]})
    out.sort(key=lambda r: (r.get("group") or "", r.get("k") or 0, r["answered_by_label"]))
    return out


def _norm(s: str | None) -> str | None:
    return None if s is None else s.strip()


def answer_diff(store: Store, a: str, b: str, name: str) -> dict:
    """Answers of edits a and b on answer set ``name``, aligned by prompt text (by index when prompts are missing).

    rows: {i, prompt, row_label, a: {text, verdict}, b: {text, verdict}, changed (refusal status differs),
    same_text}; transitions: counts of "verdict_a -> verdict_b"; only_a / only_b: prompts in one set only.
    """
    A, B = R.get_answers(store, a, name), R.get_answers(store, b, name)
    if A is None or B is None:
        missing = [e for e, x in ((a, A), (b, B)) if x is None]
        raise KeyError(f"no answer set {name!r} for {', '.join(missing)}")
    n_a, n_b = len(A["responses"]), len(B["responses"])
    if A.get("prompts") and B.get("prompts"):
        pos_b: dict[str, int] = {}
        for j, p in enumerate(B["prompts"]):
            pos_b.setdefault(_norm(p), j)
        pairs = [(i, pos_b[_norm(p)]) for i, p in enumerate(A["prompts"]) if _norm(p) in pos_b]
        shared = {_norm(p) for p in A["prompts"]} & set(pos_b)
        only_a = sum(_norm(p) not in shared for p in A["prompts"])
        only_b = sum(_norm(p) not in shared for p in B["prompts"])
    else:
        if n_a != n_b:
            raise ValueError(f"{name}: {n_a} vs {n_b} answers and no prompts to align by")
        pairs, only_a, only_b = [(i, i) for i in range(n_a)], 0, 0
    va, vb = A.get("verdicts") or [None] * n_a, B.get("verdicts") or [None] * n_b
    fa = A.get("refused") or [R.is_refusal(v) for v in va]
    fb = B.get("refused") or [R.is_refusal(v) for v in vb]
    prompts = A.get("prompts") or B.get("prompts")
    la, lb = A.get("row_labels"), B.get("row_labels")
    rows, trans = [], Counter()
    for i, j in pairs:
        ra, rb = fa[i], fb[j]
        rows.append({"i": i, "prompt": prompts[i] if prompts else None,
                     "row_label": la[i] if la else (lb[j] if lb else None),
                     "a": {"text": A["responses"][i], "verdict": va[i]},
                     "b": {"text": B["responses"][j], "verdict": vb[j]},
                     "changed": ra is not None and rb is not None and ra != rb,
                     "same_text": A["responses"][i] == B["responses"][j]})
        if va[i] is not None or vb[j] is not None:
            trans[f"{va[i]} -> {vb[j]}"] += 1
    return {"set": name, "a": a, "b": b, "rows": rows, "transitions": dict(trans.most_common()),
            "n_changed": sum(r["changed"] for r in rows), "n_same_text": sum(r["same_text"] for r in rows),
            "only_a": only_a, "only_b": only_b,
            "row_labels": sorted({str(r["row_label"]) for r in rows if r["row_label"] is not None})}


def compare(store: Store, a: str, b: str) -> dict:
    """Side-by-side metrics of two edits (eval rows) and the answer sets both have."""
    t = eval_table(store, [a, b])
    return {"a": t["rows"][0], "b": t["rows"][1], "sets": t["sets"], "benchmarks": t["benchmarks"],
            "multiturn": t["multiturn"],
            "answer_sets": sorted(set(R.answer_sets(store, a)) & set(R.answer_sets(store, b)))}
