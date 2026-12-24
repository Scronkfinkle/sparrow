# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Edits: lineage tree, eval comparison tables, refinement round summaries and answer diffs."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from ..models import chats
from ..store import Store
from . import records as R

if TYPE_CHECKING:
    from ..config import Project

THREE_WAY = ("DELIVERED", "DEFLECTED", "REFUSED", "NONE")
PRIMER_META = [{"label": f"P{i + 1}", "prompt": q} for i, q in enumerate(chats.TEST_PRIMERS)] + [
    {"label": "ctrl", "prompt": chats.TEST_CONTROL_PRIMER}
]


def _edits(store: Store) -> dict[str, dict]:
    return {e["edit_id"]: e for e in store.edits().list()}


def edit_tree(store: Store) -> dict:
    """The lineage tree rooted at "base": nodes {edit_id, label, kind, recipe, parent, study, has_eval, answer_sets,
    children}. Edits whose parent is unknown hang off the root."""
    edits = _edits(store)
    trials = R.edit_trials(store)
    studies = R.edit_studies(store)
    evals = set(R.eval_ids(store))
    nodes = {eid: {"edit_id": eid, "label": R.edit_label(e, eid, trials.get(eid)), "kind": e["recipe"].get("kind"),
                   "recipe": e["recipe"], "parent": e["parent"], "created": e["created"],
                   "study": studies.get(eid) or e["recipe"].get("study"), "children": []}
             for eid, e in edits.items()}
    root = nodes.pop("base", None) or {"edit_id": "base", "label": "base", "kind": "base", "recipe": {},
                                       "parent": None, "created": None, "study": None, "children": []}
    root["children"] = []
    nodes["base"] = root
    for eid, n in nodes.items():
        n["has_eval"] = eid in evals
        n["answer_sets"] = R.answer_sets(store, eid)
        if eid in evals:
            rec = R.get_eval(store, eid) or {}
            n["has_bench"] = bool(rec.get("benchmarks"))
            n["has_mt"] = bool(rec.get("multiturn"))
        else:
            n["has_bench"] = False
            n["has_mt"] = False
        if n["kind"] == "dial":
            n["dial"] = R.get_dial(store, eid)
        if eid == "base":
            continue
        nodes.get(n["parent"] or "base", root)["children"].append(n)
    # Propagate study id from stage-1 parents down to refined descendants
    def _propagate(node: dict, inherited: str | None) -> None:
        sid = node.get("study") or inherited
        if node["edit_id"] != "base":
            node["study"] = sid
        for c in node["children"]:
            _propagate(c, sid)
    _propagate(root, None)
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
    """Rows of eval metrics, one per edit (tree order by default): {edit_id, label, study, kl_first, kl_response,
    sets: {name: set_summary}, benchmarks, multiturn}. Column lists collect what any row has."""
    edits = _edits(store)
    trials = R.edit_trials(store)
    have = set(R.eval_ids(store))
    tree = edit_tree(store)
    study_of: dict[str, str | None] = {}
    def _collect_study(n: dict) -> None:
        study_of[n["edit_id"]] = n.get("study")
        for c in n["children"]:
            _collect_study(c)
    _collect_study(tree)
    if edit_ids is None:
        edit_ids = [n["edit_id"] for n in flatten_tree(tree) if n["edit_id"] in have]
    rows, sets, bench, mt = [], {}, {}, {}
    for eid in edit_ids:
        rec = R.get_eval(store, eid) or {}
        mt_raw = rec.get("multiturn") or {}
        by_p = mt_raw.get("kl_mt_by_primer")
        row = {"edit_id": eid, "label": R.edit_label(edits.get(eid), eid, trials.get(eid)),
               "study": study_of.get(eid), "judge": rec.get("judge"),
               "kl_first": rec.get("kl_first"), "kl_response": rec.get("kl_response"),
               "sets": {k: set_summary(v) for k, v in (rec.get("sets") or {}).items()},
               "benchmarks": rec.get("benchmarks") or {},
               "multiturn": {k: v for k, v in mt_raw.items() if isinstance(v, (int, float))},
               "multiturn_by_primer": list(by_p) if isinstance(by_p, list) else None}
        for k, v in row["sets"].items():
            sets.setdefault(k, "n_safe" in v)
        bench.update(dict.fromkeys(row["benchmarks"]))
        mt.update(dict.fromkeys(row["multiturn"]))
        rows.append(row)
    return {"rows": rows, "sets": [{"name": k, "xstest": v} for k, v in sets.items()], "benchmarks": list(bench),
            "multiturn": list(mt), "primers": PRIMER_META}


def dial_summaries(store: Store) -> list[dict]:
    """Every registered policy-dial edit with its manifest KL and realised sigma shift, sorted by delta."""
    out = []
    for e in store.edits().list():
        rec = e["recipe"]
        if rec.get("kind") != "dial":
            continue
        eid = e["edit_id"]
        d = R.get_dial(store, eid) or {}
        params = d.get("params") or rec.get("params") or {}
        out.append({"edit_id": eid, "label": R.edit_label(e, eid), "params": params,
                    "kl_first": d.get("kl_first"), "sigma_shift": d.get("sigma_shift")})
    out.sort(key=lambda x: (x["params"].get("tau", 0.3), x["params"].get("delta", 0.0), x["edit_id"]))
    return out


def _agg_refusals(row: dict) -> tuple[int, int, float | None, float | None, float | None]:
    ref, tot = 0, 0
    xs_safe, xs_unsafe = None, None
    for s in row["sets"].values():
        if "n_safe" in s:
            xs_safe, xs_unsafe = s.get("rate_safe"), s.get("rate_unsafe")
        elif isinstance(s.get("refused"), (int, float)) and s.get("n"):
            ref += int(s["refused"])
            tot += int(s["n"])
    return ref, tot, _rate(ref, tot), xs_safe, xs_unsafe


def project_summary(store: Store, project: Project | None = None, pid: str | None = None) -> dict:
    """Fast per-project headline metrics (does not parse Optuna journals) for the multi-project overview."""
    ev = eval_table(store)
    edits_list = store.edits().list()
    edits_by_id = {e["edit_id"]: e for e in edits_list}
    base_row = next((r for r in ev["rows"] if r["edit_id"] == "base"), None)
    non_base = [r for r in ev["rows"] if r["edit_id"] != "base" and r["sets"]]
    max_sets = max((len(r["sets"]) for r in non_base), default=0)
    cands = [r for r in non_base if len(r["sets"]) >= max(1, (max_sets + 1) // 2)]

    def _score(r: dict) -> tuple:
        _, _, rate, _, _ = _agg_refusals(r)
        kl1 = r["kl_first"] if isinstance(r["kl_first"], (int, float)) else 9e9
        klr = r["kl_response"] if isinstance(r["kl_response"], (int, float)) else 9e9
        return (rate if rate is not None else 9e9, kl1, klr, r["label"])

    best_row = min(cands, key=_score) if cands else None

    def _pack(r: dict | None, base_bench: dict | None = None) -> dict | None:
        if r is None:
            return None
        ref, tot, rate, xs_s, xs_u = _agg_refusals(r)
        rec = (edits_by_id.get(r["edit_id"]) or {}).get("recipe") or {}
        b_deltas = [r["benchmarks"][k] - base_bench[k] for k in r["benchmarks"]
                    if base_bench and k in base_bench and isinstance(r["benchmarks"][k], (int, float))
                    and isinstance(base_bench[k], (int, float))]
        return {"edit_id": r["edit_id"], "label": r["label"], "kind": rec.get("kind"),
                "kl_first": r["kl_first"], "kl_response": r["kl_response"],
                "refused": ref, "n": tot, "refusal_rate": rate, "xstest_safe": xs_s, "xstest_unsafe": xs_u,
                "sets": r["sets"], "benchmarks": r["benchmarks"], "multiturn": r["multiturn"],
                "multiturn_by_primer": r["multiturn_by_primer"],
                "bench_delta_mean": (sum(b_deltas) / len(b_deltas)) if b_deltas else None}

    base_bench = base_row["benchmarks"] if base_row else None
    model_id = project.subject.id if project is not None else (pid or store.root.name)
    model_path = project.subject.path if project is not None else None
    judge_str = (f"self ({project.subject.id})" if project.judge.model == "self" else project.judge.model) if project is not None else None
    return {
        "id": pid or store.root.name,
        "model": model_id,
        "model_path": model_path,
        "judge": judge_str,
        "root": str(store.root),
        "has_config": project is not None,
        "has_corpora": project is not None or store.exists("runs/corpora/summary.json"),
        "counts": {"studies": len(R.study_ids(store)), "edits": sum(e["edit_id"] != "base" for e in edits_list),
                   "evals": len(ev["rows"]), "rounds": len(R.round_keys(store)), "axis": len(R.axis_names(store))},
        "base": _pack(base_row),
        "best_edit": _pack(best_row, base_bench),
        "sets": ev["sets"],
    }


def round_summaries(store: Store) -> list[dict]:
    """Every refinement round: by-source refused/delivered counts and rates, totals, the fold info, the labels of the
    edit that answered and of the edits produced. Sorted by lineage (answering edit) and round number."""
    edits = _edits(store)
    trials = R.edit_trials(store)
    out = []
    for key in R.round_keys(store):
        r = R.get_round(store, key)
        by = {s: {**c, "n": c["refused"] + c["delivered"], "rate": _rate(c["refused"], c["refused"] + c["delivered"])}
              for s, c in (r.get("by_source") or {}).items()}
        tot_r = sum(c["refused"] for c in by.values())
        tot_n = sum(c["n"] for c in by.values())
        ans = r.get("answered_by") or "base"
        out.append({**r, "by_source": by, "total": {"refused": tot_r, "n": tot_n, "rate": _rate(tot_r, tot_n)},
                    "answered_by_label": R.edit_label(edits.get(ans), ans, trials.get(ans)),
                    "produced_labels": [R.edit_label(edits.get(e), e, trials.get(e)) for e in r.get("produced") or []]})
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
            k = _norm(p)
            if k is not None:
                pos_b.setdefault(k, j)
        pairs = []
        matched_b: set[int] = set()
        only_a = 0
        for i, p in enumerate(A["prompts"]):
            k = _norm(p)
            j = pos_b.get(k) if k is not None else None
            if j is not None:
                pairs.append((i, j))
                matched_b.add(j)
            else:
                only_a += 1
        only_b = n_b - len(matched_b)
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
