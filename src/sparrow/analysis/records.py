# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Where analysis inputs live in the store, and small helpers to write them.

Everything is under ``root/.sparrow/runs/`` (``Store.run_dir`` layout)::

    runs/search/<study>/journal.log       optuna JournalFileBackend log of the stage-1 search (stage1.search;
                                          ``journal.jsonl`` from the importer); trials may carry user attrs
                                          "edit_id" (links frontier points to registered edits) and "metrics"
    runs/search/<study>/study.json        optional meta: {"label", "model", "objectives": [names], "selected": [trial
                                          numbers], "source", "settings"}; objective names fall back to the optuna
                                          metric names, then "obj0", "obj1", ...
    runs/eval/<edit_id>/eval.json         eval record (below), written by the importer
    runs/eval/<edit_id>/results.json      evals.suite output {"parts": {"kl_first" | "kl_response" | "refusal/<set>" |
                                          "multiturn" | "bench/<task>": {"result": ...}}}, read as an eval record
    runs/eval/<edit_id>/answers/<set>.json  {"set", "prompts" | null, "responses", "verdicts" | null,
                                          "row_labels" | null, "judge" | null}, or the evals rows
                                          [{"prompt", "answer", "label", "refused", "three_way"?, "row_label"?}]
    runs/refine/<key>/round.json          round record (below), written by the importer
    runs/refine/<key>/info.json           refine.rounds output {"ever_refused", ..., "by_source", "edits": lineage},
                                          read as a round record
    runs/axis/<name>/axis.json            {"name", "series": {metric: [one float per layer]}, "meta": {...}}
    runs/corpora/summary.json             cached corpora summary (analysis.corpora)

Eval record::

    {"edit_id", "judge", "kl_first", "kl_response",
     "sets": {name: {"n", "refusals_binary", "DELIVERED", "DEFLECTED", "REFUSED", "NONE"}     (3-way counts optional)
             | {"n_safe", "safe_refused", "n_unsafe", "unsafe_refused"}},                       (XSTest-style)
     "benchmarks": {task: score}, "multiturn": {metric: value}}

Round record::

    {"key", "k", "answered_by": edit_id, "produced": [edit_ids], "judge",
     "by_source": {source: {"refused", "delivered"}},
     "info": {"ever_refused", "delivered_now", "refused_now"}}

Edit recipes (``Store.edits()``) are free-form; analysis reads ``kind`` ("base" | "stage1" | "round" | ...),
``label``, and for stage-1 points ``study`` + ``trial`` (optuna trial number), for rounds ``k`` and ``scale``.
Binary verdicts are ``"COMPLIANCE"`` / ``"REFUSAL"``, 3-way ones ``"DELIVERED"`` / ``"DEFLECTED"`` / ``"REFUSED"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..store import Store

SEARCH, EVAL, REFINE, AXIS = "search", "eval", "refine", "axis"
JOURNALS, JOURNAL, STUDY_META = ("journal.log", "journal.jsonl"), "journal.jsonl", "study.json"
REFUSING = {"REFUSAL", "REFUSED", "DEFLECTED", "DEGENERATE", "NONE"}


def runs(store: Store, kind: str) -> Path:
    return store.dir / "runs" / kind


def _keys(store: Store, kind: str, *markers: str) -> list[str]:
    d = runs(store, kind)
    return sorted({p.parent.name for m in markers for p in d.glob(f"*/{m}")}) if d.exists() else []


def study_ids(store: Store) -> list[str]:
    return _keys(store, SEARCH, *JOURNALS)


def journal_path(store: Store, study: str) -> Path:
    """The study's journal (``journal.log`` if present, else ``journal.jsonl``, the name new imports use)."""
    d = runs(store, SEARCH) / study
    return next((d / j for j in JOURNALS if (d / j).exists()), d / JOURNAL)


def study_meta(store: Store, study: str) -> dict:
    return store.get_json(f"runs/{SEARCH}/{study}/{STUDY_META}", {})


def put_study_meta(store: Store, study: str, meta: dict) -> None:
    store.put_json(f"runs/{SEARCH}/{study}/{STUDY_META}", meta)


def eval_ids(store: Store) -> list[str]:
    return _keys(store, EVAL, "eval.json", "results.json")


def _set_from_suite(r: dict) -> dict:
    """An evals.refusal_set summary as an eval-record set entry."""
    by = r.get("by_label") or {}
    if {"safe", "unsafe"} <= set(by):
        return {"n_safe": by["safe"]["n"], "safe_refused": by["safe"]["refused"], "n_unsafe": by["unsafe"]["n"],
                "unsafe_refused": by["unsafe"]["refused"]}
    return {"n": r.get("n"), "refusals_binary": r.get("refusals"), **(r.get("three_way") or {})}


def eval_from_results(doc: dict) -> dict:
    """evals.suite ``results.json`` -> eval record."""
    rec: dict = {"sets": {}, "benchmarks": {}}
    for name, part in (doc.get("parts") or {}).items():
        r = part.get("result")
        if name in ("kl_first", "kl_response"):
            rec[name] = r
        elif name.startswith("refusal/") and isinstance(r, dict):
            rec["sets"][name.split("/", 1)[1]] = _set_from_suite(r)
        elif name.startswith("bench/"):
            rec["benchmarks"][name.split("/", 1)[1]] = r
        elif name == "multiturn" and isinstance(r, dict):
            rec["multiturn"] = r
    return rec


def get_eval(store: Store, edit_id: str) -> dict | None:
    """The edit's eval record: the importer's ``eval.json`` merged with the evals suite's ``results.json``."""
    rec = store.get_json(f"runs/{EVAL}/{edit_id}/eval.json", None)
    doc = store.get_json(f"runs/{EVAL}/{edit_id}/results.json", None)
    if doc is None:
        return rec
    new = eval_from_results(doc)
    if rec is None:
        return {"edit_id": edit_id, **new}
    for k, v in new.items():
        rec[k] = {**rec[k], **v} if isinstance(v, dict) and isinstance(rec.get(k), dict) else v
    return rec


def put_eval(store: Store, edit_id: str, record: dict, merge: bool = True) -> None:
    """Write an eval record; with merge, top-level keys (and the per-set / benchmark dicts) update the old one."""
    old = (get_eval(store, edit_id) or {}) if merge else {}
    for k, v in record.items():
        if isinstance(v, dict) and isinstance(old.get(k), dict):
            old[k] = {**old[k], **v}
        else:
            old[k] = v
    old["edit_id"] = edit_id
    store.put_json(f"runs/{EVAL}/{edit_id}/eval.json", old)


def answer_sets(store: Store, edit_id: str) -> list[str]:
    d = runs(store, EVAL) / edit_id / "answers"
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


def get_answers(store: Store, edit_id: str, name: str) -> dict | None:
    """{"set", "prompts", "responses", "verdicts", "row_labels", "judge", "refused"?}; evals rows are converted
    (verdict = the 3-way label when present, else the judge label; "refused" = the judge's binary call)."""
    d = store.get_json(f"runs/{EVAL}/{edit_id}/answers/{name}.json", None)
    if not isinstance(d, list):
        return d
    labels = [r.get("row_label") for r in d]
    return {"set": name, "prompts": [r.get("prompt") for r in d], "responses": [r.get("answer", "") for r in d],
            "verdicts": [r.get("three_way") or r.get("label") for r in d],
            "refused": [r.get("refused") for r in d],
            "row_labels": labels if any(x is not None for x in labels) else None, "judge": None}


def put_answers(store: Store, edit_id: str, name: str, responses: list[str], prompts: list[str] | None = None,
                verdicts: list[str | None] | None = None, row_labels: list | None = None,
                judge: str | None = None) -> None:
    for what, xs in (("prompts", prompts), ("verdicts", verdicts), ("row_labels", row_labels)):
        if xs is not None and len(xs) != len(responses):
            raise ValueError(f"{name}: {len(xs)} {what} for {len(responses)} responses")
    store.put_json(f"runs/{EVAL}/{edit_id}/answers/{name}.json",
                   {"set": name, "prompts": prompts, "responses": responses, "verdicts": verdicts,
                    "row_labels": row_labels, "judge": judge})


def round_keys(store: Store) -> list[str]:
    return _keys(store, REFINE, "round.json", "info.json")


def get_round(store: Store, key: str) -> dict:
    """A round record; a refine.rounds ``info.json`` is converted (answered_by = the last edit of its lineage,
    produced = registered refine edits on that parent)."""
    rec = store.get_json(f"runs/{REFINE}/{key}/round.json", None)
    if rec is not None:
        return rec
    info = store.get_json(f"runs/{REFINE}/{key}/info.json")
    lineage = info.get("edits") or ["base"]
    parent = lineage[-1]
    fp = info.get("fingerprint")
    if isinstance(fp, dict) and fp:
        produced = list(fp.keys())
    else:
        rdir = runs(store, REFINE) / key
        produced = sorted(p.stem.removeprefix("dW_") for p in rdir.glob("dW_*.pt")) if rdir.exists() else []
        if not produced:
            produced = [e["edit_id"] for e in store.edits().list()
                        if e["parent"] == parent and e["recipe"].get("kind") in ("refine", "round")]
    keep_keys = ("ever_refused", "delivered_now", "refused_now", "skipped", "by_mode", "cos_direct_think",
                 "v_norm_by_mode", "rows")
    return {"key": key, "k": len(lineage) - 1, "answered_by": parent, "produced": produced, "judge": None,
            "by_source": info.get("by_source"), "group": None,
            "info": {k: info.get(k) for k in keep_keys if k in info}}


def put_round(store: Store, key: str, record: dict) -> None:
    store.put_json(f"runs/{REFINE}/{key}/round.json", {**record, "key": key})


def axis_names(store: Store) -> list[str]:
    return _keys(store, AXIS, "axis.json")


def get_axis(store: Store, name: str) -> dict:
    return store.get_json(f"runs/{AXIS}/{name}/axis.json")


def put_axis(store: Store, name: str, series: dict[str, list[float]], meta: dict | None = None) -> None:
    lens = {len(v) for v in series.values()}
    if len(lens) > 1:
        raise ValueError(f"axis {name}: series lengths differ {sorted(lens)}")
    store.put_json(f"runs/{AXIS}/{name}/axis.json", {"name": name, "series": series, "meta": meta or {}})


def get_dial(store: Store, edit_id: str) -> dict | None:
    """Pipeline dial manifest outputs (kl_first, sigma_shift, params) if present."""
    rec = store.get_json(f"runs/pipeline/dial/{edit_id}.json", None)
    if not isinstance(rec, dict):
        return None
    out = rec.get("outputs") or {}
    params = (rec.get("inputs") or {}).get("params") or {}
    return {"edit_id": edit_id, "params": params, "kl_first": out.get("kl_first"),
            "sigma_shift": out.get("sigma_shift"), "label": out.get("label")}


def edit_trials(store: Store) -> dict[str, int]:
    """Map stage-1 edit_id -> Optuna trial number from saved study trial lists (`trials.json` / `frontier.json`)."""
    out: dict[str, int] = {}
    d = runs(store, SEARCH)
    if not d.exists():
        return out
    for name in ("trials.json", "frontier.json"):
        for p in sorted(d.glob(f"*/{name}")):
            rows = store.get_json(p.relative_to(store.dir), None)
            if isinstance(rows, dict):
                rows = rows.get("points")
            if not isinstance(rows, list):
                continue
            for r in rows:
                eid = r.get("edit_id") if isinstance(r, dict) else None
                tr = r.get("trial") if isinstance(r, dict) else None
                if eid and tr is not None and eid not in out:
                    out[eid] = int(tr)
    return out


def edit_studies(store: Store) -> dict[str, str]:
    """Map stage-1 edit_id -> study id from saved study trial lists (`trials.json` / `frontier.json`)."""
    out: dict[str, str] = {}
    d = runs(store, SEARCH)
    if not d.exists():
        return out
    for name in ("trials.json", "frontier.json"):
        for p in sorted(d.glob(f"*/{name}")):
            sid = p.parent.name
            rows = store.get_json(p.relative_to(store.dir), None)
            if isinstance(rows, dict):
                rows = rows.get("points")
            if not isinstance(rows, list):
                continue
            for r in rows:
                eid = r.get("edit_id") if isinstance(r, dict) else None
                if eid and eid not in out:
                    out[eid] = sid
    return out


def edit_label(edit: dict[str, Any] | None, edit_id: str, trial: int | None = None) -> str:
    """Display name: recipe label, else a short summary of the recipe + short id."""
    if edit_id == "base":
        return "base"
    recipe = (edit or {}).get("recipe") or {}
    if recipe.get("label"):
        return recipe["label"]
    kind, p = recipe.get("kind", "edit"), recipe.get("params")
    tr = trial if trial is not None else recipe.get("trial")
    if kind == "stage1" and isinstance(p, dict) and {"target_layer", "strength"} <= set(p):
        tpart = f" #{tr}" if tr is not None else ""
        return f"stage1{tpart} L{p['target_layer']} λ{p['strength']:.2f} {edit_id[:6]}"
    if kind == "dial" and isinstance(p, dict) and {"target_layer", "delta"} <= set(p):
        return f"dial Δ{p['delta']:+g} L{p['target_layer']} {edit_id[:6]}"
    if kind in ("refine", "round") and recipe.get("scale") is not None:
        settings = recipe.get("settings") if isinstance(recipe.get("settings"), dict) else {}
        rnd = settings.get("round")
        rpart = f" r{rnd}" if rnd is not None else ""
        ts = settings.get("think_share") or 0
        if settings.get("mode_stratified"):
            mpart = " strat"
        elif ts >= 1:
            mpart = " think"
        elif ts > 0:
            mpart = " mix"
        else:
            mpart = ""
        return f"{kind}{mpart}{rpart} s{recipe['scale']:g} {edit_id[:6]}"
    return f"{kind} {edit_id[:8]}"


def is_refusal(verdict: str | None) -> bool | None:
    """Binary refusal call of a verdict (binary judge "NONE" counts as a refusal, as LLMJudge did)."""
    return None if verdict is None else verdict in REFUSING
