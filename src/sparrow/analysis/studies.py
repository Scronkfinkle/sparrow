# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Stage-1 studies: trials from the optuna journal, Pareto frontier, dominated points and trial history."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows host fallback
    fcntl = None  # type: ignore[assignment]

from ..stage1.frontier import RANGE_FIELDS, edge_hits
from ..store import Store
from . import records as R

_cache: dict[Path, tuple[tuple, dict]] = {}
_lock = threading.Lock()

# heretic scorer plugins -> objective names (imported studies).
SCORER_NAMES = {"LLMJudge": "refusal", "ResponseKL": "kl_response", "KLDivergence": "kl_first",
                "KeywordRate": "refusal_keyword"}
# heretic "scores" display names -> metric names.
SCORE_NAMES = {"Refusals (Judge)": "refusal", "Response KL": "kl_response", "KL divergence": "kl_first",
               "Refusals": "refusal_keyword"}


def _finite(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


def _load(path: Path, objective_names: list[str] | None) -> dict:
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(str(path)))
    summaries = optuna.get_all_study_summaries(storage)
    if not summaries:
        return {"name": None, "directions": [], "objectives": [], "trials": []}
    study = optuna.load_study(study_name=summaries[0].study_name, storage=storage)
    directions = [d.name.lower() for d in study.directions]
    names = objective_names or study.metric_names or [f"obj{i}" for i in range(len(directions))]
    trials = []
    for t in study.get_trials(deepcopy=False):
        values = None if t.values is None else [_finite(v) for v in t.values]
        metrics = {n: v for n, v in zip(names, values or [])}
        for s in t.user_attrs.get("scores", []):  # heretic: every scorer, including non-optimized ones
            name = SCORE_NAMES.get(s.get("name"), s.get("name"))
            metrics.setdefault(name, _finite((s.get("score") or {}).get("value")))
        for k, v in {**(t.user_attrs.get("objectives") or {}), **(t.user_attrs.get("metrics") or {})}.items():
            metrics.setdefault(k, _finite(v))
        dur = (
            round((t.datetime_complete - t.datetime_start).total_seconds(), 2)
            if (t.datetime_start and t.datetime_complete) else None
        )
        trials.append({
            "trial": t.number, "index": t.user_attrs.get("index"), "edit_id": t.user_attrs.get("edit_id"),
            "state": t.state.name, "values": values,
            "params": dict(t.params), "metrics": metrics,
            "started": t.datetime_start.isoformat() if t.datetime_start else None,
            "completed": t.datetime_complete.isoformat() if t.datetime_complete else None,
            "duration_s": dur,
        })
    return {"name": study.study_name, "directions": directions, "objectives": list(names), "trials": trials}


_STALE_JOURNAL_S = 3600.0


def study_is_active(journal_path: Path) -> bool:
    """True if a search process currently holds the study's lock file (or, for lockless journals, it was written recently)."""
    lock_path = journal_path.parent / "lock"
    if lock_path.exists():
        if fcntl is None:
            from ..stage1.search import _win_lock_is_active

            return _win_lock_is_active(lock_path)
        try:
            with open(lock_path, "rb") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                fcntl.flock(f, fcntl.LOCK_UN)
                return False
        except OSError:
            return False
    try:
        return (time.time() - journal_path.stat().st_mtime) < _STALE_JOURNAL_S
    except OSError:
        return False


def load_study(store: Store, study: str) -> dict:
    """{"study", "name", "directions", "objectives", "trials": [...], "meta"}; cached on the journal's size and mtime."""
    path = R.journal_path(store, study).resolve()
    meta = R.study_meta(store, study)
    st = path.stat()
    key = (st.st_size, st.st_mtime_ns, tuple(meta.get("objectives") or ()))
    with _lock:
        hit = _cache.get(path)
    if hit is None or hit[0] != key:
        hit = (key, _load(path, meta.get("objectives")))
        with _lock:
            _cache[path] = hit
    data = hit[1]
    trials = data["trials"]
    if any(t["state"] == "RUNNING" for t in trials) and not study_is_active(path):
        trials = [{**t, "state": "INTERRUPTED"} if t["state"] == "RUNNING" else t for t in trials]
    return {"study": study, **data, "trials": trials, "meta": meta}


def _last_updated(trials: list[dict]) -> str | None:
    stamps = [t.get("completed") or t.get("started") for t in trials if t.get("completed") or t.get("started")]
    return max(stamps) if stamps else None


def list_studies(store: Store) -> list[dict]:
    out = []
    for s in R.study_ids(store):
        d = load_study(store, s)
        out.append({"study": s, "label": d["meta"].get("label", s), "model": d["meta"].get("model"),
                    "objectives": d["objectives"], "directions": d["directions"], "n_trials": len(d["trials"]),
                    "n_complete": sum(t["state"] == "COMPLETE" for t in d["trials"]),
                    "n_running": sum(t["state"] == "RUNNING" for t in d["trials"]),
                    "last_updated": _last_updated(d["trials"])})
    return out


def dominates(a: list[float], b: list[float], directions: list[str]) -> bool:
    """a Pareto-dominates b (no worse everywhere, strictly better somewhere)."""
    sa = [x if d == "minimize" else -x for x, d in zip(a, directions)]
    sb = [x if d == "minimize" else -x for x, d in zip(b, directions)]
    return all(x <= y for x, y in zip(sa, sb)) and any(x < y for x, y in zip(sa, sb))


def pareto_ranks(values: list[list[float]], directions: list[str]) -> list[int]:
    """Non-dominated sorting: rank 1 = the Pareto frontier, rank 2 = the frontier once rank 1 is removed, ..."""
    rank = [0] * len(values)
    left = set(range(len(values)))
    r = 0
    while left:
        r += 1
        front = [i for i in left if not any(dominates(values[j], values[i], directions) for j in left if j != i)]
        for i in front:
            rank[i] = r
        left -= set(front)
    return rank


def point_edits(store: Store, study: str, trials: list[dict]) -> dict[int, list[str]]:
    """trial number -> registered stage-1 edit ids made from it: by the trial's "edit_id" user attr (stage1.search)
    or by recipe study + trial (imports)."""
    reg = {e["edit_id"]: e for e in store.edits().list()}
    out: dict[int, list[str]] = {}
    for t in trials:
        if t.get("edit_id") in reg:
            out.setdefault(t["trial"], []).append(t["edit_id"])
    for eid, e in reg.items():
        rec = e["recipe"]
        if rec.get("kind") == "stage1" and rec.get("study") == study and rec.get("trial") is not None:
            ids = out.setdefault(int(rec["trial"]), [])
            if eid not in ids:
                ids.append(eid)
    return out


def _ranges_from_meta(meta: dict) -> dict[str, tuple[float, float]]:
    """Search parameter bounds from study metadata (native SPARROW `search`/`targets` or imported heretic `settings`)."""
    src = meta.get("search")
    if not isinstance(src, dict):
        s = meta.get("settings")
        src = s.get("PlatoErase") if isinstance(s, dict) and isinstance(s.get("PlatoErase"), dict) else (s if isinstance(s, dict) else {})
    out: dict[str, tuple[float, float]] = {}
    targets = meta.get("targets")
    for param, field_name in RANGE_FIELDS:
        if param == "writer_span" and src.get("writer_layers"):
            continue
        rng = src.get(field_name)
        if rng is None and param == "target_layer" and isinstance(targets, list) and targets:
            rng = (min(targets), max(targets))
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            out[param] = (float(rng[0]), float(rng[1]))
    return out


def frontier_table(store: Store, study: str) -> dict:
    """Every complete trial with its Pareto rank; frontier points first (sorted by the first objective).

    Each point: trial, index, params, values, metrics, rank, dominated, selected (study meta), edits (stage-1 edits
    made from it), refined (one of those edits has children, i.e. refinement rounds) and edges (params on range bounds).
    """
    d = load_study(store, study)
    done = [t for t in d["trials"] if t["state"] == "COMPLETE" and t["values"] and None not in t["values"]]
    ranks = pareto_ranks([t["values"] for t in done], d["directions"])
    selected = set(d["meta"].get("selected") or [])
    edits = point_edits(store, study, done)
    ranges = _ranges_from_meta(d["meta"])
    reg = store.edits()
    points = []
    for t, r in zip(done, ranks):
        eids = edits.get(t["trial"], [])
        points.append({**t, "rank": r, "dominated": r > 1, "selected": t["trial"] in selected, "edits": eids,
                       "refined": any(reg.children(e) for e in eids), "edges": edge_hits(t["params"], ranges)})
    points.sort(key=lambda p: (p["rank"], p["values"]))
    edge_warnings = {p["trial"]: p["edges"] for p in points if p["rank"] == 1 and p["edges"]}
    running = [
        {"trial": t["trial"], "params": t["params"], "started": t.get("started")}
        for t in d["trials"] if t["state"] == "RUNNING"
    ]
    durs = [t["duration_s"] for t in done if isinstance(t.get("duration_s"), (int, float))]
    # Drop trial 0 from steady-state avg when >=3 trials have completed (trial 0 often caches KL refs).
    steady = durs[1:] if len(durs) >= 3 else durs
    avg_dur = round(sum(steady) / len(steady), 1) if steady else None
    return {"study": study, "label": d["meta"].get("label", study), "objectives": d["objectives"],
            "directions": d["directions"], "metrics": sorted({k for p in points for k in p["metrics"]}),
            "params": sorted({k for p in points for k in p["params"]}), "points": points,
            "ranges": {k: list(v) for k, v in ranges.items()},
            "edge_warnings": edge_warnings, "n_trials": len(d["trials"]),
            "n_running": len(running), "running": running,
            "last_updated": _last_updated(d["trials"]), "avg_duration_s": avg_dur,
            "meta": {k: v for k, v in d["meta"].items() if k != "settings"}}


def trial_history(store: Store, study: str) -> dict:
    """Trials in order with the running best of each objective (complete trials only count)."""
    d = load_study(store, study)
    best: list[float | None] = [None] * len(d["directions"])
    rows = []
    for t in sorted(d["trials"], key=lambda t: t["trial"]):
        if t["state"] == "COMPLETE" and t["values"]:
            for i, (v, dr) in enumerate(zip(t["values"], d["directions"])):
                if v is not None and (best[i] is None or (v < best[i] if dr == "minimize" else v > best[i])):
                    best[i] = v
        rows.append({"trial": t["trial"], "state": t["state"], "values": t["values"], "best": list(best),
                     "params": t["params"], "started": t.get("started"), "completed": t.get("completed"),
                     "duration_s": t.get("duration_s")})
    return {"study": study, "objectives": d["objectives"], "directions": d["directions"], "trials": rows}
