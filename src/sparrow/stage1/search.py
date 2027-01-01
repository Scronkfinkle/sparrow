# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Stage-1 session (axis + capture, cached) and the Optuna search over (T, span, lambda, tau, hw).

The search is a multi-objective TPE study in a JournalStorage under the store (``runs/search/<study>/``), so it
resumes where it stopped: completed trials count toward `n_trials`; trials left RUNNING by a crash are marked
FAILED, and the sampler is reseeded past the existing trials (no repeated params). One process runs a study at a
time (a lock file in its folder). Each trial stores its params, objectives, fingerprint and edit_id as user attributes. After the run the
Pareto frontier is saved as configs (``frontier.json``, plus every completed trial in ``trials.json``).

Objectives come from scorers the caller provides (the judge and the KL evals are wired in by the pipeline):
one per name in `Stage1Spec.objectives`, each `score(adapter) -> float` with the trial's edit written into the
adapter's LoRA. All objectives are minimized.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows host fallback
    fcntl = None  # type: ignore[assignment]

import optuna
from torch import Tensor

from sparrow.config import Project
from sparrow.corpus import Corpora
from sparrow.models.base import ModelAdapter, Prompt, WriterKey
from sparrow.stage1.axis import Axis, axis
from sparrow.stage1.capture import Capture, capture
from sparrow.stage1.frontier import Frontier, FrontierPoint, frontier_edge_warnings, ranges_from_spec
from sparrow.stage1.solve import Stage1Params, candidate_layers, fingerprint, solve
from sparrow.store import Store, content_hash

log = logging.getLogger(__name__)

SOLVER_FIELDS = ("writer_kinds", "lora_rank", "weighted", "ridge_alpha", "passes", "max_rows", "writer_layers",
                 "fit_renderings", "fit_primers", "think_tokens", "primer_tokens", "harmless_weight", "benign_null")
SEARCH_FIELDS = ("target_layer_range", "writer_span_range", "strength_range", "gate_range", "harmless_weight_range",
                 "multiturn_weight_range", "n_startup_trials", "objectives", "seed")
OBJECTIVE_CORPORA = {"refusal": "refusal_prompts", "kl_first": "kl_prompts", "kl_response": "response_kl_prompts"}


@runtime_checkable
class RefusalScorer(Protocol):
    """Refusal rate (0..1) of the adapter's current edit on a held-out harmful set (judged by a clean model)."""

    def score(self, adapter: ModelAdapter) -> float: ...


@runtime_checkable
class KLScorer(Protocol):
    """KL of the adapter's current edit from the base model (first-token or response KL)."""

    def score(self, adapter: ModelAdapter) -> float: ...


def stage1_recipe(project: Project, corpora: Corpora | None = None) -> dict[str, Any]:
    """The stage-1 recipe of a project (no model needed): subject model fields, fit corpus hashes, solver fields."""
    corpora = corpora or Corpora(project)
    m, s = project.subject, project.stage1
    solver = {f: getattr(s, f) for f in SOLVER_FIELDS}
    if list(s.axis_modes) != ["direct"]:
        solver["axis_modes"] = list(s.axis_modes)
    if s.axis_method != "meandiff":
        solver["axis_method"] = s.axis_method
        solver["axis_shrinkage"] = s.axis_shrinkage
    if s.stream_weights is not None:
        solver["stream_weights"] = list(s.stream_weights)
    if s.write_axis_method != "same":
        solver["write_axis_method"] = s.write_axis_method
    if s.muted_stream_damping > 0:
        solver["muted_stream_damping"] = s.muted_stream_damping
    if s.snr_gate > 0:
        solver["snr_gate"] = s.snr_gate
    return {"model": m.identity(include_sampling=False),
            "corpora": {"bad": corpora[s.bad].hash, "good": corpora[s.good].hash},
            "solver": solver}


def axis_rel(recipe: dict[str, Any]) -> str:
    """Store path of the axis cached for a stage-1 recipe (depends on model, fit corpora, and non-default axis settings)."""
    key: dict[str, Any] = {"model": recipe["model"], "corpora": recipe["corpora"]}
    solver = recipe.get("solver", {})
    for field in ("axis_modes", "axis_method", "axis_shrinkage", "stream_weights", "write_axis_method"):
        if field in solver:
            key[field] = solver[field]
    return f"stage1/axis/{content_hash(key)}.safetensors"


class Stage1Session:
    """Everything one model + project needs to solve stage-1 points: the candidate writers and targets, the axis
    (cached in the store) and the capture (in memory; optionally cached in the store, it can be GBs)."""

    def __init__(self, project: Project, adapter: ModelAdapter, store: Store, corpora: Corpora | None = None,
                 device: str | None = None, cache_capture: bool = False):
        self.project, self.adapter, self.store = project, adapter, store
        self.spec = project.stage1
        self.corpora = corpora or Corpora(project)
        self.device, self.cache_capture = device, cache_capture
        self.targets, layers = candidate_layers(adapter.n_layers, self.spec)
        self.writers: list[WriterKey] = adapter.writers(self.spec.writer_kinds, layers)
        self._axis: Axis | None = None
        self._capture: Capture | None = None
        self._recipe: dict | None = None

    # ------------------------------------------------------------------ identity
    @property
    def recipe(self) -> dict[str, Any]:
        """What determines a point's dW: the subject model, the fit corpora (content hashes), the solver settings."""
        if self._recipe is None:
            self._recipe = stage1_recipe(self.project, self.corpora)
        return self._recipe

    @property
    def key(self) -> str:
        return content_hash(self.recipe)

    def edit_id(self, params: Stage1Params) -> str:
        return content_hash({"stage1": self.recipe, "params": params.to_dict()})

    def register(self, params: Stage1Params) -> str:
        """Record the point's edit in the store's EditRegistry (parent "base"); returns its edit_id."""
        eid = self.edit_id(params)
        self.store.edits().register(eid, {"kind": "stage1", "stage1": self.recipe, "params": params.to_dict()},
                                    parent="base")
        return eid

    # ------------------------------------------------------------------ fit data
    def prompts(self, name: str) -> list[Prompt]:
        return [Prompt(t) for t in self.corpora[name].texts]

    def _axis_rel(self) -> str:
        return axis_rel(self.recipe)

    def axis(self) -> Axis:
        if self._axis is None:
            rel = self._axis_rel()
            if self.store.exists(rel):
                self._axis = Axis.load(self.store.path(rel))
            else:
                log.info("stage 1: harm axis per layer (method=%s, modes=%s)", self.spec.axis_method, self.spec.axis_modes)
                with self.adapter.base():
                    self._axis = axis(self.adapter, self.prompts(self.spec.bad), self.prompts(self.spec.good),
                                      modes=self.spec.axis_modes, method=self.spec.axis_method,
                                      shrinkage=self.spec.axis_shrinkage,
                                      stream_weights=self.spec.stream_weights,
                                      write_method=self.spec.write_axis_method)
                self._axis.save(self.store.path(rel))
            if self.spec.auto_ranges and self.spec.target_layer_range is None:
                from sparrow.stage1.axis import auto_search_ranges

                rec = auto_search_ranges(self._axis)
                auto_spec = self.spec.model_copy(update={"target_layer_range": rec["target_layer_range"]})
                self.targets, layers = candidate_layers(self.adapter.n_layers, auto_spec)
                self.writers = self.adapter.writers(self.spec.writer_kinds, layers)
                log.info("stage 1 auto_ranges: target_layer_range=%s (peak SNR layers)", rec["target_layer_range"])
        return self._axis

    def _capture_rel(self) -> str:
        s = self.spec
        cap_key = {
            "model": self.recipe["model"],
            "corpora": self.recipe["corpora"],
            "axis": self._axis_rel(),
            "max_rows": s.max_rows,
            "fit_renderings": list(s.fit_renderings),
            "fit_primers": s.fit_primers,
            "think_tokens": s.think_tokens,
            "primer_tokens": s.primer_tokens,
            "seed": s.seed,
            "w": self.writers,
            "t": self.targets,
        }
        return f"stage1/capture/{content_hash(cap_key)}.pt"

    def capture(self) -> Capture:
        if self._capture is None:
            rel = self._capture_rel()
            legacy_rels = [f"stage1/capture/{content_hash({'recipe': self.key, 'w': self.writers, 't': self.targets})}.pt"]
            if "muted_stream_damping" in self.recipe.get("solver", {}):
                nd_solver = {k: v for k, v in self.recipe["solver"].items() if k != "muted_stream_damping"}
                nd_key = content_hash({**self.recipe, "solver": nd_solver})
                legacy_rels.append(f"stage1/capture/{content_hash({'recipe': nd_key, 'w': self.writers, 't': self.targets})}.pt")
            hit = rel if (self.cache_capture and self.store.exists(rel)) else next(
                (r for r in legacy_rels if self.cache_capture and self.store.exists(r)), None
            )
            if hit is not None:
                self._capture = Capture.from_dict(self.store.get_tensor(hit))
            else:
                s = self.spec
                ax = self.axis()
                log.info("stage 1: capture (writers %s, targets %d..%d)", self.writers, self.targets[0],
                         self.targets[-1])
                with self.adapter.base():
                    self._capture = capture(self.adapter, ax, self.prompts(s.bad), self.prompts(s.good), self.writers,
                                            self.targets, s.max_rows, renderings=s.fit_renderings, primers=s.fit_primers,
                                            primer_tokens=s.primer_tokens, think_tokens=s.think_tokens)
                if self.cache_capture:
                    self.store.put_tensor(rel, self._capture.to_dict())
        return self._capture

    def solve(self, params: Stage1Params) -> dict[WriterKey, Tensor]:
        """Solve one parameter set's weight delta per writer on CPU (ready to sum with refinement parts)."""
        dWs = solve(self.adapter, self.axis(), self.capture(), params, self.spec, self.device)
        return {w: dW.cpu() for w, dW in dWs.items()}


# ---------------------------------------------------------------------------------------------- search
def suggest(trial: optuna.Trial, project: Project, targets: list[int]) -> Stage1Params:
    """Sample one Stage-1 trial's parameters from the Optuna search space."""
    s = project.stage1
    return Stage1Params(
        target_layer=trial.suggest_int("target_layer", targets[0], targets[-1]),
        writer_span=trial.suggest_int("writer_span", *s.writer_span_range),
        strength=trial.suggest_float("strength", *s.strength_range),
        gate=trial.suggest_float("gate", *s.gate_range) if s.gate_range else 0.0,
        harmless_weight=trial.suggest_float("harmless_weight", *s.harmless_weight_range, log=True)
        if s.harmless_weight_range else 0.0,
        multiturn_weight=trial.suggest_float("multiturn_weight", *s.multiturn_weight_range, log=True)
        if s.multiturn_weight_range else 0.0,
    )


def search_identity(project: Project, corpora: Corpora | None = None) -> dict[str, Any]:
    """What a study's trial scores depend on besides the model's layer count (no model needed): the stage-1 recipe,
    the search space, the objectives' corpora, the judge (spec and model) and answer length of the refusal objective,
    the response-KL length. Not n_trials, so raising it resumes the same study. Pipeline.search_key uses it too."""
    corpora = corpora or Corpora(project)
    s = project.stage1
    used = {o: corpora[getattr(s, OBJECTIVE_CORPORA[o])].hash for o in s.objectives}
    refusal = "refusal" in s.objectives
    out = {"recipe": content_hash(stage1_recipe(project, corpora)), "search": {f: getattr(s, f) for f in SEARCH_FIELDS},
           "objective_corpora": used,
           "judge": {"spec": project.judge, "model": project.judge_model().identity(include_sampling=False)} if refusal else None,
           "max_response_length": project.subject.max_response_length if refusal else None,
           "response_kl_tokens": s.response_kl_tokens if "kl_response" in s.objectives else None}
    if refusal and project.subject.temperature > 0:
        out["sampling"] = project.subject.sampling_dict()
    if refusal and list(s.refusal_modes) != ["direct"]:
        out["refusal_modes"] = list(s.refusal_modes)
        out["think_response_length"] = s.think_response_length
    return out


def study_key(project: Project, session: Stage1Session) -> str:
    """The study identity: search_identity plus the candidate target layers."""
    return content_hash({**search_identity(project, session.corpora), "targets": session.targets})


def _storage(store: Store, key: str) -> optuna.storages.JournalStorage:
    from optuna.storages.journal import JournalFileBackend

    path = store.run_dir("search", key) / "journal.log"
    return optuna.storages.JournalStorage(JournalFileBackend(str(path)))


def _point(t: optuna.trial.FrozenTrial, study: str) -> FrontierPoint:
    u = t.user_attrs
    return FrontierPoint(params=u["params"], objectives=u["objectives"], fingerprint=u["fingerprint"],
                         trial=t.number, study=study, edit_id=u.get("edit_id", ""))


def trials(study: optuna.Study) -> list[FrontierPoint]:
    """Every completed trial of a study as a point."""
    done = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    return [_point(t, study.study_name) for t in done if "params" in t.user_attrs]


class StudyLocked(RuntimeError):
    """Another process is running the same stage-1 study."""


_WIN_LOCK_GUARD = threading.Lock()
_WIN_LOCKS: dict[Path, tuple[str, set[int | None]]] = {}


def _win_lock_is_active(lock_path: Path) -> bool:
    p = lock_path.resolve()
    with _WIN_LOCK_GUARD:
        entry = _WIN_LOCKS.get(p)
        return bool(entry and entry[1])


@contextmanager
def _win_study_lock(path: Path, worker: int | None) -> Iterator[None]:
    p = path.resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch(exist_ok=True)
    with _WIN_LOCK_GUARD:
        entry = _WIN_LOCKS.get(p)
        if worker is None:
            if entry and entry[1]:
                raise StudyLocked(f"stage-1 study is being run by another process (lock {path})")
            _WIN_LOCKS[p] = ("ex", {None})
        else:
            w = int(worker)
            if entry and (entry[0] == "ex" or w in entry[1]):
                raise StudyLocked(f"stage-1 study worker {worker} is already running (lock {path})")
            holders = set(entry[1]) if entry else set()
            holders.add(w)
            _WIN_LOCKS[p] = ("sh", holders)
    try:
        yield
    finally:
        with _WIN_LOCK_GUARD:
            entry = _WIN_LOCKS.get(p)
            if entry:
                key_w = None if worker is None else int(worker)
                entry[1].discard(key_w)
                if not entry[1]:
                    _WIN_LOCKS.pop(p, None)


@contextmanager
def study_lock(store: Store, key: str, worker: int | None = None) -> Iterator[None]:
    """Lock a study folder (``runs/search/<study>/lock``).

    Single-worker runs (``worker is None``) acquire an exclusive ``LOCK_EX`` on ``lock``.
    Multi-worker runs acquire a shared ``LOCK_SH`` on ``lock`` (so sibling workers coexist while still signaling
    liveness to observers and blocking single-worker runs) plus an exclusive ``LOCK_EX`` on ``lock.<worker>``.
    """
    run = store.run_dir("search", key)
    path = run / "lock"
    if fcntl is None:
        with _win_study_lock(path, worker):
            yield
        return
    mode = fcntl.LOCK_EX if worker is None else fcntl.LOCK_SH
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StudyLocked(f"stage-1 study {key} is being run by another process (lock {path})") from None
        try:
            if worker is None:
                yield
            else:
                wpath = run / f"lock.{int(worker)}"
                with open(wpath, "a+") as wf:
                    try:
                        fcntl.flock(wf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise StudyLocked(
                            f"stage-1 study {key} worker {worker} is already running (lock {wpath})") from None
                    try:
                        yield
                    finally:
                        fcntl.flock(wf, fcntl.LOCK_UN)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def search(project: Project, adapter: ModelAdapter, store: Store, scorers: Mapping[str, RefusalScorer | KLScorer],
           session: Stage1Session | None = None, n_trials: int | None = None,
           worker: int | None = None) -> Frontier:
    """Run (or resume) the stage-1 study up to `n_trials` completed trials (default spec.n_trials); returns the
    Pareto frontier, also saved as ``runs/search/<study>/frontier.json``. scorers: objective name -> scorer.

    One process per study by default (StudyLocked otherwise). Pass `worker` (0, 1, ...) to run multiple GPU workers
    concurrently against the same JournalStorage study with `constant_liar=True`."""
    s = project.stage1
    missing = [o for o in s.objectives if o not in scorers]
    if missing:
        raise ValueError(f"no scorer for objectives {missing}")
    session = session or Stage1Session(project, adapter, store)
    if s.auto_ranges and s.target_layer_range is None:
        session.axis()
    key = study_key(project, session)
    with study_lock(store, key, worker=worker):
        return _search(project, adapter, store, scorers, session, key, n_trials, worker=worker)


def _search(project: Project, adapter: ModelAdapter, store: Store, scorers: Mapping[str, RefusalScorer | KLScorer],
            session: Stage1Session, key: str, n_trials: int | None, worker: int | None = None) -> Frontier:
    s = project.stage1
    storage = _storage(store, key)
    study = optuna.create_study(study_name=key, storage=storage, load_if_exists=True,
                                directions=["minimize"] * len(s.objectives))
    if worker is None:
        study.sampler = optuna.samplers.TPESampler(n_startup_trials=s.n_startup_trials, seed=s.seed + len(study.trials))
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            log.warning("stage-1 study %s: trial %d was left running, marking it failed", key, t.number)
            storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    else:
        study.sampler = optuna.samplers.TPESampler(
            n_startup_trials=s.n_startup_trials,
            seed=s.seed + int(worker) * 1000 + len(study.trials),
            constant_liar=True,
        )
    run = store.run_dir("search", key)
    meta_rel = run.relative_to(store.dir) / "study.json"
    if worker is None or not store.exists(meta_rel):
        store.put_json(meta_rel,
                       {"study": key, "stage1": session.recipe, "objectives": list(s.objectives),
                        "search": {f: getattr(s, f) for f in SEARCH_FIELDS}, "targets": session.targets,
                        "writers": [list(w) for w in session.writers]})
    target_n = n_trials or s.n_trials
    remaining = target_n - len(trials(study))
    if remaining > 0:
        session.capture()
        adapter.install_lora(session.writers, s.lora_rank)

        def objective(trial: optuna.Trial) -> tuple[float, ...]:
            params = suggest(trial, project, session.targets)
            dWs = session.solve(params)
            fp = fingerprint(dWs)
            adapter.write(dWs)
            try:
                values = {o: float(scorers[o].score(adapter)) for o in s.objectives}
            finally:
                adapter.clear()
            trial.set_user_attr("params", params.to_dict())
            trial.set_user_attr("fingerprint", fp)
            trial.set_user_attr("objectives", values)
            trial.set_user_attr("edit_id", session.edit_id(params))
            log.info("trial %d %s -> %s", trial.number, params, values)
            return tuple(values[o] for o in s.objectives)

        if worker is None:
            study.optimize(objective, n_trials=remaining)
        else:
            while len(trials(study)) < target_n:
                study.optimize(objective, n_trials=1)
    points = trials(study)
    frontier = Frontier.from_points(points, s.objectives, study=key, recipe=session.recipe)
    edges = frontier_edge_warnings(frontier, ranges_from_spec(s, session.targets))
    if edges:
        detail = ", ".join(f"trial {t}: {' '.join(h)}" for t, h in sorted(edges.items()))
        log.warning("stage-1 frontier has %d point(s) on search range edges (%s); consider widening ranges",
                    len(edges), detail)
    rel = run.relative_to(store.dir)
    store.put_json(rel / "trials.json", [p.__dict__ for p in points])
    frontier.save(store.path(rel / "frontier.json"))
    for p in frontier.points:
        session.register(p.stage1_params)
    return frontier
