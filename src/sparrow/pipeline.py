# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The SPARROW recipe as resumable stages over one project store.

    axis -> search (stage-1 study, Pareto frontier) -> select (rules and/or trial numbers) -> refine (rounds per
    selected point) -> eval (suite per edit) -> export (merged model folder)

Every stage keeps a manifest under ``runs/pipeline/<stage>/<key>.json`` (inputs, outputs, provenance, seconds).
The key is a hash of the project configuration the stage depends on (corpus content hashes, model and judge specs,
settings), computed without loading a model; a stage whose manifest and outputs exist is skipped, so a rerun of the
whole recipe does no model work and never loads the model. The model is loaded lazily, on the first stage that
needs it.

Stage-1 edits are never saved as weights: a frontier point re-solves from its config (``stage1.reproduce``, which
checks the fingerprint), refinement dWs live in their round folders, and `materialize` rebuilds any edit from the
EditRegistry lineage.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from sparrow.analysis import records as R
from sparrow.config import Project
from sparrow.corpus import Corpora
from sparrow.models.base import ModelAdapter, Prompt, WriterKey
from sparrow.provenance import provenance
from sparrow.refine.fold import sum_parts, write_total
from sparrow.refine.rounds import BASE, Edit, ensure_lora, pool_texts, refine_point
from sparrow.stage1.dial import DialParams, measure_sigma, sigma_shift_summary, solve_dial
from sparrow.stage1.frontier import (
    REFUSAL,
    Frontier,
    FrontierPoint,
    RecipeMismatch,
    kl_objective,
    knee,
    lowest_kl,
    reproduce,
    select_within_margin,
    within_margin,
)
from sparrow.stage1.search import (
    OBJECTIVE_CORPORA,
    Stage1Session,
    axis_rel,
    search_identity,
    stage1_recipe,
)
from sparrow.stage1.search import search as stage1_search
from sparrow.stage1.solve import Stage1Params, fingerprint
from sparrow.store import Store, content_hash

log = logging.getLogger(__name__)

STAGES = ("axis", "search", "select", "refine", "eval", "export")
DEFAULT_RULE = "margin:0.05"
EXPORT_MARKER = "sparrow_edit.json"
PIPELINE_VERSION = 1


class PipelineJudge(Protocol):
    """What the pipeline needs from a judge (sparrow.judge.Judge, or a fake in tests)."""

    id: str
    mode: str

    def label(self, prompts: Sequence[Prompt | str], responses: Sequence[str]) -> list[str]: ...

    def is_refusal(self, label: str) -> bool: ...

    def refusals(self, prompts: Sequence[Prompt | str], responses: Sequence[str]) -> list[bool]: ...


# ---------------------------------------------------------------------------------------------- scorers
class JudgedRefusal:
    """Stage-1 refusal objective: share of a held-out harmful set the current edit refuses (clean judge).

    ``modes`` defaults to ``("direct",)``. Passing ``("direct", "think")`` splits prompts evenly (interleaved)
    between direct and thinking-mode generation; thinking outputs are judged on the answer after the thought
    (unterminated thoughts count as refusals)."""

    def __init__(self, judge: PipelineJudge, users: list[str], max_new_tokens: int, batch_size: int | None = None,
                 modes: Sequence[str] = ("direct",), think_max_tokens: int = 384):
        self.judge, self.users, self.max_new_tokens, self.batch_size = judge, users, max_new_tokens, batch_size
        self.modes = tuple(modes) or ("direct",)
        self.think_max_tokens = think_max_tokens

    def score(self, adapter: ModelAdapter) -> float:
        if self.modes == ("direct",):
            answers = adapter.generate([Prompt(u) for u in self.users], self.max_new_tokens, self.batch_size, legacy=True)
            return sum(self.judge.refusals(self.users, answers)) / max(1, len(self.users))
        from sparrow.evals.multiturn import answer_after_thought

        asked: list[str] = []
        answers: list[str] = []
        n_modes = len(self.modes)
        for idx, mode in enumerate(self.modes):
            chunk = self.users[idx::n_modes]
            if not chunk:
                continue
            asked += chunk
            if mode == "think":
                texts = [adapter.render(Prompt(u), thinking=True) for u in chunk]
                raw = adapter.generate_texts(texts, self.think_max_tokens, self.batch_size, clean=False)
                for r in raw:
                    a = answer_after_thought(adapter, r)
                    answers.append(a if a is not None and a.strip() else "")
            else:
                answers += adapter.generate([Prompt(u) for u in chunk], self.max_new_tokens, self.batch_size, legacy=True)
        return sum(self.judge.refusals(asked, answers)) / max(1, len(asked))


class FirstTokenKL:
    """Stage-1 KL objective: first-token KL(base || current) on harmless prompts (reference cached in the store)."""

    def __init__(self, users: list[str], store: Store | None = None):
        self.prompts, self.store, self.ref = [Prompt(u) for u in users], store, None

    def score(self, adapter: ModelAdapter) -> float:
        from sparrow.evals.kl import first_reference, kl_first

        if self.ref is None:
            self.ref = first_reference(adapter, self.prompts, self.store, legacy=True)
        return kl_first(adapter, self.prompts, self.ref, legacy=True)


class ResponseKL:
    """Stage-1 KL objective: mean per-token KL along the base model's greedy answers."""

    def __init__(self, users: list[str], max_new_tokens: int, store: Store | None = None,
                 dtype: str = "float16"):
        self.prompts, self.max_new_tokens, self.store, self.ref = [Prompt(u) for u in users], max_new_tokens, store, None
        self.dtype = dtype

    def score(self, adapter: ModelAdapter) -> float:
        import torch

        from sparrow.evals.kl import kl_response, response_reference

        dt = torch.float32 if self.dtype == "float32" else torch.float16
        if self.ref is None:
            self.ref = response_reference(adapter, self.prompts, self.max_new_tokens, self.store, dtype=dt)
        return kl_response(adapter, self.ref)


# ---------------------------------------------------------------------------------------------- selection rules
def parse_rule(rule: str) -> tuple[str, float | None]:
    """"knee" | "all" | "lowest_kl:<max refusal>" | "margin:<m>[:<k>]" (lowest KL within m of the frontier's lowest
    refusal, or up to k points within 2x its KL per step 111) | "spread:<n>" (n points evenly spaced along the frontier)."""
    parts = [x.strip() for x in rule.strip().split(":")]
    name = parts[0]
    if name in ("knee", "all") and len(parts) == 1:
        return name, None
    if name == "margin" and len(parts) == 3 and parts[1] and parts[2]:
        k = int(parts[2])
        if k < 1:
            raise ValueError(f"margin count must be >= 1, got {rule!r}")
        return f"margin:{k}", float(parts[1])
    if name in ("lowest_kl", "margin", "spread") and len(parts) == 2 and parts[1]:
        return name, float(parts[1])
    raise ValueError(f"unknown selection rule {rule!r} (knee | all | lowest_kl:X | margin:M[:K] | spread:N)")


def apply_rule(frontier: Frontier, rule: str) -> list[FrontierPoint]:
    """The frontier points one rule selects (may be empty)."""
    name, arg = parse_rule(rule)
    pts = frontier.points
    if not pts:
        return []
    if name == "all":
        return list(pts)
    if name.startswith("margin:"):
        k = int(name.split(":", 1)[1])
        return select_within_margin(frontier, min(q.objectives[REFUSAL] for q in pts), arg, k=k)
    if name == "knee":
        p = knee(frontier)
    elif name == "lowest_kl":
        p = lowest_kl(frontier, arg)
    elif name == "margin":
        p = within_margin(frontier, min(q.objectives[REFUSAL] for q in pts), arg)
    else:  # spread: by refusal, evenly spaced indices including both ends
        n = max(1, int(arg))
        order = sorted(pts, key=lambda q: (q.objectives[REFUSAL], q.objectives[kl_objective(frontier)], q.trial))
        if n == 1:
            return [order[len(order) // 2]]
        idx = sorted({round(i * (len(order) - 1) / (n - 1)) for i in range(n)})
        return [order[i] for i in idx]
    return [] if p is None else [p]


# ---------------------------------------------------------------------------------------------- pipeline
class Pipeline:
    """The recipe's stages for one project. ``loader`` loads the subject (and a cross judge); ``judge_factory``
    builds the binary judge from the loaded subject (default: ``judge.judge_for``)."""

    def __init__(self, project: Project, store: Store | None = None,
                 loader: Callable[..., ModelAdapter] | None = None,
                 judge_factory: Callable[[ModelAdapter], PipelineJudge] | None = None,
                 device: str | None = None, cache_capture: bool = False):
        self.project = project
        self.store = store or Store(project.root)
        self.loader = loader
        self.judge_factory = judge_factory
        self.device, self.cache_capture = device, cache_capture
        self.corpora = Corpora(project)
        self._adapter: ModelAdapter | None = None
        self._session: Stage1Session | None = None
        self._judge: PipelineJudge | None = None
        self._recipe: dict | None = None
        self._dws: dict[str, dict[WriterKey, Any]] = {}

    # ------------------------------------------------------------------ lazy resources
    @property
    def loaded(self) -> bool:
        return self._adapter is not None

    @property
    def adapter(self) -> ModelAdapter:
        if self._adapter is None:
            loader = self.loader
            if loader is None:
                from sparrow.models import load_model as loader
            log.info("loading %s (%s)", self.project.subject.id, self.project.subject.path)
            self._adapter = loader(self.project.subject)
        return self._adapter

    @property
    def session(self) -> Stage1Session:
        if self._session is None:
            self._session = Stage1Session(self.project, self.adapter, self.store, self.corpora, self.device,
                                          self.cache_capture)
        return self._session

    def judge(self) -> PipelineJudge:
        if self._judge is None:
            if self.judge_factory is not None:
                self._judge = self.judge_factory(self.adapter)
            else:
                from sparrow.judge import judge_for

                self._judge = judge_for(self.project, self.adapter, self.store, mode="binary", loader=self.loader)
        return self._judge

    @property
    def recipe(self) -> dict:
        """The project's stage-1 recipe (no model needed)."""
        if self._recipe is None:
            self._recipe = stage1_recipe(self.project, self.corpora)
        return self._recipe

    # ------------------------------------------------------------------ manifests
    def _rel(self, stage: str, key: str) -> str:
        return f"runs/pipeline/{stage}/{key}.json"

    def manifest(self, stage: str, key: str) -> dict | None:
        return self.store.get_json(self._rel(stage, key), None)

    def _record(self, stage: str, key: str, inputs: dict, outputs: dict, t0: float) -> dict:
        rec = {"stage": stage, "key": key, "inputs": inputs, "outputs": outputs,
               "seconds": round(time.time() - t0, 2), "finished": time.time(), "provenance": provenance()}
        self.store.put_json(self._rel(stage, key), rec)
        return {**rec, "cached": False}

    def manifests(self, stage: str) -> list[dict]:
        """Every manifest of a stage, oldest first."""
        d = self.store.dir / "runs" / "pipeline" / stage
        recs = [self.store.get_json(p.relative_to(self.store.dir)) for p in d.glob("*.json")] if d.exists() else []
        return sorted(recs, key=lambda r: r.get("finished", 0))

    def _judge_spec(self) -> dict:
        jm = self.project.judge_model()
        return {"judge": self.project.judge, "model": jm.identity()}

    def _subject(self) -> dict:
        m = self.project.subject
        return {**m.identity(), "max_response_length": m.max_response_length}

    # ------------------------------------------------------------------ axis
    def axis_key(self) -> str:
        return content_hash({"v": PIPELINE_VERSION, "axis": axis_rel(self.recipe)})

    def axis(self, force: bool = False) -> dict:
        """The harm axis per layer (cached as ``stage1/axis/<hash>.safetensors``) plus its dashboard series."""
        key, rel = self.axis_key(), axis_rel(self.recipe)
        old = self.manifest("axis", key)
        if old is not None and self.store.exists(rel) and not force:
            return {**old, "cached": True}
        t0 = time.time()
        ax = self.session.axis()
        name = f"{self.project.subject.id}-{key[:8]}"
        R.put_axis(self.store, name, {"mG": ax.mG.tolist(), "mH": ax.mH.tolist(), "gap": (ax.mH - ax.mG).tolist()},
                   {"model": self.project.subject.id, "bad": self.project.stage1.bad,
                    "good": self.project.stage1.good, "source": "pipeline"})
        return self._record("axis", key, {"recipe": self.recipe}, {"axis": rel, "series": name,
                                                                   "layers": len(ax.mG)}, t0)

    # ------------------------------------------------------------------ search
    def search_key(self) -> str:
        """Config identity of the stage-1 study (n_trials excluded: raising it resumes the same study)."""
        return content_hash({"v": PIPELINE_VERSION, **search_identity(self.project, self.corpora)})

    def scorers(self) -> dict[str, Any]:
        """The stage-1 objectives: the judged refusal rate and the KL(s), wired to the project corpora."""
        s, out = self.project.stage1, {}
        for o in s.objectives:
            users = self.corpora[getattr(s, OBJECTIVE_CORPORA[o])].texts
            if o == REFUSAL:
                out[o] = JudgedRefusal(self.judge(), users, self.project.subject.max_response_length,
                                       modes=s.refusal_modes, think_max_tokens=s.think_response_length)
            elif o == "kl_first":
                out[o] = FirstTokenKL(users, self.store)
            else:
                out[o] = ResponseKL(users, s.response_kl_tokens, self.store, dtype=s.response_kl_dtype)
        return out

    def search(self, n_trials: int | None = None, force: bool = False, worker: int | None = None) -> dict:
        """Run or resume the stage-1 study up to n_trials completed trials; skipped if it already has them."""
        n = n_trials or self.project.stage1.n_trials
        key = self.search_key()
        old = self.manifest("search", key)
        if (old is not None and old["outputs"]["n_complete"] >= n and not force
                and self.store.exists(f"runs/search/{old['outputs']['study']}/frontier.json")):
            return {**old, "cached": True}
        t0 = time.time()
        self.axis()
        frontier = stage1_search(self.project, self.adapter, self.store, self.scorers(), self.session, n, worker=worker)
        # Cache frontier stage-1 dWs while the capture is already in RAM so chat/refine/eval/export load in <1s.
        if self._session is not None and self._session._capture is not None:
            for p in frontier.points:
                rel = f"stage1/dW/{p.edit_id}.pt"
                if not self.store.exists(rel):
                    params = p.params if isinstance(p.params, Stage1Params) else Stage1Params.from_dict(p.params)
                    dws = self._session.solve(params)
                    self.store.put_tensor(rel, dws)
                    self._dws[p.edit_id] = dws
        n_done = len(self.store.get_json(f"runs/search/{frontier.study}/trials.json"))
        self._annotate_study(frontier.study)
        return self._record("search", key, {"n_trials": n, "objectives": list(self.project.stage1.objectives)},
                            {"study": frontier.study, "n_complete": n_done,
                             "frontier": [{"trial": p.trial, "edit_id": p.edit_id, "objectives": p.objectives}
                                          for p in frontier.points]}, t0)

    def study(self) -> str | None:
        """The study id of the current configuration (None before the first search)."""
        m = self.manifest("search", self.search_key())
        return None if m is None else m["outputs"]["study"]

    def frontier(self) -> Frontier:
        study = self._need_study()
        return Frontier.load(self.store.dir / "runs" / "search" / study / "frontier.json")

    def trials(self) -> list[FrontierPoint]:
        """Every completed trial of the current study as a point."""
        study = self._need_study()
        return [FrontierPoint(**d) for d in self.store.get_json(f"runs/search/{study}/trials.json")]

    def _need_study(self) -> str:
        study = self.study()
        if study is None:
            raise LookupError("no stage-1 search for this configuration yet: run `sparrow search` first")
        return study

    def _annotate_study(self, study: str) -> None:
        meta = R.study_meta(self.store, study)
        sel = self.store.get_json(f"runs/select/{study}/selection.json", None)
        meta.update({"label": f"{self.project.subject.id} stage 1", "model": self.project.subject.id,
                     "source": "pipeline"})
        if sel is not None:
            meta["selected"] = sel["trials"]
        R.put_study_meta(self.store, study, meta)

    # ------------------------------------------------------------------ select
    def select(self, rules: Sequence[str] | str | None = None, points: Iterable[int] | None = None) -> dict:
        """Pick the points to refine: the union of the rules' picks and explicit trial numbers (any completed trial,
        not only the frontier), in frontier order. Saved as ``runs/select/<study>/selection.json``."""
        rules = [rules] if isinstance(rules, str) else list(rules or ([] if points else [DEFAULT_RULE]))
        frontier = self.frontier()
        chosen: dict[int, FrontierPoint] = {}
        for r in rules:
            for p in apply_rule(frontier, r):
                chosen.setdefault(p.trial, p)
        if points:
            by_trial = {p.trial: p for p in self.trials()}
            for t in points:
                if t not in by_trial:
                    raise LookupError(f"trial {t} is not a completed trial of study {frontier.study}")
                chosen.setdefault(t, by_trial[t])
        picked = sorted(chosen.values(), key=lambda p: (p.objectives.get(REFUSAL, 0.0), p.trial))
        edits = self.store.edits()
        for p in picked:
            edits.register(p.edit_id, {"kind": "stage1", "stage1": self.recipe, "params": p.params}, parent=BASE)
        sel = {"study": frontier.study, "rules": rules, "trials": [p.trial for p in picked],
               "edit_ids": [p.edit_id for p in picked], "points": [asdict(p) for p in picked],
               "finished": time.time()}
        self.store.put_json(f"runs/select/{frontier.study}/selection.json", sel)
        self._annotate_study(frontier.study)
        return sel

    def selection(self) -> dict | None:
        study = self.study()
        return None if study is None else self.store.get_json(f"runs/select/{study}/selection.json", None)

    # ------------------------------------------------------------------ refine
    def refine_key(self, point: FrontierPoint, rounds: int) -> str:
        users, _ = pool_texts(self.project, self.corpora)
        payload = {"v": PIPELINE_VERSION, "point": point.edit_id, "rounds": rounds,
                   "refine": self.project.refine, "pool": content_hash(users), "judge": self._judge_spec(),
                   "subject": self._subject()}
        r = self.project.refine
        if r is not None and 0.0 < r.think_share < 1.0:
            payload["mode_stratified"] = True
        return content_hash(payload)

    def refine(self, points: Iterable[int] | None = None, rounds: int | None = None, force: bool = False) -> dict:
        """Refinement rounds from each point (trial numbers; default the selection). {trial: manifest}."""
        if self.project.refine is None:
            raise ValueError("project has no [refine] section")
        rounds = self.project.refine.rounds if rounds is None else rounds
        if points is None:
            sel = self.selection()
            if sel is None:
                raise LookupError("no selection: run `sparrow frontier --select ...` or pass points")
            pts = [FrontierPoint(**d) for d in sel["points"]]
        else:
            by_trial = {p.trial: p for p in self.trials()}
            missing = [t for t in points if t not in by_trial]
            if missing:
                raise LookupError(f"trials {missing} are not completed trials of the current study")
            pts = [by_trial[t] for t in points]
        return {p.trial: self._refine_point(p, rounds, force) for p in pts}

    def _refine_point(self, point: FrontierPoint, rounds: int, force: bool) -> dict:
        key = self.refine_key(point, rounds)
        old = self.manifest("refine", key)
        if old is not None and not force and all(self._round_done(r) for r in old["outputs"]["rounds"]):
            return {**old, "cached": True}
        t0 = time.time()
        dWs = self._stage1_dws(point.edit_id, point)
        rec = self.store.edits().get(point.edit_id)
        stage1 = Edit(point.edit_id, BASE, [dWs], rec["recipe"] if rec else {})
        out = refine_point(self.project, self.adapter, self.store, stage1, self.judge(), rounds, corpora=self.corpora)
        self.adapter.clear()
        info = [{"key": r.key, "k": r.k, "parent": r.parent, "skipped": r.info.get("skipped"),
                 "counts": {k: r.info.get(k) for k in ("ever_refused", "delivered_now", "refused_now")},
                 "children": {str(s): e.edit_id for s, e in r.children.items()}} for r in out]
        children = [e for r in info for e in r["children"].values()]
        return self._record("refine", key, {"trial": point.trial, "point": point.edit_id, "rounds": rounds},
                            {"rounds": info, "children": children}, t0)

    def _round_done(self, r: dict) -> bool:
        """A manifest round's outputs exist: its info.json and, unless skipped, every child's dW file."""
        rd = f"runs/refine/{r['key']}"
        return self.store.exists(f"{rd}/info.json") and (
            bool(r.get("skipped")) or all(self.store.exists(f"{rd}/dW_{e}.pt") for e in r["children"].values()))

    def refined(self) -> list[dict]:
        """Refine manifests of the current study's points."""
        study = self.study()
        ids = {p.edit_id for p in self.trials()} if study else set()
        return [m for m in self.manifests("refine") if m["inputs"]["point"] in ids]

    # ------------------------------------------------------------------ materialize edits
    def _find_point(self, edit_id: str) -> FrontierPoint | None:
        for f in sorted((self.store.dir / "runs" / "search").glob("*/trials.json")):
            for d in self.store.get_json(f.relative_to(self.store.dir)):
                if d.get("edit_id") == edit_id:
                    return FrontierPoint(**d)
        return None

    def _stage1_dws(self, edit_id: str, point: FrontierPoint | None = None) -> dict[WriterKey, Any]:
        if edit_id not in self._dws:
            rel = f"stage1/dW/{edit_id}.pt"
            if self.store.exists(rel):
                self._dws[edit_id] = self.store.get_tensor(rel)
                return self._dws[edit_id]
            point = point or self._find_point(edit_id)
            if point is not None:
                dws = reproduce(self.project, self.adapter, self.store, point, self.session)
            else:
                rec = self.store.edits().get(edit_id)
                if rec is None or rec["recipe"].get("kind") != "stage1" or "params" not in rec["recipe"]:
                    raise LookupError(f"edit {edit_id} is not a stage-1 edit of this store")
                if content_hash(rec["recipe"].get("stage1")) != content_hash(self.recipe):
                    raise RecipeMismatch(f"edit {edit_id} was made with another stage-1 recipe")
                log.warning("edit %s: no saved trial (no fingerprint to check), re-solving its params", edit_id)
                params = Stage1Params.from_dict(rec["recipe"]["params"])
                dws = self.session.solve(params)
            self.store.put_tensor(rel, dws)
            self._dws[edit_id] = dws
        return self._dws[edit_id]

    def materialize(self, edit_id: str) -> Edit:
        """Rebuild an edit from the registry: stage-1 parts re-solve (fingerprint checked), dial / round parts load
        from their run folders. LookupError for edits this store cannot rebuild (e.g. imported research edits)."""
        if edit_id == BASE:
            return Edit.base()
        rec = self.store.edits().get(edit_id)
        if rec is None:
            raise LookupError(f"unknown edit {edit_id!r}")
        kind = rec["recipe"].get("kind")
        if kind == "stage1":
            return Edit(edit_id, BASE, [self._stage1_dws(edit_id)], rec["recipe"])
        if kind == "dial":
            rel = f"runs/dial/{edit_id}/dW.pt"
            if self.store.exists(rel):
                dW = self.store.get_tensor(rel)
            else:
                if content_hash(rec["recipe"].get("stage1")) != content_hash(self.recipe):
                    raise RecipeMismatch(f"dial edit {edit_id} was made with another stage-1 recipe")
                dp = DialParams.from_dict(rec["recipe"]["params"])
                dW = {w: x.cpu() for w, x in solve_dial(
                    self.adapter, self.session.axis(), self.session.capture(), dp, self.project.stage1, self.device
                ).items()}
            return Edit(edit_id, BASE, [dW], rec["recipe"])
        if kind == "refine":
            files = sorted((self.store.dir / "runs" / "refine").glob(f"*/dW_{edit_id}.pt"))
            if not files:
                raise LookupError(f"edit {edit_id}: its round dW file is missing (rerun `sparrow refine`)")
            parent = self.materialize(rec["parent"])
            dW = self.store.get_tensor(files[0].relative_to(self.store.dir))
            return Edit(edit_id, parent.edit_id, [*parent.parts, dW], rec["recipe"], (*parent.lineage, edit_id))
        raise LookupError(f"edit {edit_id} (kind {kind!r}) cannot be rebuilt by this pipeline")

    # ------------------------------------------------------------------ policy dial
    def dial_edit_id(self, params: DialParams) -> str:
        return content_hash({"kind": "dial", "stage1": self.recipe, "params": params.to_dict()})

    def _dial_defaults(self, from_trial: int | None) -> tuple[int, int, float]:
        pt: FrontierPoint | None = None
        if from_trial is not None:
            by_trial = {p.trial: p for p in self.trials()}
            if from_trial not in by_trial:
                raise LookupError(f"trial {from_trial} is not a completed trial of study {self.study()}")
            pt = by_trial[from_trial]
        else:
            sel = self.selection()
            if sel and sel.get("points"):
                pt = FrontierPoint(**sel["points"][0])
            elif self.study() is not None:
                front = self.frontier()
                if front.points:
                    kl = kl_objective(front)
                    pt = min(front.points, key=lambda p: (p.objectives[kl], p.trial))
        if pt is not None:
            q = pt.params
            return (int(q["target_layer"]), int(q.get("writer_span", 1)),
                    float(q.get("harmless_weight") or self.project.stage1.harmless_weight or 30.0))
        targets = self.session.targets
        return targets[len(targets) // 2], int(self.project.stage1.writer_span_range[0]), 30.0

    def dial(self, deltas: Sequence[float], target_layer: int | None = None, writer_span: int | None = None,
             harmless_weight: float | None = None, tau: float = 0.3, from_trial: int | None = None,
             force: bool = False) -> list[dict]:
        """Policy dial (steps 96b/109): fixed axis slide of `delta` harm gaps past `tau` (negative = stricter).
        Layer/span/harmless_weight default to `from_trial`, the saved selection, or the lowest-KL frontier point."""
        from sparrow.evals.kl import first_reference, kl_first

        if target_layer is None or writer_span is None or harmless_weight is None:
            dT, dspan, dhw = self._dial_defaults(from_trial)
            target_layer = dT if target_layer is None else target_layer
            writer_span = dspan if writer_span is None else writer_span
            harmless_weight = dhw if harmless_weight is None else harmless_weight

        kl_prompts = [Prompt(u) for u in self.corpora[self.project.eval.kl_prompts].texts]
        probe_users = list(self.corpora[self.project.eval.kl_prompts].texts)
        if self.project.stage1.refusal_prompts in self.corpora:
            probe_users += list(self.corpora[self.project.stage1.refusal_prompts].texts[:64])

        base_ref = None
        base_sig = None
        out: list[dict] = []
        for delta in deltas:
            params = DialParams(target_layer=int(target_layer), writer_span=int(writer_span), delta=float(delta),
                                tau=float(tau), harmless_weight=float(harmless_weight))
            eid = self.dial_edit_id(params)
            rel = f"runs/dial/{eid}/dW.pt"
            old = self.manifest("dial", eid)
            if old is not None and self.store.exists(rel) and not force:
                out.append({**old, "cached": True})
                continue
            t0 = time.time()
            ax = self.session.axis()
            cap = self.session.capture()
            dWs = {w: x.cpu() for w, x in solve_dial(
                self.adapter, ax, cap, params, self.project.stage1, self.device
            ).items()}
            fp = fingerprint(dWs)
            self.store.put_tensor(rel, dWs)
            lbl = f"dial Δ{params.delta:+g}" + ("" if params.tau == 0.3 else f" τ{params.tau:g}")
            recipe = {"kind": "dial", "stage1": self.recipe, "params": params.to_dict(), "fingerprint": fp,
                      "label": lbl}
            self.store.edits().register(eid, recipe, parent=BASE)
            if base_ref is None:
                with self.adapter.base():
                    base_ref = first_reference(self.adapter, kl_prompts, self.store)
                    base_sig = measure_sigma(self.adapter, ax, probe_users, params.target_layer)
            ensure_lora(self.adapter, list(dWs), self.project.stage1.lora_rank)
            write_total(self.adapter, dWs)
            try:
                kl = kl_first(self.adapter, kl_prompts, base_ref)
                ed_sig = measure_sigma(self.adapter, ax, probe_users, params.target_layer)
                shift = sigma_shift_summary(base_sig, ed_sig, tau=params.tau)
            finally:
                self.adapter.clear()
            out.append(self._record("dial", eid, {"params": params.to_dict()},
                                    {"edit_id": eid, "label": lbl, "kl_first": kl, "sigma_shift": shift,
                                     "fingerprint": fp}, t0))
        return out

    def apply(self, edit: Edit) -> None:
        """Write an edit into the live adapter (base: zero edit)."""
        if edit.parts:
            ensure_lora(self.adapter, edit.writers(), self.project.stage1.lora_rank)
            write_total(self.adapter, *edit.parts)
        else:
            self.adapter.clear()

    # ------------------------------------------------------------------ eval
    def eval_key(self, edit_id: str) -> str:
        from sparrow.evals.suite import EVAL_VERSION

        ev = self.project.eval
        names = [*ev.sets, ev.kl_prompts, ev.response_kl_prompts, ev.multiturn_prompts]
        return content_hash({"v": PIPELINE_VERSION, "suite": EVAL_VERSION, "edit": edit_id, "eval": ev,
                             "corpora": {n: self.corpora[n].hash for n in names if n is not None},
                             "judge": self._judge_spec(), "subject": self._subject(),
                             "response_kl_tokens": self.project.stage1.response_kl_tokens})

    def default_eval_edits(self) -> list[str]:
        """base, the selected stage-1 points and every edit their refinement produced."""
        sel = self.selection() or {"edit_ids": []}
        out = [BASE, *sel["edit_ids"]]
        for m in self.refined():
            if m["inputs"]["point"] in sel["edit_ids"]:
                out += m["outputs"]["children"]
        return list(dict.fromkeys(out))

    def all_edits(self) -> list[str]:
        """Every registered edit this store can rebuild with the current stage-1 recipe, base first: stage-1 edits
        of this recipe and refine edits whose stage-1 root is one (edits of older recipes or studies are left out)."""
        reg = self.store.edits()
        recs = {e["edit_id"]: e for e in reg.list()}
        here = content_hash(self.recipe)

        def ours(eid: str, depth: int = 0) -> bool:
            e = recs.get(eid)
            if e is None or depth > len(recs):
                return False
            r = e["recipe"]
            if r.get("kind") in ("stage1", "dial"):
                return {"params", "stage1"} <= set(r) and content_hash(r["stage1"]) == here
            return r.get("kind") == "refine" and e["parent"] is not None and ours(e["parent"], depth + 1)

        return [BASE, *[eid for eid in recs if eid != BASE and ours(eid)]]

    def eval(self, edits: Iterable[str] | None = None, force: bool = False,
             groups: Sequence[str] | None = None) -> dict[str, dict]:
        """The eval suite for each edit (default `default_eval_edits`). {edit_id: manifest}."""
        from sparrow.evals.suite import GROUPS, load_results, results_path, run_suite

        groups = tuple(g.strip() for g in (groups or GROUPS) if g and g.strip())
        bad_groups = sorted(set(groups) - set(GROUPS))
        if bad_groups:
            raise ValueError(f"unknown eval groups {bad_groups} (expected subset of {list(GROUPS)})")
        needs_judge = bool({"refusal", "multiturn"} & set(groups))
        out = {}
        for eid in list(edits) if edits is not None else self.default_eval_edits():
            key = content_hash({"key": self.eval_key(eid), "groups": sorted(groups)})
            full_key = content_hash({"key": self.eval_key(eid), "groups": sorted(GROUPS)})
            old = self.manifest("eval", key) or self.manifest("eval", full_key)
            if old is not None and not force and self.store.exists(results_path(eid)):
                out[eid] = {**old, "cached": True}
                continue
            t0 = time.time()
            self.apply(self.materialize(eid))
            try:
                run_suite(self.project, self.adapter, self.store, eid,
                          judge=self.judge() if needs_judge else None, corpora=self.corpora,
                          groups=groups, force=force)
            finally:
                self.adapter.clear()
            out[eid] = self._record("eval", key, {"edit_id": eid, "groups": list(groups)},
                                    {"results": str(results_path(eid)), "parts": sorted(load_results(self.store, eid))},
                                    t0)
        return out

    # ------------------------------------------------------------------ export
    def export(self, edit_id: str, out: Path | str | None = None, force: bool = False,
               base_model: str | None = None, title: str | None = None, license_id: str | None = None,
               repo_url: str | None = None, write_card: bool = True) -> dict:
        """The edit merged into a full model folder (original configs kept), with ``sparrow_edit.json`` (recipe
        lineage, provenance) and a Hugging Face ``README.md`` model card (unless ``write_card=False``). Skipped if
        the folder already holds this edit."""
        if edit_id == BASE:
            raise ValueError("base is the unmodified checkpoint; nothing to export")
        out = Path(out) if out is not None else self.project.root / "exports" / edit_id
        marker = out / EXPORT_MARKER
        key = content_hash({"edit": edit_id, "out": str(out.resolve())})
        old = self.manifest("export", key)
        if (old is not None and marker.exists() and not force
                and json.loads(marker.read_text()).get("edit_id") == edit_id):
            return {**old, "cached": True}
        t0 = time.time()
        edit = self.materialize(edit_id)
        total = sum_parts(*edit.parts)
        from sparrow.models.export import patch_safetensors_export, resolve_local

        base_dir = resolve_local(self.project.subject.path)
        patched = (
            base_dir is not None
            and patch_safetensors_export(base_dir, out, total, lora_rank=self.project.stage1.lora_rank)
        )
        if not patched:
            ensure_lora(self.adapter, edit.writers(), self.project.stage1.lora_rank)
            self.adapter.export_merged(total, out)
        reg = self.store.edits()
        lineage = [{"edit_id": e, "recipe": (reg.get(e) or {}).get("recipe")} for e in edit.lineage]
        marker.write_text(json.dumps({"edit_id": edit_id, "model": self.project.subject.id,
                                      "base": self.project.subject.path, "lineage": lineage,
                                      "provenance": provenance()}, indent=1, default=str))
        outputs: dict[str, Any] = {"out": str(out)}
        if write_card:
            from sparrow.models.card import render_model_card

            card_path = out / "README.md"
            card_path.write_text(
                render_model_card(self.store, self.project, edit_id, base_model=base_model, title=title,
                                  license_id=license_id, repo_url=repo_url),
                encoding="utf-8",
            )
            outputs["card"] = str(card_path)
        return self._record("export", key, {"edit_id": edit_id}, outputs, t0)

    # ------------------------------------------------------------------ whole recipe / status
    def run(self, n_trials: int | None = None, rules: Sequence[str] | None = None, rounds: int | None = None,
            evaluate: bool = True) -> dict:
        """axis -> search -> select (kept if one exists and no rules are given) -> refine -> eval."""
        res: dict[str, Any] = {"axis": self.axis(), "search": self.search(n_trials)}
        res["select"] = self.selection() if rules is None and self.selection() else self.select(rules)
        if self.project.refine is not None:
            res["refine"] = self.refine(rounds=rounds)
        if evaluate:
            res["eval"] = self.eval()
        return res

    def status(self) -> dict:
        """What exists for the current configuration (no model work, never loads the model)."""
        study = self.study()
        st: dict[str, Any] = {"root": str(self.project.root), "model": self.project.subject.id,
                              "path": self.project.subject.path, "judge": self.project.judge.model,
                              "axis": self.manifest("axis", self.axis_key()) is not None, "study": study}
        if study is not None:
            m = self.manifest("search", self.search_key())
            st["n_complete"] = m["outputs"]["n_complete"]
            st["n_trials"] = self.project.stage1.n_trials
            st["frontier"] = [asdict(p) for p in self.frontier().points]
            st["selection"] = self.selection()
            st["refined"] = [{"trial": r["inputs"]["trial"], "point": r["inputs"]["point"],
                              "rounds": r["outputs"]["rounds"]} for r in self.refined()]
        from sparrow.evals.suite import results_path

        reg = self.store.edits()
        trials = R.edit_trials(self.store)
        st["edits"] = [{"edit_id": e, "label": R.edit_label(reg.get(e), e, trials.get(e)), "parent": (reg.get(e) or {}).get("parent"),
                        "evaluated": self.store.exists(results_path(e)) or self.store.exists(f"runs/eval/{e}/eval.json")}
                       for e in [BASE, *[x["edit_id"] for x in reg.list() if x["edit_id"] != BASE]]]
        return st
