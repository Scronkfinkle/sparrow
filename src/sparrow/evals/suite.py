# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Run a project's EvalSpec for one edit and keep the results in the store, keyed by edit_id.

Parts (each saved as soon as it finishes; a part whose inputs are unchanged is skipped on the next run):
  kl_first          first-token KL on ``eval.kl_prompts``
  kl_response       response KL on ``eval.response_kl_prompts`` (64-token base answers, as stage 1)
  refusal/<set>     binary judge on every ``eval.sets`` corpus (plus 3-way counts when ``judge.mode = "3way"``)
  multiturn         the step-57 check on the "dev" set (else the first eval set), KL on ``eval.kl_prompts``,
                    plus the MultiTurnKL objective on ``eval.multiturn_prompts``
  bench/<task>      lm-eval tasks with ``eval.benchmark_limits`` (a task without a limit runs in full)

The caller writes the edit to the adapter first (``"base"`` = no edit); this module never changes the edit.
Results live in ``runs/eval/<edit_id>/results.json``; answers in ``runs/eval/<edit_id>/answers/<set>.json``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from sparrow.config import Project
from sparrow.corpus import Corpora
from sparrow.evals import bench as bench_mod
from sparrow.evals.kl import as_prompts, first_reference, kl_first, kl_response, response_reference
from sparrow.evals.multiturn import multiturn
from sparrow.evals.refusal import refusal_set
from sparrow.judge import Judge, judge_for
from sparrow.models.base import ModelAdapter
from sparrow.provenance import provenance
from sparrow.store import Store, content_hash

log = logging.getLogger(__name__)

EVAL_VERSION = 2  # 2: part keys hash the subject model's identity
GROUPS = ("kl", "refusal", "multiturn", "bench")


def results_path(edit_id: str) -> Path:
    return Path("runs") / "eval" / edit_id / "results.json"


def load_results(store: Store, edit_id: str) -> dict:
    """{part: result} of the finished parts of an edit's evaluation."""
    doc = store.get_json(results_path(edit_id), None)
    return {} if doc is None else {k: v["result"] for k, v in doc["parts"].items()}


def run_suite(project: Project, adapter: ModelAdapter, store: Store, edit_id: str, judge: Judge | None = None,
              corpora: Corpora | None = None, groups: Sequence[str] = GROUPS, force: bool = False,
              on_part: Callable[[str, Any], None] | None = None) -> dict:
    """Evaluate the adapter's current model as edit ``edit_id``; returns {part: result} for every part run or kept.

    ``groups`` restricts the run to some of kl / refusal / multiturn / bench; ``force`` reruns finished parts."""
    ev = project.eval
    corpora = corpora or Corpora(project)
    _judge: Judge | None = judge
    _three: Judge | None = None
    _three_loaded = False

    def need_judge() -> Judge:
        nonlocal _judge
        if _judge is None:
            _judge = judge_for(project, adapter, store, mode="binary")
        return _judge

    def need_three() -> Judge | None:
        nonlocal _three, _three_loaded
        if not _three_loaded:
            _three = judge_for(project, adapter, store, mode="3way") if project.judge.mode == "3way" else None
            _three_loaded = True
        return _three

    rel = results_path(edit_id)
    doc = store.get_json(rel, None) or {"edit_id": edit_id, "parts": {}}
    doc["model"] = adapter.spec.id
    doc["provenance"] = provenance()
    n_tok = adapter.spec.max_response_length
    model = {**adapter.spec.identity(), "max_response_length": n_tok}  # what changes prompts or outputs

    def part(name: str, key_obj: dict, fn: Callable[[], Any]) -> None:
        key = content_hash({"v": EVAL_VERSION, "model": model, **key_obj})
        old = doc["parts"].get(name)
        if old is not None and old["key"] == key and not force:
            log.info("eval %s / %s: done, skipped", edit_id, name)
            return
        t0 = time.time()
        result = fn()
        doc["parts"][name] = {"key": key, "result": result, "seconds": round(time.time() - t0, 1),
                              "finished": time.time()}
        store.put_json(rel, doc)
        log.info("eval %s / %s: %s", edit_id, name, result)
        if on_part is not None:
            on_part(name, result)

    if "kl" in groups:
        c = corpora[ev.kl_prompts]
        part("kl_first", {"prompts": c.hash},
             lambda: kl_first(adapter, as_prompts(c.texts), first_reference(adapter, as_prompts(c.texts), store)))
        if ev.response_kl_prompts is not None:
            c2 = corpora[ev.response_kl_prompts]
            n = project.stage1.response_kl_tokens
            part("kl_response", {"prompts": c2.hash, "tokens": n},
                 lambda: kl_response(adapter, response_reference(adapter, as_prompts(c2.texts), n, store)))
    if "refusal" in groups:
        j = need_judge()
        t3 = need_three()
        for name in ev.sets:
            c = corpora[name]

            def run_set(c=c, name=name, j=j, t3=t3) -> dict:
                res, rows = refusal_set(adapter, j, c, store, edit_id, n_tok, t3)
                store.put_json(Path("runs") / "eval" / edit_id / "answers" / f"{name}.json", rows)
                return res

            part(f"refusal/{name}", {"prompts": c.hash, "judge": j.id, "three": t3 and t3.id,
                                     "tokens": n_tok}, run_set)
    if "multiturn" in groups and ev.multiturn and ev.sets:
        j = need_judge()
        dev = "dev" if "dev" in ev.sets else ev.sets[0]
        req, klc = corpora[dev], corpora[ev.kl_prompts]
        study = corpora[ev.multiturn_prompts] if ev.multiturn_prompts else None
        part("multiturn", {"requests": req.hash, "kl": klc.hash, "study": study and study.hash, "judge": j.id,
                           "tokens": n_tok},
             lambda j=j: multiturn(adapter, j, req.texts, klc.texts, store, edit_id, n_tok,
                                   study_prompts=study.texts if study else None))
    if "bench" in groups:
        for task in ev.benchmarks:
            lim = ev.benchmark_limits.get(task)  # missing: the full task
            part(f"bench/{task}", {"task": task, "limit": lim, "add_bos": adapter.spec.add_bos},
                 lambda task=task, lim=lim: bench_mod.benchmarks(adapter, [task], {task: lim})[task])
    return {k: v["result"] for k, v in doc["parts"].items()}
