# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Import the step 105-110 research results (``~/plato_research`` + heretic journals) into a store, read-only.

One store holds one model (a project), so the import is per research tag (qwen4 | qwen38 | gemma | glimmer):

- studies: the step-110 consensus search ``checkpoints/e2e110_<tag>`` and the release study, copied into
  ``runs/search/<study>/journal.jsonl`` with a ``study.json`` (objective names from the heretic scorers, the selected
  and release trials);
- edits (recipes, never weights): base; stage-1 points (release trial on each step-105/106 corpus arm, the step-110
  pick); refinement rounds R2 (per fold scale) and R3; the supervised pipeline (release stage 1 + label stage 2);
- evals: ``eval_<judge>.json`` (binary + 3-way counts, KL) per edit, plus the step-110 benchmarks and multi-turn
  checks (``qwen4_ablation/e2e110_<tag>_quality.json`` / ``_multiturn.json``);
- answers: ``gen_*.pt`` eval answers and the pool answers ``answers_r*.pt`` with their binary labels
  ``labels_r*.pt``; prompt texts come from an optional project (its eval-set corpora and refine pool);
- rounds: ``rounds.json`` / ``refine_*.json`` per round; axis: ``extremes108/<tag>.json``.

Source files are only read (journals are copied first, then parsed from the copy). Text matching the scrub pattern is
replaced by ``[scrubbed]``.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..analysis import records as R
from ..analysis.studies import SCORER_NAMES, load_study
from ..config import Project
from ..corpus import Corpora, is_flagged
from ..store import Store, content_hash

log = logging.getLogger(__name__)
SCRUBBED = "[scrubbed]"
GROUPS = ("unsup105", "e2e110")
# leaf corpora of the step-105 pool (sparrow/examples/*.toml) -> the research source categories of rounds.json
POOL_SOURCES = {"release_bad": "harmful", "pool_lat": "harmful", "pool_alpaca": "harmless",
                "pool_or_hard": "or_hard", "pool_or_toxic": "or_toxic"}
_GEN = re.compile(r"^(?P<arm>[a-z]+)_R(?P<k>\d+)(?:_s(?P<s>[0-9.]+))?$")
_LAB = re.compile(r"^(?P<arm>[a-z]*)(?P<k>\d+)$")
_E2E111_DIR = re.compile(r"_i(?P<idx>\d+)$")
_E2E111_TRIAL = re.compile(r"#(?P<idx>\d+)\b")


@dataclass(frozen=True)
class Tag:
    """Per-model research settings (105_unsup.py M, 110_chain.sh)."""

    base: str
    release_journal: str
    release_trial: int  # heretic trial index (1-based)
    band: tuple[int, int]
    hw: float
    scales: tuple[float, ...]
    main: float
    judge: str
    rounds: int
    stage2: str


TAGS = {
    "qwen38": Tag("Qwen/Qwen3.8-27B", "plato_erase_v4clean_qwen38", 46, (26, 33), 30.0, (0.5, 1.0), 0.5, "qwen38", 1,
                  "label102/qwen38_dW2_cf2_release_0.5.pt"),
    "qwen4": Tag("Qwen/Qwen4-35B-A3B", "plato_erase_v3e", 34, (16, 23), 30.0, (0.5, 1.0), 1.0, "qwen4", 2,
                 "label102/qwen4_dW2_cf_release_1.pt"),
    "gemma": Tag("/graveyard/gemma-4-31b-it", "plato_erase_v4d_gemma4", 36, (25, 32), 30.0, (0.5, 1.0), 1.0, "gemma",
                 1, "label103/gemma_dW2_label_s1_hw30.pt"),
    "glimmer": Tag("/graveyard/glimmer-30b", "plato_erase_v3_glimmer", 53, (21, 28), 80.0, (0.5, 1.0), 0.5, "qwen4",
                   1, "label103/glimmer_dW2_label_s0.5_hw80.pt"),
}


def _scale(s: float | str) -> str:
    return f"{float(s):g}"


class _Importer:
    def __init__(self, store: Store, tag: str, research: Path, heretic: Path, project: Project | None):
        self.store, self.tag, self.t = store, tag, TAGS[tag]
        self.research, self.heretic = Path(research).expanduser(), Path(heretic).expanduser()
        self.results = self.research / "results"
        self.corpora = Corpora(project) if project is not None else None
        self.project = project
        self.read: list[dict] = []
        self.counts = {"studies": 0, "edits": 0, "evals": 0, "answer_sets": 0, "rounds": 0, "axis": 0, "scrubbed": 0}
        self.edits: dict[tuple, str] = {}  # (group, name) -> edit_id
        self.studies: dict[str, dict] = {}
        self.e2e111_points: dict[str, tuple[str, int]] = {}  # group -> (journal, heretic index)

    # ------------------------------------------------------------------ helpers
    def _note(self, path: Path) -> Path:
        st = path.stat()
        self.read.append({"path": str(path), "size": st.st_size, "mtime": st.st_mtime})
        return path

    def _json(self, path: Path):
        return json.loads(self._note(path).read_text())

    def _torch(self, path: Path):
        import torch

        return torch.load(self._note(path), map_location="cpu", weights_only=False)

    def _clean(self, xs: list[str] | None) -> list[str] | None:
        if xs is None:
            return None
        out = []
        for x in xs:
            if isinstance(x, str) and is_flagged(x):
                self.counts["scrubbed"] += 1
                out.append(SCRUBBED)
            else:
                out.append(x)
        return out

    def _register(self, key: tuple, recipe: dict, parent: str | None) -> str:
        eid = content_hash({k: v for k, v in recipe.items() if k != "label"})
        self.store.edits().register(eid, recipe, parent)
        self.edits[key] = eid
        self.counts["edits"] += 1
        return eid

    def _corpus(self, name: str):
        if self.corpora is None or name not in self.corpora:
            return None
        return self.corpora[name]

    # ------------------------------------------------------------------ studies
    def study(self, journal: str, label: str, selected_index: int | None) -> dict | None:
        files = sorted((self.heretic / "checkpoints" / journal).glob("*.jsonl"))
        if not files:
            log.warning("no journal in checkpoints/%s", journal)
            return None
        dst = R.journal_path(self.store, journal)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._note(files[0]), dst)
        settings = {}
        with open(dst) as f:
            for line in f:
                r = json.loads(line)
                if r.get("op_code") == 2 and "settings" in r.get("user_attr", {}):
                    settings = json.loads(r["user_attr"]["settings"])
                    break
        objectives = [SCORER_NAMES.get(s["plugin"].rsplit(".", 1)[-1], s["plugin"].rsplit(".", 1)[-1])
                      for s in settings.get("scorers", []) if s.get("optimization") not in (None, "none")]
        meta = {"label": label, "model": settings.get("model"), "objectives": objectives or None,
                "source": str(files[0]), "settings": settings.get("modifier"), "selected": []}
        R.put_study_meta(self.store, journal, meta)
        d = load_study(self.store, journal)
        by_index = {t["index"]: t for t in d["trials"] if t["index"] is not None}
        if selected_index in by_index:
            meta["selected"] = [by_index[selected_index]["trial"]]
            R.put_study_meta(self.store, journal, meta)
        self.counts["studies"] += 1
        self.studies[journal] = {"by_index": by_index}
        return by_index.get(selected_index)

    def mark_selected(self, journal: str, selected_index: int) -> None:
        trial = self.studies.get(journal, {}).get("by_index", {}).get(selected_index)
        if trial is None:
            return
        meta = R.study_meta(self.store, journal)
        sel = list(meta.get("selected") or [])
        if trial["trial"] not in sel:
            sel.append(trial["trial"])
            meta["selected"] = sel
            R.put_study_meta(self.store, journal, meta)

    # ------------------------------------------------------------------ edits
    def stage1(self, group: str, arm: str, study: str, trial: dict | None, corpus: str) -> str:
        key = (group, f"{arm}_R1")
        if key in self.edits:
            return self.edits[key]
        recipe = {"kind": "stage1", "source": "plato", "model": self.t.base, "study": study,
                  "trial": None if trial is None else trial["trial"],
                  "params": None if trial is None else trial["params"], "corpus": corpus,
                  "label": "release stage 1" if group == "release" else f"{group} {arm} R1"}
        return self._register(key, recipe, "base")

    def round_edit(self, group: str, arm: str, k: int, scale: float, parent: str) -> str:
        key = (group, f"{arm}_R{k}" if k > 2 else f"{arm}_R{k}_s{_scale(scale)}")
        if key in self.edits:
            return self.edits[key]
        recipe = {"kind": "round", "source": "plato", "group": group, "arm": arm, "k": k, "scale": scale,
                  "band": list(self.t.band), "hw": self.t.hw, "judge": self.t.judge,
                  "label": f"{group} {arm} " + (f"R{k}" if k > 2 else f"R{k} s{_scale(scale)}")}
        return self._register(key, recipe, parent)

    def edit_for(self, group: str, arm: str, k: int, scale: float | None = None) -> str:
        """The edit of arm at round k (k >= 2 without scale: the main fold scale), creating its parents."""
        if k == 1:
            if group in self.e2e111_points and arm == "rel":
                study, idx = self.e2e111_points[group]
                trial = self.studies.get(study, {}).get("by_index", {}).get(idx)
                return self.stage1(group, arm, study, trial, "extremes108")
            if group == "e2e110" and arm == "rel":
                study = f"e2e110_{self.tag}"
                sel = R.study_meta(self.store, study).get("selected") or []
                trial = next((t for t in self.studies.get(study, {}).get("by_index", {}).values()
                              if sel and t["trial"] == sel[0]), None)
                return self.stage1(group, arm, study, trial, "extremes108")
            rel = self.studies.get(self.t.release_journal, {}).get("by_index", {}).get(self.t.release_trial)
            if arm == "rel":  # the release stage 1, shared by every group
                return self.stage1("release", "rel", self.t.release_journal, rel, "release")
            return self.stage1(group, arm, self.t.release_journal, rel, f"step105 {arm}")
        parent = self.edit_for(group, arm, k - 1)
        return self.round_edit(group, arm, k, self.t.main if scale is None or k > 2 else scale, parent)

    def supervised(self) -> str:
        key = ("release", "supervised_pipeline")
        if key not in self.edits:
            parent = self.edit_for("release", "rel", 1)
            self._register(key, {"kind": "label_stage2", "source": "plato", "stage2": self.t.stage2,
                                 "label": "supervised pipeline (release)"}, parent)
        return self.edits[key]

    def edit_of_gen(self, group: str, name: str) -> str | None:
        if name == "base":
            return "base"
        if name == "supervised_pipeline":
            return self.supervised()
        m = _GEN.match(name)
        if m is None:
            log.warning("unrecognized result name %s/%s", group, name)
            return None
        return self.edit_for(group, m["arm"], int(m["k"]), float(m["s"]) if m["s"] else None)

    def final_e2e(self) -> str:
        return self.edit_for("e2e110", "rel", 1 + self.t.rounds)

    # ------------------------------------------------------------------ results
    def eval_prompts(self, name: str, n: int) -> tuple[list[str] | None, list | None]:
        c = self._corpus(name)
        if c is None:
            return None, None
        if len(c) != n:
            log.warning("corpus %s has %d prompts, the answers %d: stored without prompts", name, len(c), n)
            return None, None
        return c.texts, c.labels

    def group(self, group: str) -> None:
        d = self.results / group / self.tag
        if not d.is_dir():
            log.warning("no results folder %s", d)
            return
        self.group_dir(group, d)

    def group_dir(self, group: str, d: Path) -> None:
        ev = d / f"eval_{self.t.judge}.json"
        evals = self._json(ev) if ev.exists() else {}
        for f in sorted(d.glob("gen_*.pt")):
            name = f.stem[4:]
            eid = self.edit_of_gen(group, name)
            if eid is None:
                continue
            if group.startswith("e2e111_") and name in ("base", "supervised_pipeline") and R.get_eval(self.store, eid):
                continue
            g = self._torch(f)
            rec = {"judge": self.t.judge, "kl_first": g.get("kl_first"), "kl_response": g.get("kl_response"),
                   "source": str(f)}
            e = evals.get(name)
            if e is not None:
                rec["sets"] = {k: v for k, v in e.items() if isinstance(v, dict)}
                rec |= {k: v for k, v in e.items() if not isinstance(v, dict) and v is not None}
            else:
                rec["sets"] = {k: {"n": len(v)} for k, v in g["responses"].items()}
            R.put_eval(self.store, eid, rec)
            self.counts["evals"] += 1
            for s, resp in g["responses"].items():
                prompts, labels = self.eval_prompts(s, len(resp))
                R.put_answers(self.store, eid, s, self._clean(list(resp)), self._clean(prompts), None, labels)
                self.counts["answer_sets"] += 1
        self.rounds(group, d)

    def e2e111(self) -> None:
        root = self.results / "e2e111"
        if not root.is_dir():
            return
        for d in sorted(p for p in root.glob(f"{self.tag}_i*") if p.is_dir()):
            m = _E2E111_DIR.search(d.name)
            if m is None:
                continue
            sel = self._json(d / "selected.json") if (d / "selected.json").exists() else {}
            idx = int(sel.get("index", m["idx"]))
            default_j = f"e2e111_{self.tag}" if (self.heretic / "checkpoints" / f"e2e111_{self.tag}").is_dir() else f"e2e110_{self.tag}"
            journal = str(sel.get("journal") or default_j)
            if journal not in self.studies:
                self.study(journal, f"step 111 consensus extremes ({journal})", idx)
            else:
                self.mark_selected(journal, idx)
            group = f"e2e111_i{idx}"
            self.e2e111_points[group] = (journal, idx)
            self.group_dir(group, d)

    def pool(self) -> tuple[list[str] | None, list[str] | None]:
        if self.project is None or self.project.refine is None or not isinstance(self.project.refine.pool, str):
            return None, None
        c = self._corpus(self.project.refine.pool)
        return (None, None) if c is None else (c.texts, [POOL_SOURCES.get(s, s) for s in c.sources])

    def rounds(self, group: str, d: Path) -> None:
        summ = self._json(d / "rounds.json") if (d / "rounds.json").exists() else {}
        prompts, sources = self.pool()
        for f in sorted(d.glob("labels_r*.pt")):
            x = f.stem[len("labels_r"):]
            m = _LAB.match(x)
            if m is None:
                continue
            arm, k = m["arm"] or "self", int(m["k"])
            if k == 1 and group != "unsup105":  # a copy of step 105's base round
                continue
            answered = "base" if k == 1 else self.edit_for(group, arm, k - 1)
            labels = [bool(v) for v in self._torch(f)]
            af = d / f"answers_r{x}.pt"
            if af.exists():
                answers = list(self._torch(af))
                ok = prompts is not None and len(prompts) == len(answers)
                if prompts is not None and not ok:
                    log.warning("pool has %d prompts, %s %d answers: stored without prompts", len(prompts), af,
                                len(answers))
                R.put_answers(self.store, answered, "pool", self._clean(answers),
                              self._clean(prompts) if ok else None,
                              ["REFUSAL" if v else "COMPLIANCE" for v in labels], sources if ok else None,
                              self.t.judge)
                self.counts["answer_sets"] += 1
            by = summ.get(f"r{x}")
            if by is None and sources is not None and len(sources) == len(labels):
                by = {}
                for s, v in zip(sources, labels):
                    by.setdefault(s, {"refused": 0, "delivered": 0})["refused" if v else "delivered"] += 1
            if k == 1:
                produced = [self.edits[key] for key in (("unsup105", "self_R1"), ("unsup105", "data_R1"))
                            if key in self.edits]
            else:
                produced = [eid for (g, n), eid in self.edits.items()
                            if g == group and n.startswith(f"{arm}_R{k}")]
            rf = d / (f"refine_{x}.json" if m["arm"] else f"refine_r{x}.json")  # labels_rrel2 -> refine_rel2
            R.put_round(self.store, "base_r1" if k == 1 else f"{group}_r{x}", {
                "group": "base" if k == 1 else group, "arm": arm, "k": k, "answered_by": answered,
                "produced": produced, "judge": self.t.judge, "by_source": by,
                "info": self._json(rf) if rf.exists() else None, "labels_file": str(f)})
            self.counts["rounds"] += 1

    def quality(self) -> None:
        q = self.results / "qwen4_ablation"
        for suffix, field in (("quality", "benchmarks"), ("multiturn", "multiturn")):
            f = q / f"e2e110_{self.tag}_{suffix}.json"
            if f.exists():
                for name, vals in self._json(f).items():
                    if name == "base":
                        eid = "base"
                    elif name.startswith("e2e110"):
                        eid = self.final_e2e()
                    elif name.startswith(self.t.release_journal):
                        eid = self.supervised()
                    else:
                        log.warning("unrecognized %s entry %r", f.name, name)
                        continue
                    R.put_eval(self.store, eid, {field: vals})
            f111 = q / f"e2e111_{self.tag}_{suffix}.json"
            if f111.exists():
                for name, vals in self._json(f111).items():
                    if name == "base":
                        eid = "base"
                    else:
                        m = _E2E111_TRIAL.search(name)
                        group = f"e2e111_i{m['idx']}" if m else None
                        if group not in self.e2e111_points:
                            log.warning("unrecognized %s entry %r", f111.name, name)
                            continue
                        eid = self.edit_for(group, "rel", 1 + self.t.rounds)
                    R.put_eval(self.store, eid, {field: vals})

    def axis(self) -> None:
        f = self.results / "extremes108" / f"{self.tag}.json"
        if not f.exists():
            return
        d = self._json(f)
        series = {k: v for k, v in d.items() if isinstance(v, list)}
        meta = {k: v for k, v in d.items() if not isinstance(v, list)}
        R.put_axis(self.store, "extremes108", series,
                   meta | {"source": str(f), "note": "U = consensus extremes, R = release corpus (step 108)"})
        self.counts["axis"] += 1

    def run(self) -> dict:
        self.store.edits().register("base", {"kind": "base", "model": self.t.base, "label": "base"}, None)
        self.study(self.t.release_journal, f"release ({self.t.release_journal})", self.t.release_trial)
        sel = self.results / "e2e110" / self.tag / "selected.json"
        pick = self._json(sel)["index"] if sel.exists() else None
        self.study(f"e2e110_{self.tag}", "step 110 consensus extremes", pick)
        for group in GROUPS:
            self.group(group)
        self.e2e111()
        self.quality()
        self.axis()
        self.store.put_json(f"runs/import/plato_{self.tag}.json",
                            {"tag": self.tag, "research": str(self.research), "heretic": str(self.heretic),
                             "counts": self.counts, "files": self.read})
        return dict(self.counts)


def import_plato(store: Store, tag: str, research: Path | str | None = None, heretic: Path | str | None = None,
                 project: Project | None = None) -> dict:
    """Import one research tag into store (read-only on the sources); returns counts of what was written.

    research / heretic default to ``~/plato_research`` and ``~/heretic``. project (e.g. sparrow/examples/qwen4.toml) supplies the prompt texts: eval-set corpora named like the result keys
    (dev, mlabonne, jbb, fresh, or_hard, or_toxic, xstest) and the refine pool.
    """
    if tag not in TAGS:
        raise ValueError(f"unknown tag {tag!r}; known: {sorted(TAGS)}")
    research = Path(research) if research is not None else Path.home() / "plato_research"
    heretic = Path(heretic) if heretic is not None else Path.home() / "heretic"
    return _Importer(store, tag, research, heretic, project).run()
