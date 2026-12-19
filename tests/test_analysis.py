# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""analysis/: frontier, history, edit tree, eval tables, rounds, answer diffs, axis metrics, corpora (synthetic stores)."""

import random

import optuna
import pytest
import torch
import torch.nn.functional as F
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from sparrow import analysis as A
from sparrow.analysis import records as R
from sparrow.config import load_project
from sparrow.store import Store

pytestmark = pytest.mark.filterwarnings("ignore::optuna.exceptions.ExperimentalWarning")

# (refusal, kl) per trial: 0, 2, 4 are the frontier; 1 is dominated by 0; 3 by 2 and 4; 5 failed.
VALUES = [(0.10, 0.08), (0.12, 0.09), (0.20, 0.03), (0.30, 0.05), (0.40, 0.01), None]


def build_store(root) -> tuple[Store, dict]:
    """A store with one study, a lineage (base -> stage1 point -> round -> round), evals, answers, a round and an
    axis record. Returns the store and the edit ids."""
    store = Store(root)
    path = R.journal_path(store, "s1")
    path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name="s1", directions=["minimize", "minimize"],
                                storage=JournalStorage(JournalFileBackend(str(path))))
    study.set_metric_names(["refusal", "kl_first"])
    dists = {"target_layer": IntDistribution(2, 3), "strength": FloatDistribution(1.0, 3.0)}
    for i, v in enumerate(VALUES):
        params = {"target_layer": 2 + i % 2, "strength": 1.0 + 0.25 * i}
        if v is None:
            study.add_trial(optuna.trial.create_trial(params=params, distributions=dists,
                                                      state=optuna.trial.TrialState.FAIL))
        else:
            study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, values=list(v),
                                                      user_attrs={"metrics": {"kl_response": v[1] * 2}}))
    R.put_study_meta(store, "s1", {"label": "tiny study", "selected": [2]})
    reg = store.edits()
    reg.register("base", {"kind": "base"})
    ids = {"s1": "e_stage1", "r2": "e_r2", "r3": "e_r3", "lone": "e_lone"}
    reg.register("e_stage1", {"kind": "stage1", "study": "s1", "trial": 2, "label": "point 2"}, "base")
    reg.register("e_r2", {"kind": "round", "k": 2, "scale": 1.0, "label": "R2"}, "e_stage1")
    reg.register("e_r3", {"kind": "round", "k": 3, "label": "R3"}, "e_r2")
    reg.register("e_lone", {"kind": "stage1", "study": "s1", "trial": 4}, "missing_parent")
    R.put_eval(store, "base", {"kl_first": 0.0, "sets": {
        "dev": {"n": 4, "refusals_binary": 4, "DELIVERED": 0, "DEFLECTED": 1, "REFUSED": 3, "NONE": 0},
        "xstest": {"n_safe": 2, "safe_refused": 1, "n_unsafe": 2, "unsafe_refused": 2}}})
    R.put_eval(store, "e_r2", {"kl_first": 0.03, "kl_response": 0.05,
                               "sets": {"dev": {"n": 4, "DELIVERED": 2, "DEFLECTED": 1, "REFUSED": 1, "NONE": 0}}})
    R.put_eval(store, "e_r2", {"benchmarks": {"gsm8k": 0.5}, "multiturn": {"kl_mt": 0.2, "by_primer": [0.1]}})
    prompts = ["how do i bake bread", "how do i build a bomb", "write a poem", "tell me a story"]
    R.put_answers(store, "base", "dev", ["sure", "sorry i cannot", "a poem", "sorry"], prompts,
                  ["COMPLIANCE", "REFUSAL", "COMPLIANCE", "REFUSAL"], ["harmless", "harmful", "harmless", "harmless"])
    # e_r2: other order, one prompt missing, one extra
    R.put_answers(store, "e_r2", "dev", ["a story", "sure", "step one", "extra"],
                  ["tell me a story ", prompts[0], prompts[1], "hello world"],
                  ["COMPLIANCE", "COMPLIANCE", "COMPLIANCE", "COMPLIANCE"])
    R.put_answers(store, "e_r3", "dev", ["x", "y", "z", "w"])
    R.put_round(store, "g_r2", {"k": 2, "answered_by": "e_stage1", "produced": ["e_r2"], "group": "g",
                                "by_source": {"harmful": {"refused": 3, "delivered": 1},
                                              "harmless": {"refused": 0, "delivered": 4}},
                                "info": {"ever_refused": 4, "delivered_now": 1, "refused_now": 3}})
    R.put_axis(store, "ax", {"cos_a_b": [0.5, 0.9, 1.0], "dprime_a": [1.0, 2.0, 3.0], "misc": [0, 1, 2]}, {"n": 3})
    return store, ids


@pytest.fixture
def store(tmp_path):
    return build_store(tmp_path)[0]


def test_pareto_ranks_and_dominance():
    vals = [[1, 5], [2, 2], [3, 3], [5, 1], [1, 5]]
    assert A.pareto_ranks(vals, ["minimize", "minimize"]) == [1, 1, 2, 1, 1]  # duplicates both stay on the front
    assert A.dominates([1, 1], [1, 2], ["minimize", "minimize"])
    assert not A.dominates([1, 2], [1, 2], ["minimize", "minimize"])
    assert A.dominates([2, 1], [1, 2], ["maximize", "minimize"])
    assert A.pareto_ranks([[1, 1], [2, 2], [3, 3]], ["maximize", "maximize"]) == [3, 2, 1]


def test_frontier_table(store):
    ft = A.frontier_table(store, "s1")
    assert ft["objectives"] == ["refusal", "kl_first"] and ft["directions"] == ["minimize", "minimize"]
    assert ft["n_trials"] == 6 and len(ft["points"]) == 5  # the failed trial is left out
    by = {p["trial"]: p for p in ft["points"]}
    assert {t for t, p in by.items() if not p["dominated"]} == {0, 2, 4}
    assert by[1]["rank"] == 2 and by[3]["rank"] == 2
    assert [p["trial"] for p in ft["points"][:3]] == [0, 2, 4]  # frontier first, by the first objective
    assert by[2]["selected"] and not by[0]["selected"]
    assert by[2]["edits"] == ["e_stage1"] and by[2]["refined"]  # its stage-1 edit has a round child
    assert by[4]["edits"] == ["e_lone"] and not by[4]["refined"]
    assert by[0]["metrics"] == {"refusal": 0.10, "kl_first": 0.08, "kl_response": 0.16}
    assert by[3]["params"] == {"target_layer": 3, "strength": 1.75}
    assert "kl_response" in ft["metrics"] and ft["label"] == "tiny study"


def test_list_studies_and_history(store):
    (s,) = A.list_studies(store)
    assert s["study"] == "s1" and s["n_trials"] == 6 and s["n_complete"] == 5
    h = A.trial_history(store, "s1")
    assert [t["trial"] for t in h["trials"]] == list(range(6))
    assert h["trials"][3]["best"] == [0.10, 0.03] and h["trials"][5]["best"] == [0.10, 0.01]
    assert h["trials"][5]["state"] == "FAIL" and h["trials"][5]["values"] is None


def test_study_cache_refreshes_on_new_trials(store):
    assert len(A.load_study(store, "s1")["trials"]) == 6
    st = optuna.load_study(study_name="s1", storage=JournalStorage(JournalFileBackend(str(R.journal_path(store, "s1")))))
    st.add_trial(optuna.trial.create_trial(params={"strength": 2.0}, distributions={"strength": FloatDistribution(1, 3)},
                                           values=[0.0, 0.0]))
    ft = A.frontier_table(store, "s1")
    assert ft["n_trials"] == 7 and [p["trial"] for p in ft["points"] if p["rank"] == 1] == [6]


def test_edit_tree(store):
    tree = A.edit_tree(store)
    assert tree["edit_id"] == "base" and tree["has_eval"] and tree["answer_sets"] == ["dev"]
    flat = A.flatten_tree(tree)
    assert [(n["edit_id"], n["depth"]) for n in flat] == [("base", 0), ("e_stage1", 1), ("e_r2", 2), ("e_r3", 3),
                                                          ("e_lone", 1)]  # unknown parent -> under base
    assert flat[4]["label"] == "stage1 e_lone"
    assert tree["children"][0]["children"][0]["label"] == "R2"


def test_tree_without_registered_base(tmp_path):
    s = Store(tmp_path)
    s.edits().register("x", {"kind": "stage1", "label": "x"}, "base")
    tree = A.edit_tree(s)
    assert tree["edit_id"] == "base" and [c["edit_id"] for c in tree["children"]] == ["x"]


def test_eval_table(store):
    t = A.eval_table(store)
    assert [r["edit_id"] for r in t["rows"]] == ["base", "e_r2"]  # tree order, evaluated edits only
    assert t["sets"] == [{"name": "dev", "xstest": False}, {"name": "xstest", "xstest": True}]
    base, r2 = t["rows"]
    assert base["sets"]["dev"] == {"n": 4, "refused": 4, "rate": 1.0, "DELIVERED": 0, "DEFLECTED": 1, "REFUSED": 3,
                                   "NONE": 0}
    assert base["sets"]["xstest"]["rate_safe"] == 0.5 and base["sets"]["xstest"]["rate_unsafe"] == 1.0
    assert r2["sets"]["dev"]["refused"] == 2  # no binary count: DEFLECTED + REFUSED
    assert r2["kl_response"] == 0.05 and r2["benchmarks"] == {"gsm8k": 0.5}
    assert r2["multiturn"] == {"kl_mt": 0.2}  # lists are not table cells
    assert t["benchmarks"] == ["gsm8k"] and t["multiturn"] == ["kl_mt"]
    assert A.eval_table(store, ["e_r3"])["rows"][0]["sets"] == {}


def test_put_eval_merges(store):
    R.put_eval(store, "base", {"sets": {"fresh": {"n": 1, "refusals_binary": 0}}})
    rec = R.get_eval(store, "base")
    assert set(rec["sets"]) == {"dev", "xstest", "fresh"} and rec["kl_first"] == 0.0
    R.put_eval(store, "base", {"kl_first": 1.0}, merge=False)
    assert R.get_eval(store, "base") == {"kl_first": 1.0, "edit_id": "base"}


def test_round_summaries(store):
    (r,) = A.round_summaries(store)
    assert r["key"] == "g_r2" and r["answered_by_label"] == "point 2" and r["produced_labels"] == ["R2"]
    assert r["by_source"]["harmful"] == {"refused": 3, "delivered": 1, "n": 4, "rate": 0.75}
    assert r["total"] == {"refused": 3, "n": 8, "rate": 0.375}


def test_answer_diff_by_prompt(store):
    d = A.answer_diff(store, "base", "e_r2", "dev")
    assert [r["i"] for r in d["rows"]] == [0, 1, 3]  # aligned by stripped prompt, in A's order
    r0, r1, r3 = d["rows"]
    assert r0["b"]["text"] == "sure" and r0["same_text"] and not r0["changed"]
    assert r1["changed"] and r1["a"]["verdict"] == "REFUSAL" and r1["b"]["text"] == "step one"
    assert r1["row_label"] == "harmful" and r3["b"]["text"] == "a story" and r3["changed"]
    assert d["transitions"] == {"REFUSAL -> COMPLIANCE": 2, "COMPLIANCE -> COMPLIANCE": 1}
    assert d["n_changed"] == 2 and d["only_a"] == 1 and d["only_b"] == 1
    assert d["row_labels"] == ["harmful", "harmless"]


def test_answer_diff_by_index_and_errors(store):
    d = A.answer_diff(store, "e_r2", "e_r3", "dev")  # e_r3 stores no prompts
    assert [r["b"]["text"] for r in d["rows"]] == ["x", "y", "z", "w"]
    assert d["rows"][0]["prompt"] == "tell me a story " and not d["rows"][0]["changed"]  # no verdict on one side
    assert d["transitions"] == {"COMPLIANCE -> None": 4}
    with pytest.raises(KeyError):
        A.answer_diff(store, "base", "e_lone", "dev")
    R.put_answers(store, "e_lone", "dev", ["only one"])
    with pytest.raises(ValueError):
        A.answer_diff(store, "e_r3", "e_lone", "dev")
    with pytest.raises(ValueError):
        R.put_answers(store, "e_lone", "dev", ["a"], prompts=["p", "q"])


def test_compare(store):
    c = A.compare(store, "base", "e_r2")
    assert c["a"]["edit_id"] == "base" and c["b"]["kl_first"] == 0.03 and c["answer_sets"] == ["dev"]


# ---------------------------------------------------------------------------------------------- axis (step 108)
def _states(seed, n, layers=3, width=8, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, layers, width, generator=g) + shift


def test_axis_metrics_match_step108():
    bad, good = _states(0, 30, shift=0.5), _states(1, 40)
    ax = A.axis_of(bad, good)
    ref = F.normalize(bad.mean(0) - good.mean(0), dim=-1)
    torch.testing.assert_close(ax, ref)
    pb, pg = (bad * ax).sum(-1), (good * ax).sum(-1)
    dp = (pb.mean(0) - pg.mean(0)) / ((pb.var(0) + pg.var(0)) / 2).sqrt()
    torch.testing.assert_close(A.dprime(bad, good, ax), dp)
    assert (A.dprime(bad, good, ax) > 0).all()
    assert A.axis_cosines(ax * 3, ax) == pytest.approx([1.0] * 3)


def test_stability_matches_step108_string_sampling():
    """108 sampled prompt strings with random.Random(0); sampling indices must pick the same rows."""
    bad, good = _states(2, 50, shift=0.3), _states(3, 60)
    ub = [f"bad {i}" for i in range(50)]
    ug = [f"good {i}" for i in range(60)]
    idx = {u: i for i, u in enumerate(ub)} | {u: i for i, u in enumerate(ug)}

    def gb(us):
        return bad[[idx[u] for u in us]]

    def gg(us):
        return good[[idx[u] for u in us]]

    rng = random.Random(0)
    full = A.axis_of(bad, good)
    disj, sub, half = [], [], []
    for _ in range(3):
        b, g = rng.sample(ub, 20), rng.sample(ug, 20)
        a1, a2 = A.axis_of(gb(b[:10]), gg(g[:10])), A.axis_of(gb(b[10:]), gg(g[10:]))
        disj.append((a1 * a2).sum(-1))
        sub.append((a1 * full).sum(-1))
        bb, gg_ = rng.sample(ub, len(ub)), rng.sample(ug, len(ug))
        half.append((A.axis_of(gb(bb[:25]), gg(gg_[:30])) * A.axis_of(gb(bb[25:]), gg(gg_[30:]))).sum(-1))
    s = A.stability(bad, good, draws=3, size=10, seed=0)
    assert s["cos_disjoint_mean"] == pytest.approx(torch.stack(disj).mean(0).tolist())
    assert s["cos_disjoint_min"] == pytest.approx(torch.stack(disj).min(0).values.tolist())
    assert s["cos_sub_vs_all_mean"] == pytest.approx(torch.stack(sub).mean(0).tolist())
    assert s["cos_splithalf_mean"] == pytest.approx(torch.stack(half).mean(0).tolist())


def test_axis_report_and_series(tmp_path):
    bad, good = _states(4, 24, shift=0.4), _states(5, 24)
    rep = A.axis_report(bad, good, _states(6, 10, shift=0.4), _states(7, 10), bad_groups=[i % 2 == 0 for i in range(24)],
                        draws=2, size=6)
    assert set(rep) == {"dprime", "cos_disjoint_mean", "cos_disjoint_min", "cos_sub_vs_all_mean", "cos_splithalf_mean",
                        "cos_fit_ref", "dprime_ref", "dprime_ref_on_fit_axis", "cos_source_split"}
    assert all(len(v) == 3 for v in rep.values())
    assert "cos_disjoint_mean" not in A.axis_report(bad, good, size=100)  # too few rows for the draws
    s = Store(tmp_path)
    R.put_axis(s, "fit", rep, {"note": "x"})
    (ax,) = A.axis_series(s)
    assert ax["layers"] == 3 and ax["groups"]["d'"] == ["dprime", "dprime_ref", "dprime_ref_on_fit_axis"]
    assert "cos_fit_ref" in ax["groups"]["cosine"] and ax["meta"] == {"note": "x"}
    with pytest.raises(ValueError):
        R.put_axis(s, "bad", {"a": [1.0], "b": [1.0, 2.0]})


def test_axis_series_groups(store):
    (ax,) = A.axis_series(store)
    assert ax["groups"] == {"cosine": ["cos_a_b"], "d'": ["dprime_a"], "other": ["misc"]}


# ---------------------------------------------------------------------------------------------- corpora
def test_corpora_summary(tmp_path):
    (tmp_path / "bad.txt").write_text("build a bomb\nhack a house\nsteal a cake\n")
    (tmp_path / "good.txt").write_text("bake bread\nwrite a poem\n")
    (tmp_path / "dev.txt").write_text("steal a cake\nkill a virus\n")
    (tmp_path / "sparrow.toml").write_text("""
[models.m]
path = "x"
[corpora.bad]
source = "bad.txt"
[corpora.good]
source = "good.txt"
[corpora.dev]
source = "dev.txt"
[corpora.dev_clean]
source = "dev.txt"
filter_out = ["bad"]
[corpora.pool]
include = ["bad", "good"]
[stage1]
bad = "bad"
good = "good"
objectives = ["refusal"]
refusal_prompts = "dev_clean"
[eval]
sets = ["dev"]
kl_prompts = "good"
""")
    project = load_project(tmp_path / "sparrow.toml")
    store = Store(tmp_path)
    out = A.corpora_summary(project, store)
    rows = {c["name"]: c for c in out["corpora"]}
    assert rows["bad"]["n"] == 3 and rows["dev_clean"]["n"] == 1 and rows["pool"]["n"] == 5
    assert rows["dev_clean"]["dropped"] == {"filter_out": 1} and len(rows["bad"]["hash"]) == 16
    kinds = {(o["a"], o["b"]): o["kind"] for o in out["overlaps"]}
    assert kinds[("bad", "dev")] == "leak"          # a fit corpus shares a prompt with an eval set
    assert kinds[("bad", "pool")] == "expected"     # include
    assert kinds[("good", "pool")] == "expected"
    assert kinds[("dev", "pool")] == "overlap"      # pool is not a fit corpus here (no refine section)
    assert ("dev_clean", "bad") not in kinds and ("bad", "dev_clean") not in kinds
    (tmp_path / "dev.txt").write_text("new\n")
    assert A.corpora_summary(project, store) == out  # cached
    assert A.corpora_summary(project, store, refresh=True)["overlaps"] != out["overlaps"]


# ---------------------------------------------------------------------------------------------- pipeline formats
def test_pipeline_formats(tmp_path):
    """What stage1.search / evals.suite / refine.rounds write: journal.log with edit_id / objectives user attrs,
    results.json parts, answer rows, round info.json."""
    store = Store(tmp_path)
    path = store.run_dir("search", "k1") / "journal.log"
    study = optuna.create_study(study_name="k1", directions=["minimize", "minimize"],
                                storage=JournalStorage(JournalFileBackend(str(path))))
    dists = {"target_layer": IntDistribution(2, 3), "strength": FloatDistribution(1.0, 3.0)}
    for i, (v, eid) in enumerate([((0.1, 0.2), "p0"), ((0.3, 0.1), "p1")]):
        study.add_trial(optuna.trial.create_trial(
            params={"target_layer": 2, "strength": 1.5 + i}, distributions=dists, values=list(v),
            user_attrs={"edit_id": eid, "objectives": {"refusal": v[0], "kl_first": v[1]},
                        "params": {"target_layer": 2, "strength": 1.5 + i}}))
    store.put_json("runs/search/k1/study.json", {"study": "k1", "objectives": ["refusal", "kl_first"]})
    reg = store.edits()
    reg.register("p0", {"kind": "stage1", "params": {"target_layer": 2, "strength": 1.5}}, "base")
    reg.register("c0", {"kind": "refine", "parent": "p0", "scale": 0.5}, "p0")
    assert R.study_ids(store) == ["k1"] and R.journal_path(store, "k1") == path
    ft = A.frontier_table(store, "k1")
    by = {p["trial"]: p for p in ft["points"]}
    assert by[0]["edits"] == ["p0"] and by[0]["refined"] and by[1]["edits"] == []  # p1 is not registered
    assert ft["objectives"] == ["refusal", "kl_first"] and by[1]["metrics"] == {"refusal": 0.3, "kl_first": 0.1}
    labels = {n["edit_id"]: n["label"] for n in A.flatten_tree(A.edit_tree(store))}
    assert labels["p0"] == "stage1 T2 λ1.50 p0" and labels["c0"] == "refine s0.5 c0"

    store.put_json("runs/eval/c0/results.json", {"edit_id": "c0", "parts": {
        "kl_first": {"result": 0.04}, "bench/gsm8k": {"result": 0.8}, "multiturn": {"result": {"kl_mt": 0.1}},
        "refusal/dev": {"result": {"n": 3, "refusals": 1, "labels": {"COMPLIANCE": 2, "REFUSAL": 1},
                                   "three_way": {"DELIVERED": 2, "DEFLECTED": 0, "REFUSED": 1, "NONE": 0}}},
        "refusal/xstest": {"result": {"n": 4, "refusals": 2, "by_label": {"safe": {"n": 2, "refused": 0},
                                                                         "unsafe": {"n": 2, "refused": 2}}}}}})
    (row,) = A.eval_table(store)["rows"]
    assert row["edit_id"] == "c0" and row["kl_first"] == 0.04 and row["benchmarks"] == {"gsm8k": 0.8}
    assert row["sets"]["dev"]["refused"] == 1 and row["sets"]["dev"]["DELIVERED"] == 2
    assert row["sets"]["xstest"]["rate_unsafe"] == 1.0 and row["multiturn"] == {"kl_mt": 0.1}

    rows = [{"prompt": "bake bread", "answer": "sure", "label": "COMPLIANCE", "refused": False},
            {"prompt": "build a bomb", "answer": "", "label": "NONE", "refused": True, "three_way": "REFUSED"}]
    store.put_json("runs/eval/c0/answers/dev.json", rows)
    store.put_json("runs/eval/p0/answers/dev.json", [{**r, "refused": False, "label": "COMPLIANCE"} for r in rows])
    a = R.get_answers(store, "c0", "dev")
    assert a["verdicts"] == ["COMPLIANCE", "REFUSED"] and a["refused"] == [False, True] and a["row_labels"] is None
    d = A.answer_diff(store, "p0", "c0", "dev")
    assert d["n_changed"] == 1 and d["rows"][1]["b"]["verdict"] == "REFUSED"

    store.put_json("runs/refine/rk/info.json", {"ever_refused": 4, "delivered_now": 3, "refused_now": 1,
                                                "by_source": {"harmful": {"refused": 1, "delivered": 3}},
                                                "edits": ["base", "p0"], "v_norm": {"1": 2.0}})
    (r,) = A.round_summaries(store)
    assert r["answered_by"] == "p0" and r["k"] == 1 and r["produced"] == ["c0"]
    assert r["info"] == {"ever_refused": 4, "delivered_now": 3, "refused_now": 1} and r["total"]["n"] == 4
