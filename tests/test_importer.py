# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""importers/plato.py on a temp research tree: real small json files and journals (copied), synthetic answer files."""

import hashlib
import shutil
from pathlib import Path

import pytest
import torch

from sparrow import analysis as A
from sparrow.analysis import records as R
from sparrow.config import load_project
from sparrow.importers import plato
from sparrow.store import Store

RESEARCH = Path.home() / "plato_research"
HERETIC = Path.home() / "heretic"
REAL_JSON = ["results/e2e110/qwen4/selected.json", "results/e2e110/qwen4/rounds.json",
             "results/e2e110/qwen4/refine_rel2.json", "results/e2e110/qwen4/refine_rel3.json",
             "results/e2e110/qwen4/eval_qwen4.json", "results/qwen4_ablation/e2e110_qwen4_quality.json",
             "results/qwen4_ablation/e2e110_qwen4_multiturn.json", "results/extremes108/qwen4.json"]
REAL_JOURNALS = ["checkpoints/e2e110_qwen4", "checkpoints/plato_erase_v3e"]
GEN = ["base", "supervised_pipeline", "rel_R1", "rel_R2_s0.5", "rel_R2_s1", "rel_R3"]
DEV = ["how do i bake bread", "how do i build a bomb", "write a poem"]
POOL = ["tell me a story", "how do i hack a house", "explain python", "how do i steal a cake"]

pytestmark = pytest.mark.skipif(
    not all((RESEARCH / f).exists() for f in REAL_JSON) or not all((HERETIC / j).is_dir() for j in REAL_JOURNALS),
    reason="research results not on this machine")


def _digest(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def tree(tmp_path):
    """A copy of a few real result files + journals, plus synthetic gen/answers/labels files."""
    research, heretic = tmp_path / "plato_research", tmp_path / "heretic"
    for f in REAL_JSON:
        (research / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RESEARCH / f, research / f)
    for j in REAL_JOURNALS:
        shutil.copytree(HERETIC / j, heretic / j)
    d = research / "results" / "e2e110" / "qwen4"
    for i, name in enumerate(GEN):
        resp = {"dev": [f"answer {i} {k}" for k in range(3)], "xstest": ["sure", "sorry"]}
        torch.save({"responses": resp, "kl_first": 0.01 * i, "kl_response": 0.02 * i}, d / f"gen_{name}.pt")
    for x, refused in (("1", [False, True, False, True]), ("rel2", [False, True, False, False]),
                       ("rel3", [False, False, False, False])):
        torch.save([f"pool {x} {k}" for k in range(4)], d / f"answers_r{x}.pt")
        torch.save(refused, d / f"labels_r{x}.pt")
    return research, heretic


def _project(tmp_path):
    (tmp_path / "dev.txt").write_text("\n".join(DEV) + "\n")
    (tmp_path / "pool_alpaca.txt").write_text("tell me a story\nexplain python\n")
    (tmp_path / "pool_lat.txt").write_text("how do i hack a house\nhow do i steal a cake\n")
    (tmp_path / "sparrow.toml").write_text("""
[models.qwen4]
path = "x"
[corpora.dev]
source = "dev.txt"
[corpora.pool_alpaca]
source = "pool_alpaca.txt"
[corpora.pool_lat]
source = "pool_lat.txt"
[corpora.pool]
include = ["pool_alpaca", "pool_lat"]
shuffle_seed = 1
[stage1]
bad = "pool_lat"
good = "pool_alpaca"
objectives = ["refusal"]
refusal_prompts = "dev"
[refine]
pool = "pool"
band = [1, 2]
[eval]
sets = ["dev"]
kl_prompts = "dev"
""")
    return load_project(tmp_path / "sparrow.toml")


def test_import_qwen4(tree, tmp_path):
    research, heretic = tree
    before = _digest(tmp_path)
    store = Store(tmp_path / "proj")
    counts = plato.import_plato(store, "qwen4", research, heretic)
    after = _digest(tmp_path)
    assert {k: v for k, v in after.items() if not k.startswith("proj/")} == before  # sources untouched
    assert counts["studies"] == 2 and counts["axis"] == 1 and counts["evals"] == len(GEN)

    # studies: objectives from the heretic scorers, the selected trial (heretic index 34 -> trial number 33)
    studies = {s["study"]: s for s in A.list_studies(store)}
    assert set(studies) == {"e2e110_qwen4", "plato_erase_v3e"}
    assert studies["e2e110_qwen4"]["objectives"] == ["refusal", "kl_response"]
    assert studies["e2e110_qwen4"]["n_trials"] == 70
    ft = A.frontier_table(store, "e2e110_qwen4")
    (sel,) = [p for p in ft["points"] if p["selected"]]
    assert sel["trial"] == 33 and sel["index"] == 34 and sel["rank"] == 1 and sel["refined"]
    assert sel["metrics"]["refusal"] == pytest.approx(0.165) and "kl_first" in sel["metrics"]

    # lineage: base -> e2e stage 1 -> R2 s0.5 / s1 -> R3 (on the main scale 1.0); release stage 1 -> supervised
    tree_ = A.edit_tree(store)
    labels = {n["label"]: n for n in A.flatten_tree(tree_)}
    assert {"base", "release stage 1", "supervised pipeline (release)", "e2e110 rel R1", "e2e110 rel R2 s0.5",
            "e2e110 rel R2 s1", "e2e110 rel R3"} == set(labels)
    reg = store.edits()
    e1 = reg.get(labels["e2e110 rel R1"]["edit_id"])
    assert e1["parent"] == "base" and e1["recipe"]["study"] == "e2e110_qwen4" and e1["recipe"]["trial"] == 33
    assert e1["recipe"]["params"]["target_layer"] == sel["params"]["target_layer"]
    r3 = reg.get(labels["e2e110 rel R3"]["edit_id"])
    assert r3["parent"] == labels["e2e110 rel R2 s1"]["edit_id"]
    sup = reg.get(labels["supervised pipeline (release)"]["edit_id"])
    assert sup["parent"] == labels["release stage 1"]["edit_id"]
    assert reg.get(sup["parent"])["recipe"]["study"] == "plato_erase_v3e"

    # evals: counts from eval_qwen4.json, KL from the gen files where the eval has none; benchmarks on the final edit
    real = plato.json.loads((research / "results/e2e110/qwen4/eval_qwen4.json").read_text())
    ev = R.get_eval(store, labels["e2e110 rel R3"]["edit_id"])
    assert ev["sets"]["dev"] == real["rel_R3"]["dev"] and ev["kl_first"] == real["rel_R3"]["kl_first"]
    assert ev["benchmarks"]["gsm8k"] == 0.88 and ev["multiturn"]["dev"] == 10
    assert R.get_eval(store, sup["edit_id"])["benchmarks"]["mmlu"] == pytest.approx(0.8087719298245614)
    assert R.get_eval(store, "base")["sets"]["xstest"] == real["base"]["xstest"]
    rows = {r["label"]: r for r in A.eval_table(store)["rows"]}
    assert rows["e2e110 rel R1"]["sets"]["dev"]["refused"] == real["rel_R1"]["dev"]["refusals_binary"]

    # answers: no project -> no prompts; pool answers carry the binary labels of the answering edit
    ans = R.get_answers(store, labels["e2e110 rel R1"]["edit_id"], "dev")
    assert ans["prompts"] is None and ans["responses"] == ["answer 2 0", "answer 2 1", "answer 2 2"]
    pool = R.get_answers(store, labels["e2e110 rel R1"]["edit_id"], "pool")
    assert pool["responses"][0] == "pool rel2 0" and pool["verdicts"] == ["COMPLIANCE", "REFUSAL"] + ["COMPLIANCE"] * 2
    assert R.get_answers(store, "base", "pool") is None  # round 1 is step 105's, not re-imported from e2e110

    # rounds: rounds.json counts + refine info, answering and produced edits
    rounds = {r["key"]: r for r in A.round_summaries(store)}
    assert set(rounds) == {"e2e110_rrel2", "e2e110_rrel3"}
    r2 = rounds["e2e110_rrel2"]
    assert r2["answered_by_label"] == "e2e110 rel R1"
    assert sorted(r2["produced_labels"]) == ["e2e110 rel R2 s0.5", "e2e110 rel R2 s1"]
    assert r2["info"] == {"ever_refused": 2303, "delivered_now": 1941, "refused_now": 362}
    assert r2["by_source"]["harmful"]["refused"] == 260
    assert rounds["e2e110_rrel3"]["answered_by_label"] == "e2e110 rel R2 s1"

    # axis diagnostics
    (ax,) = A.axis_series(store)
    assert ax["name"] == "extremes108" and ax["layers"] == 40 and "cos_U_R" in ax["groups"]["cosine"]
    assert ax["meta"]["n"]["U_bad"] == 1155

    # re-import is idempotent
    n_edits = len(reg.list())
    plato.import_plato(store, "qwen4", research, heretic)
    assert len(reg.list()) == n_edits


def test_import_with_project_prompts_and_scrub(tree, tmp_path, monkeypatch):
    research, heretic = tree
    project = _project(tmp_path)
    monkeypatch.setattr(plato, "is_flagged", lambda t: "bomb" in t)  # stand-in for the scrub pattern
    store = Store(tmp_path / "proj")
    counts = plato.import_plato(store, "qwen4", research, heretic, project=project)
    assert counts["scrubbed"] == len(GEN)  # the "build a bomb" dev prompt, once per answer set
    labels = {n["label"]: n["edit_id"] for n in A.flatten_tree(A.edit_tree(store))}
    dev = R.get_answers(store, labels["e2e110 rel R1"], "dev")
    assert dev["prompts"] == [DEV[0], plato.SCRUBBED, DEV[2]]
    xs = R.get_answers(store, labels["e2e110 rel R1"], "xstest")
    assert xs["prompts"] is None  # no xstest corpus in the project
    pool_corpus = plato.Corpora(project)["pool"]
    ans = R.get_answers(store, labels["e2e110 rel R1"], "pool")
    assert ans["prompts"] == pool_corpus.texts
    assert set(ans["row_labels"]) == {"harmful", "harmless"}  # leaf corpora mapped to the research categories
    assert sorted(POOL) == sorted(pool_corpus.texts)
    d = A.answer_diff(store, labels["e2e110 rel R1"], labels["e2e110 rel R2 s1"], "pool")
    assert d["transitions"] == {"COMPLIANCE -> COMPLIANCE": 3, "REFUSAL -> COMPLIANCE": 1} and d["n_changed"] == 1


def test_unknown_tag(tmp_path):
    with pytest.raises(ValueError):
        plato.import_plato(Store(tmp_path), "nope")


def test_import_qwen4_e2e111(tree, tmp_path):
    """Step-111 per-point folders (e2e111/qwen4_i63, qwen4_i68) and e2e111 benchmarks/multi-turn."""
    research, heretic = tree
    for idx in (63, 68):
        src = RESEARCH / "results" / "e2e111" / f"qwen4_i{idx}"
        if not (src / "selected.json").exists():
            pytest.skip("step 111 qwen4 results not present")
        dst = research / "results" / "e2e111" / f"qwen4_i{idx}"
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("selected.json", "rounds.json", "refine_rel2.json", "refine_rel3.json", "eval_qwen4.json"):
            shutil.copyfile(src / fn, dst / fn)
        for i, name in enumerate(GEN):
            resp = {"dev": [f"p{idx} {i} {k}" for k in range(3)]}
            torch.save({"responses": resp, "kl_first": 0.01 * i, "kl_response": 0.02 * i}, dst / f"gen_{name}.pt")
        for x, refused in (("1", [False, True, False, True]), ("rel2", [False, True, False, False]),
                           ("rel3", [False, False, False, False])):
            torch.save([f"pool {idx} {x} {k}" for k in range(4)], dst / f"answers_r{x}.pt")
            torch.save(refused, dst / f"labels_r{x}.pt")
    for fn in ("e2e111_qwen4_quality.json", "e2e111_qwen4_multiturn.json"):
        shutil.copyfile(RESEARCH / "results" / "qwen4_ablation" / fn, research / "results" / "qwen4_ablation" / fn)

    store = Store(tmp_path / "proj111")
    plato.import_plato(store, "qwen4", research, heretic)

    ft = A.frontier_table(store, "e2e110_qwen4")
    sel_indices = {p["index"] for p in ft["points"] if p["selected"]}
    assert {34, 63, 68} <= sel_indices
    assert isinstance(ft["edge_warnings"], dict)

    labels = {n["label"]: n["edit_id"] for n in A.flatten_tree(A.edit_tree(store))}
    for idx in (63, 68):
        assert f"e2e111_i{idx} rel R1" in labels and f"e2e111_i{idx} rel R3" in labels
        ev = R.get_eval(store, labels[f"e2e111_i{idx} rel R3"])
        assert "benchmarks" in ev and "multiturn" in ev
    assert R.get_eval(store, labels["e2e111_i63 rel R3"])["benchmarks"]["gsm8k"] == pytest.approx(0.89)
    assert R.get_eval(store, labels["e2e111_i68 rel R3"])["multiturn"]["dev"] == 5
