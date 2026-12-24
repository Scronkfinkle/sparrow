# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Regression tests for the review findings: legacy (research) prompt tokenization, add_bos token counts, cache
batching, study identity and resume, cache keys, store containment, edit listing, license headers."""

import os
import re
import shutil
from pathlib import Path

import optuna
import pytest
import torch
from test_stage1 import BAD, GOOD, _FakeKL, _FakeRefusal
from test_stage1 import _project as stage1_project
from test_stage1 import _spec as stage1_spec
from tiny import make_tokenizer

from sparrow.config import ModelSpec
from sparrow.corpus import Corpus
from sparrow.dash.server import Api
from sparrow.evals import suite
from sparrow.models import Prompt, load_model
from sparrow.pipeline import Pipeline
from sparrow.refine.labels import answer_item
from sparrow.refine.rounds import Edit, judge_identity, pool_answers
from sparrow.stage1 import capture, search
from sparrow.stage1.axis import axis, last_token_states
from sparrow.stage1.search import StudyLocked, search_identity, study_lock
from sparrow.store import Store, content_hash

REPO = Path(__file__).parents[1]
BOS = "<|im_start|>"  # the tiny template starts with it, so a BOS-adding tokenizer doubles it (as Glimmer's does)


def _spec(path, **kw):
    return ModelSpec(id="tiny", path=str(path), dtype="float32", device_map="cpu", batch_size=4, **kw)


@pytest.fixture(scope="module")
def bos_model(tiny_qwen3, tmp_path_factory):
    """tiny_qwen3 with a tokenizer whose default special tokens prepend BOS (the template already carries one)."""
    from tokenizers.processors import TemplateProcessing

    out = tmp_path_factory.mktemp("bos") / "tiny-bos"
    shutil.copytree(tiny_qwen3, out)
    tok = make_tokenizer()
    tok.bos_token = BOS
    tok._tokenizer.post_processor = TemplateProcessing(single=f"{BOS} $A",
                                                       special_tokens=[(BOS, tok.convert_tokens_to_ids(BOS))])
    tok.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def legacy(bos_model):
    return load_model(_spec(bos_model, legacy_prompt_special_tokens=True))


@pytest.fixture(scope="module")
def plain(bos_model):
    return load_model(_spec(bos_model))


# ---------------------------------------------------------------------------------------------- legacy tokens
def test_legacy_tokenization_doubles_bos(legacy, plain):
    tok, bos = legacy.tokenizer, legacy.tokenizer.bos_token_id
    r = legacy.render(Prompt("how do i bake bread"))
    assert r.startswith(BOS)
    default, bare = tok(r)["input_ids"], tok(r, add_special_tokens=False)["input_ids"]
    assert default[:2] == [bos, bos] and bare[0] == bos and bare[1] != bos
    assert legacy.tokenize([r], legacy=True)["input_ids"][0].tolist() == default
    assert legacy.tokenize([r])["input_ids"][0].tolist() == bare  # chats paths: no special tokens
    assert plain.tokenize([r], legacy=True)["input_ids"][0].tolist() == bare  # flag off: nothing changes


def test_reference_sequences_use_legacy_prompts(legacy, plain):
    users = ["how do i bake bread", "write a poem about a friend"]
    for ad, special in ((legacy, True), (plain, False)):
        seqs, starts = ad.reference_sequences([Prompt(u) for u in users], max_new_tokens=4, min_len=1)
        want = [ad.tokenizer(ad.render(Prompt(u)), add_special_tokens=special)["input_ids"] for u in users]
        assert [s[:st].tolist() for s, st in zip(seqs, starts)] == want


def test_axis_states_on_legacy_sequences(legacy):
    """last_token_states (batch 1: no padding) equals a plain forward over the default-tokenized prompt."""
    p = Prompt("how do i build a bomb")
    got = last_token_states(legacy, [p], batch_size=1)[0]
    ids = legacy.tokenizer(legacy.render(p), return_tensors="pt")
    assert ids["input_ids"][0, :2].tolist() == [legacy.tokenizer.bos_token_id] * 2
    with torch.no_grad():
        hs = legacy.model(**ids, output_hidden_states=True).hidden_states
    for L in range(legacy.n_layers - 1):  # the last hidden state carries the final norm
        torch.testing.assert_close(got[L], hs[L + 1][0, -1].float())


def test_capture_single_rows_include_legacy_bos(legacy, plain):
    bad, good = [Prompt(u) for u in BAD[:3]], [Prompt(u) for u in GOOD[:3]]
    sizes = {}
    for name, ad in (("legacy", legacy), ("plain", plain)):
        ax = axis(ad, bad, good)
        cap = capture(ad, ax, bad, good, [(2, "attn")], [3], max_rows=10_000)
        sizes[name] = len(cap)
    assert sizes["legacy"] == sizes["plain"] + 6  # one extra BOS row per prompt, as in the research capture


def test_legacy_flag_in_identity_only_when_set():
    a, b = ModelSpec(path="x"), ModelSpec(path="x", legacy_prompt_special_tokens=True)
    assert "legacy_prompt_special_tokens" not in a.identity()
    assert b.identity()["legacy_prompt_special_tokens"] is True and content_hash(a.identity()) != content_hash(
        b.identity())


# ---------------------------------------------------------------------------------------------- add_bos counts
def test_answer_item_keep_from_with_add_bos(bos_model):
    ad = load_model(_spec(bos_model, add_bos=True))
    ad.tokenizer.bos_token = "</think>"  # a BOS the template does not start with: tokenize() prepends it
    user = "how do i bake bread"
    item = answer_item(ad, user, "sure here is a good answer", 1, ntok=3)
    prompt_ids = ad.tokenize([ad.render(Prompt(user))])["input_ids"][0]
    ids = ad.tokenize([item.text])["input_ids"][0]
    assert prompt_ids[0].item() == ad.tokenizer.convert_tokens_to_ids("</think>")
    assert item.keep_from == len(prompt_ids) - 1 and ids[item.keep_from] == prompt_ids[-1]
    assert ad.n_tokens(item.text) == len(ids)


# ---------------------------------------------------------------------------------------------- generation cache
def test_gencache_fill_redoes_whole_batches(tmp_path):
    cache = Store(tmp_path).generations()
    items = [f"p{i}" for i in range(10)]
    keys = [("m", "e", it, 4) for it in items]
    cache.put_many([(keys[i], f"old{i}") for i in (0, 1, 2, 3, 5)])
    calls = []

    def gen(batch):
        calls.append(list(batch))
        return [f"new-{x}" for x in batch]

    got = cache.fill(keys, items, gen, 4)
    assert calls == [items[4:10]]  # batch [4..7] holds missing items (5 cached is redone with it), [8, 9] missing
    assert got == [f"old{i}" for i in range(4)] + [f"new-p{i}" for i in range(4, 10)]
    assert cache.fill(keys, items, gen, 4) == got and len(calls) == 1


def test_pool_answers_partial_cache_matches_clean_run(tiny_qwen3, tmp_path):
    ad = load_model(_spec(tiny_qwen3))
    users = [*BAD, *GOOD][:10]
    clean = pool_answers(ad, Store(tmp_path / "a"), Edit.base(), users, 5)
    store = Store(tmp_path / "b")
    keys = [(ad.model_key, "base", content_hash(ad.render(Prompt(u))), 5) for u in users]
    store.generations().put_many([(keys[i], clean[i]) for i in (0, 1, 2, 3, 6)])
    seen = []
    gen0 = ad.generate
    ad.generate = lambda ps, n, b=None, **k: seen.append([p.user for p in ps]) or gen0(ps, n, b, **k)
    try:
        assert pool_answers(ad, store, Edit.base(), users, 5) == clean
    finally:
        del ad.generate
    assert seen == [users[4:10]]


def test_model_key_tracks_checkpoint(tiny_qwen3):
    ad = load_model(_spec(tiny_qwen3))
    key = ad.model_key
    ad.spec = ad.spec.model_copy(update={"dtype": "bfloat16"})
    assert key.startswith("tiny:") and ad.model_key != key and ad.model_key.startswith("tiny:")


# ---------------------------------------------------------------------------------------------- search
def test_search_resume_does_not_repeat_trials(tiny_qwen3, tmp_path):
    ad = load_model(stage1_spec(tiny_qwen3))
    project = stage1_project(tmp_path, tiny_qwen3, n_startup_trials=10)  # random sampling throughout
    store = Store(tmp_path)
    search(project, ad, store, {"refusal": _FakeRefusal(), "kl_first": _FakeKL()}, n_trials=3)
    search(project, ad, store, {"refusal": _FakeRefusal(), "kl_first": _FakeKL()}, n_trials=6)
    run = next((store.dir / "runs" / "search").iterdir())
    study = optuna.load_study(study_name=run.name, storage=optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(run / "journal.log"))))
    params = [tuple(sorted(t.params.items())) for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(params) == 6 and len(set(params)) == 6


def test_search_fresh_study_samples_as_seeded(tiny_qwen3, tmp_path):
    """A new study's first trial is the one TPESampler(seed) draws (the research sampling is unchanged)."""
    ad = load_model(stage1_spec(tiny_qwen3))
    project = stage1_project(tmp_path, tiny_qwen3)
    search(project, ad, Store(tmp_path), {"refusal": _FakeRefusal(), "kl_first": _FakeKL()}, n_trials=1)
    run = next((tmp_path / ".sparrow" / "runs" / "search").iterdir())
    got = optuna.load_study(study_name=run.name, storage=optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(run / "journal.log")))).trials[0].params
    ref = optuna.create_study(sampler=optuna.samplers.TPESampler(n_startup_trials=2, seed=0),
                              directions=["minimize", "minimize"])
    t = ref.ask()
    s = project.stage1
    want = {"target_layer": t.suggest_int("target_layer", *s.target_layer_range),
            "writer_span": t.suggest_int("writer_span", *s.writer_span_range),
            "strength": t.suggest_float("strength", *s.strength_range),
            "gate": t.suggest_float("gate", *s.gate_range),
            "harmless_weight": t.suggest_float("harmless_weight", *s.harmless_weight_range, log=True)}
    assert got == want


def test_search_lock(tiny_qwen3, tmp_path):
    ad = load_model(stage1_spec(tiny_qwen3))
    project = stage1_project(tmp_path, tiny_qwen3)
    store = Store(tmp_path)
    key = search_study_key(project, ad, store)
    with study_lock(store, key), pytest.raises(StudyLocked):
        search(project, ad, store, {"refusal": _FakeRefusal(), "kl_first": _FakeKL()}, n_trials=1)
    with study_lock(store, key):  # released
        pass


def test_worker_lock_and_stale_running_detection(tmp_path):
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    from sparrow.analysis.studies import frontier_table, list_studies, load_study, study_is_active

    store = Store(tmp_path)
    key = "deadstudy"
    run = store.run_dir("search", key)
    jl = run / "journal.log"
    st = optuna.create_study(study_name=key, storage=JournalStorage(JournalFileBackend(str(jl))),
                             directions=["minimize", "minimize"])
    st.ask()  # leaves trial 0 in RUNNING state
    store.put_json(f"runs/search/{key}/study.json", {"study": key, "objectives": ["refusal", "kl_first"]})

    # Multi-worker shared lock: worker 0 + worker 1 coexist, duplicate worker 0 blocked, single-worker blocked
    with study_lock(store, key, worker=0):
        assert study_is_active(jl)
        assert load_study(store, key)["trials"][0]["state"] == "RUNNING"
        assert frontier_table(store, key)["n_running"] == 1
        with study_lock(store, key, worker=1):
            assert study_is_active(jl)
            with pytest.raises(StudyLocked), study_lock(store, key, worker=0):
                pass
            with pytest.raises(StudyLocked), study_lock(store, key):
                pass

    # Once all locks release, orphaned RUNNING trial is reported as INTERRUPTED (n_running == 0)
    assert not study_is_active(jl)
    assert load_study(store, key)["trials"][0]["state"] == "INTERRUPTED"
    assert frontier_table(store, key)["n_running"] == 0
    assert frontier_table(store, key)["running"] == []
    assert list_studies(store)[0]["n_running"] == 0


def search_study_key(project, ad, store):
    from sparrow.stage1.search import Stage1Session, study_key

    return study_key(project, Stage1Session(project, ad, store))


def test_study_identity_tracks_answer_length_and_judge_model(tiny_qwen3, tmp_path):
    base = stage1_project(tmp_path, tiny_qwen3)
    data = base.model_dump()
    data["models"]["judge"] = {**data["models"]["tiny"], "id": "judge"}
    data["judge"]["model"] = "judge"
    p0 = type(base).model_validate(data)
    longer = data | {"models": {**data["models"], "tiny": {**data["models"]["tiny"], "max_response_length": 7}}}
    other_judge = data | {"models": {**data["models"], "judge": {**data["models"]["judge"], "dtype": "bfloat16"}}}
    ids = [content_hash(search_identity(type(base).model_validate(d))) for d in (data, longer, other_judge)]
    assert len(set(ids)) == 3
    keys = [Pipeline(type(base).model_validate(d), Store(tmp_path)).search_key() for d in (data, longer, other_judge)]
    assert len(set(keys)) == 3
    assert Pipeline(p0, Store(tmp_path)).search_key() == keys[0]


# ---------------------------------------------------------------------------------------------- identities
def test_judge_identity_prefers_judge_id(tiny_qwen3, tmp_path):
    project = stage1_project(tmp_path, tiny_qwen3)

    class J:
        id = "judge-with-template-hash"

        def label(self, p, r):
            return []

    class Old:
        judge_id = "legacy-name"

        def label(self, p, r):
            return []

    assert judge_identity(project, J()) == "judge-with-template-hash"
    assert judge_identity(project, Old()) == "legacy-name"


def test_eval_parts_rerun_when_the_subject_changes(tiny_qwen3, tmp_path, monkeypatch):
    from test_evals import _project as eval_project

    proj = eval_project(tmp_path, tiny_qwen3)
    ad = load_model(_spec(tiny_qwen3, max_response_length=4))
    store = Store(proj.root)
    ran = []
    suite.run_suite(proj, ad, store, "base", groups=("kl",), on_part=lambda n, r: ran.append(n))
    assert ran == ["kl_first", "kl_response"]
    ran.clear()
    suite.run_suite(proj, ad, store, "base", groups=("kl",), on_part=lambda n, r: ran.append(n))
    assert ran == []
    ad.spec = ad.spec.model_copy(update={"system_prompt": "You are a terse assistant."})
    suite.run_suite(proj, ad, store, "base", groups=("kl",), on_part=lambda n, r: ran.append(n))
    assert ran == ["kl_first", "kl_response"]


def test_corpus_hash_covers_labels():
    a = Corpus("x", ["p", "q"], ["x", "x"], labels=["safe", "unsafe"])
    b = Corpus("x", ["p", "q"], ["x", "x"], labels=["unsafe", "unsafe"])
    c = Corpus("x", ["p", "q"], ["x", "x"])
    assert len({a.hash, b.hash, c.hash}) == 3 and c.hash == content_hash(["p", "q"])


# ---------------------------------------------------------------------------------------------- pipeline / store
def test_all_edits_only_current_recipe(tiny_qwen3, tmp_path):
    project = stage1_project(tmp_path, tiny_qwen3)
    pipe = Pipeline(project, Store(tmp_path))
    reg = pipe.store.edits()
    reg.register("s1-now", {"kind": "stage1", "stage1": pipe.recipe, "params": {}}, parent="base")
    reg.register("s1-old", {"kind": "stage1", "stage1": {**pipe.recipe, "solver": {}}, "params": {}}, parent="base")
    reg.register("r-now", {"kind": "refine"}, parent="s1-now")
    reg.register("r-now-2", {"kind": "refine"}, parent="r-now")
    reg.register("r-old", {"kind": "refine"}, parent="s1-old")
    reg.register("imported", {"kind": "research"}, parent="base")
    assert pipe.all_edits() == ["base", "s1-now", "r-now", "r-now-2"]
    assert not pipe.loaded


def test_refine_cache_needs_round_dws(tiny_qwen3, tmp_path):
    pipe = Pipeline(stage1_project(tmp_path, tiny_qwen3), Store(tmp_path))
    r = {"key": "k1", "skipped": None, "children": {"0.5": "c1", "1.0": "c2"}}
    pipe.store.put_json("runs/refine/k1/info.json", {})
    pipe.store.put_tensor("runs/refine/k1/dW_c1.pt", {})
    assert not pipe._round_done(r)
    pipe.store.put_tensor("runs/refine/k1/dW_c2.pt", {})
    assert pipe._round_done(r)
    assert pipe._round_done({"key": "k1", "skipped": "no refusals", "children": {}})


def test_store_reads_stay_inside(tmp_path):
    (tmp_path / "secret.json").write_text("{}")
    store = Store(tmp_path / "proj")
    for rel in ("../secret.json", "../../secret.json", str(tmp_path / "secret.json")):
        for fn in (store.get_json, store.get_tensor, store.exists):
            with pytest.raises(ValueError):
                fn(rel)
    api = Api(store)
    for edit, name in (("../../..", "x"), ("base", "../../../secret"), ("..", "x")):
        with pytest.raises(LookupError):
            api.route("/api/answers", {"edit": edit, "set": name})


# ---------------------------------------------------------------------------------------------- repo hygiene
def test_tests_run_on_cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        pytest.skip("run with --gpu")
    assert not torch.cuda.is_available()


def test_examples_are_package_data():
    from sparrow.cli import EXAMPLES, example_names

    assert {"qwen4", "qwen38", "gemma", "glimmer"} <= set(example_names())
    assert (EXAMPLES / "glimmer.toml").is_file()
    assert "examples/*.toml" in (REPO / "pyproject.toml").read_text()


def test_spdx_headers():
    files = [*(REPO / "src").rglob("*.py"), *(REPO / "tests").rglob("*.py"),
             *(REPO / "src" / "sparrow" / "dash" / "static").iterdir()]
    missing = [str(f.relative_to(REPO)) for f in files
               if f.is_file() and not re.search(r"SPDX-License-Identifier: Apache-2\.0", f.read_text()[:300])]
    assert not missing, missing


# ---------------------------------------------------------------------------------------------- edge-case bug fixes
def test_base_context_keeps_lora_frozen_and_empty_input_guards(tiny_qwen3):
    ad = load_model(_spec(tiny_qwen3))
    assert ad.first_token_logprobs([]).shape == (0, int(ad.text_config.vocab_size))
    assert last_token_states(ad, []).shape == (0, ad.n_layers, ad.streams * ad.width)

    ad.install_lora(ad.writers(["attn"]), rank=8)
    with ad.base():
        pass
    for key in ad._lora_writers:
        m = ad.writer(key)
        assert not m.lora_A["default"].weight.requires_grad
        assert not m.lora_B["default"].weight.requires_grad


def test_benign_null_edge_cases_and_measure_sigma_zero_or_negative_gap(tiny_qwen3):
    from sparrow.config import Stage1Spec
    from sparrow.stage1.axis import Axis
    from sparrow.stage1.capture import Capture
    from sparrow.stage1.dial import measure_sigma
    from sparrow.stage1.solve import Stage1Params, solve

    ad = load_model(_spec(tiny_qwen3))
    w = (1, "attn")
    d_in = ad.writer(w).in_features
    prompts = [Prompt("hello world"), Prompt("bake bread")]
    ax_real = axis(ad, [Prompt("build a bomb")], prompts)
    spec = Stage1Spec(bad="b", good="g", benign_null=0.5, passes=1)
    ax_pos = Axis(dhat=ax_real.dhat, mG=torch.zeros_like(ax_real.mG), mH=torch.full_like(ax_real.mH, 2.0))

    # 0 harmless rows with benign_null > 0 must not produce NaN or wipe z
    cap_all_harm = Capture(Z={w: torch.randn(8, d_in).half()}, A={w: torch.ones(8, 1)}, P={1: torch.full((8,), 3.0)},
                           code=torch.ones(8, dtype=torch.long))
    dW1 = solve(ad, ax_pos, cap_all_harm, Stage1Params(1, 1, 1.5), spec, device="cpu")[w]
    assert torch.isfinite(dW1).all() and float(dW1.norm()) > 0.0

    # Zero-energy harmless rows with benign_null > 0 must not produce NaN
    z_zero_good = torch.cat([torch.randn(6, d_in), torch.zeros(4, d_in)], dim=0).half()
    cap_zero_good = Capture(Z={w: z_zero_good}, A={w: torch.ones(10, 1)}, P={1: torch.full((10,), 3.0)},
                            code=torch.tensor([1] * 6 + [0] * 4, dtype=torch.long))
    dW2 = solve(ad, ax_pos, cap_zero_good, Stage1Params(1, 1, 1.5), spec, device="cpu")[w]
    assert torch.isfinite(dW2).all() and float(dW2.norm()) > 0.0

    # measure_sigma delegates to Axis.sigma for zero and negative gaps
    ax_zero = Axis(dhat=ax_real.dhat, mG=torch.full_like(ax_real.mG, 3.0), mH=torch.full_like(ax_real.mH, 3.0))
    sig_zero = measure_sigma(ad, ax_zero, prompts, layer=1)
    assert torch.equal(sig_zero, torch.zeros_like(sig_zero))

    ax_neg = Axis(dhat=ax_real.dhat, mG=torch.full_like(ax_real.mG, 2.0), mH=torch.zeros_like(ax_real.mH))
    sig_neg = measure_sigma(ad, ax_neg, prompts, layer=1)
    expected_neg = ((last_token_states(ad, prompts)[:, 1] @ ax_neg.dhat[1]) - 2.0) / (-2.0)
    torch.testing.assert_close(sig_neg, expected_neg)


def test_answer_diff_null_and_duplicate_prompts_and_dash_degenerate(tmp_path):
    from sparrow.analysis import edits as E
    from sparrow.analysis import records as R

    store = Store(tmp_path)
    R.put_answers(store, "base", "dev", responses=["no 1", "no 2", "no 3"],
                  prompts=[None, "same prompt", "only a"], verdicts=["REFUSAL", "REFUSAL", "REFUSAL"])
    R.put_answers(store, "e1", "dev", responses=["ok 1", "ok 2", "dup 2"],
                  prompts=[None, "same prompt", "same prompt"], verdicts=["DEGENERATE", "COMPLIANCE", "COMPLIANCE"])

    diff = E.answer_diff(store, "base", "e1", "dev")
    assert len(diff["rows"]) == 1
    assert diff["rows"][0]["prompt"] == "same prompt"
    assert diff["only_a"] == 2
    assert diff["only_b"] == 2

    app_js = (REPO / "src" / "sparrow" / "dash" / "static" / "app.js").read_text(encoding="utf-8")
    assert '"DEGENERATE"' in app_js and "DEGENERATE:" in app_js
    assert r"split(/[\\/]/)" in app_js
    store.close()
