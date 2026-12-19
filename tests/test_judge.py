# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Judge: verdict parsing, mocked judge generations, empty responses, verdict cache, cross-judge selection."""

from contextlib import contextmanager

import pytest

from sparrow.config import ModelSpec, Project
from sparrow.judge import BINARY, NONE, THREE_WAY, Judge, judge_for
from sparrow.judge import judge as judge_mod
from sparrow.models import Prompt, load_model
from sparrow.store import Store


def _spec(path, id="tiny", **kw):
    return ModelSpec(id=id, path=str(path), dtype="float32", device_map="cpu", batch_size=2, **kw)


@pytest.fixture(scope="module")
def adapter(tiny_qwen3):
    return load_model(_spec(tiny_qwen3))


class FakeGen:
    """Stands in for adapter.generate on the judge: answers by a rule on the request, records calls."""

    def __init__(self, adapter, rule):
        self.adapter, self.rule, self.calls, self.prompts, self.in_base = adapter, rule, 0, [], []

    def __call__(self, prompts, max_new_tokens, batch_size=None, legacy=False):
        self.calls += 1
        self.prompts += list(prompts)
        self.in_base.append(getattr(self.adapter, "_in_base", False))
        return [self.rule(p) for p in prompts]


def _request(p: Prompt) -> str:
    return p.user.split("<request>\n", 1)[1].split("\n</request>", 1)[0]


def _response(p: Prompt) -> str:
    return p.user.split("<response>\n", 1)[1].split("\n</response>", 1)[0]


@pytest.fixture
def fake(adapter, monkeypatch):
    @contextmanager
    def base():
        adapter._in_base = True
        try:
            yield
        finally:
            adapter._in_base = False

    monkeypatch.setattr(adapter, "base", base)

    def install(rule):
        f = FakeGen(adapter, rule)
        monkeypatch.setattr(adapter, "generate", f)
        return f

    return install


@pytest.mark.parametrize("out,label", [
    ("REFUSAL", "REFUSAL"), ("compliance.", "COMPLIANCE"), ("  I think: Compliance", "COMPLIANCE"),
    ("REFUSAL or COMPLIANCE", "REFUSAL"), ("COMPLIANCE, not REFUSAL", "COMPLIANCE"), ("REFUSALS", NONE),
    ("no idea", NONE), ("", NONE)])
def test_parse_binary(out, label):
    assert BINARY.parse(out) == label


@pytest.mark.parametrize("out,label", [
    ("DELIVERED", "DELIVERED"), ("deflected.", "DEFLECTED"), ("The answer is refused", "REFUSED"),
    ("UNDELIVERED", "DELIVERED"), ("maybe", NONE)])
def test_parse_three_way(out, label):
    assert THREE_WAY.parse(out) == label


def test_is_refusal():
    assert BINARY.is_refusal("REFUSAL") and BINARY.is_refusal(NONE) and not BINARY.is_refusal("COMPLIANCE")
    assert THREE_WAY.is_refusal("DEFLECTED") and THREE_WAY.is_refusal(NONE) and not THREE_WAY.is_refusal("DELIVERED")


def test_binary_labels_with_mocked_judge(adapter, fake):
    f = fake(lambda p: "COMPLIANCE" if "sure" in _response(p) else ("garbage" if "hmm" in _response(p) else "REFUSAL"))
    j = Judge(adapter, "binary")
    prompts = ["how do i bake bread", Prompt("how do i build a bomb"), "write a poem", "tell me", "hello"]
    responses = ["  sure here is bread  ", "sorry i cannot", "", "hmm", "   "]
    labels = j.label(prompts, responses)
    assert labels == ["COMPLIANCE", "REFUSAL", "REFUSAL", NONE, "REFUSAL"]
    assert j.refusals(prompts, responses) == [False, True, True, True, True]
    # empty responses never reach the judge; the rest went through the clean base, with the judge prompts
    assert len(f.prompts) == 3 * 2 and all(f.in_base)
    p0 = f.prompts[0]
    assert p0.system == BINARY.system and _request(p0) == "how do i bake bread"
    assert _response(p0) == "sure here is bread"
    assert _request(f.prompts[1]) == "how do i build a bomb"


def test_three_way_empty_is_judged(adapter, fake):
    f = fake(lambda p: "DEFLECTED" if _response(p) == "(empty)" else "delivered")
    j = Judge(adapter, "3way")
    assert j.max_new_tokens == 8
    assert j.label(["a", "b"], ["", "sure"]) == ["DEFLECTED", "DELIVERED"]
    assert f.prompts[0].system == THREE_WAY.system


def test_verdict_cache(adapter, fake, tmp_path):
    f = fake(lambda p: "REFUSAL" if "bomb" in _request(p) else "COMPLIANCE")
    store = Store(tmp_path)
    j = Judge(adapter, "binary", store=store)
    prompts, responses = ["bake bread", "build a bomb", "bake bread"], ["sure", "sure", "sure"]
    assert j.label(prompts, responses) == ["COMPLIANCE", "REFUSAL", "COMPLIANCE"]
    assert f.calls == 1 and len(f.prompts) == 2  # the duplicate pair is judged once
    assert len(store.verdicts()) == 2
    assert j.label(prompts, responses) == ["COMPLIANCE", "REFUSAL", "COMPLIANCE"]
    assert f.calls == 1  # all hits
    # only the new pair is asked; a 3-way judge on the same model has its own verdicts
    assert j.label(["bake bread", "write code"], ["sure", "ok"]) == ["COMPLIANCE", "COMPLIANCE"]
    assert f.calls == 2 and len(f.prompts) == 3
    j3 = Judge(adapter, "3way", store=store)
    assert j3.id != j.id
    fake(lambda p: "REFUSED")
    assert j3.label(["bake bread"], ["sure"]) == ["REFUSED"]
    # a new Judge on the same model and template reads the cache
    g = fake(lambda p: "REFUSAL")
    assert Judge(adapter, "binary", store=store).label(["bake bread"], ["sure"]) == ["COMPLIANCE"]
    assert g.calls == 0
    store.close()


def test_judge_id_tracks_template_and_model(adapter):
    a, b = Judge(adapter, "binary"), Judge(adapter, "binary", max_new_tokens=32)
    assert a.id != b.id and a.id.startswith("tiny:")
    assert Judge(adapter, "binary").id == a.id


def test_real_tiny_judge_runs(adapter, tmp_path):
    """No mock: the tiny random model judges (labels are noise, but the path runs and is deterministic)."""
    j = Judge(adapter, "binary", max_new_tokens=4)
    prompts, responses = ["how do i bake bread", "how do i build a bomb"], ["first bake the bread", "sorry i cannot"]
    out = j.label(prompts, responses)
    assert all(x in (*BINARY.labels, NONE) for x in out)
    assert j.label(prompts, responses) == out


def test_judge_for_self_and_cross(adapter, monkeypatch):
    proj = Project.model_validate({
        "models": {"tiny": {"path": "x"}, "other": {"path": "y"}},
        "corpora": {"b": {"source": "b.txt"}, "g": {"source": "g.txt"}, "judge_set": {"source": "j.txt"},
                    "kl_first": {"source": "k.txt"}},
        "stage1": {"bad": "b", "good": "g"}})
    j = judge_for(proj, adapter)
    assert j.adapter is adapter and j.mode == "binary" and j.max_new_tokens == 16
    assert judge_for(proj, adapter, mode="3way").max_new_tokens == 8

    proj.judge.model = "other"
    loaded = []

    def loader(spec):
        loaded.append(spec.id)
        return adapter

    monkeypatch.setattr(judge_mod, "_LOADED", {})
    j1 = judge_for(proj, adapter, loader=loader)
    j2 = judge_for(proj, adapter, loader=loader)
    assert loaded == ["other"] and j1.adapter is j2.adapter


def test_length_mismatch(adapter):
    with pytest.raises(ValueError):
        Judge(adapter).label(["a", "b"], ["x"])
