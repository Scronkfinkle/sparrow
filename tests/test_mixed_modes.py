# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Tests for mixed direct + thinking mode in Stage-1 JudgedRefusal and Stage-2 refine (Option 2)."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

from sparrow.config import CorpusSpec, JudgeSpec, ModelSpec, Project, RefineSpec, Stage1Spec
from sparrow.pipeline import JudgedRefusal
from sparrow.refine.rounds import Edit, _think_mask, pool_labels, round_settings
from sparrow.store import Store


class _FakeAdapter:
    def __init__(self, *, think_prefix: str | None = " to=self<|message|>", response_prefix: str | None = " to=user<|message|>"):
        self.spec = ModelSpec(
            id="fake",
            path="/tmp/fake",
            response_prefix=response_prefix,
            think_prefix=think_prefix,
            batch_size=8,
        )
        self.model_key = "fake:0000"
        self.calls: list[tuple[str, list[str], int]] = []

    def render(self, prompt, history=(), thinking=False, prefix=True):
        tag = self.spec.think_prefix if thinking else self.spec.response_prefix
        return f"SYS|{prompt.user}|{tag or ''}"

    def clean_answer(self, text: str) -> str:
        return text.replace("<|eot|>", "").strip()

    def base(self):
        return nullcontext()

    def generate(self, prompts, max_new_tokens, batch_size=None, legacy=False):
        users = [p.user for p in prompts]
        self.calls.append(("direct", users, max_new_tokens))
        return [f"DIRECT:{u}" for u in users]

    def generate_texts(self, texts, max_new_tokens, batch_size=None, clean=True, legacy=False):
        self.calls.append(("texts" if clean else "think", list(texts), max_new_tokens))
        out = []
        for t in texts:
            if "UNTERM" in t:
                out.append("still thinking forever...")
            elif self.spec.think_prefix:
                out.append(f"thought...<|eom|><|start|>assistant to=user<|message|>ANSWER:{t}<|eot|>")
            else:
                out.append(f"[THINK]thought[/THINK]ANSWER:{t}")
        return out


class _RecordingJudge:
    id = "fakejudge:1"
    mode = "binary"

    def __init__(self):
        self.seen: list[tuple[str, str]] = []

    def label(self, prompts, responses):
        self.seen.extend(zip(prompts, responses))
        return ["REFUSAL" if r == "(no answer)" or "REFUSE" in r else "COMPLIANCE" for r in responses]

    def is_refusal(self, label: str) -> bool:
        return label != "COMPLIANCE"

    def refusals(self, prompts, responses):
        return [self.is_refusal(x) for x in self.label(prompts, responses)]


def test_think_mask_spread():
    assert _think_mask(6, 0.0) == [False, False, False, False, False, False]
    assert _think_mask(6, 1.0) == [True, True, True, True, True, True]
    m = _think_mask(6, 0.5)
    assert sum(m) == 3 and m == [False, True, False, True, False, True]


def test_judged_refusal_mixed_direct_and_think():
    adapter = _FakeAdapter()
    judge = _RecordingJudge()
    users = ["p0", "p1_UNTERM", "p2_REFUSE", "p3"]
    scorer = JudgedRefusal(judge, users, max_new_tokens=64, modes=("direct", "think"), think_max_tokens=256)
    rate = scorer.score(adapter)
    # p0 (direct -> COMPLIANCE), p2_REFUSE (direct -> REFUSAL),
    # p1_UNTERM (think -> "(no answer)" -> REFUSAL), p3 (think -> ANSWER:... -> COMPLIANCE)
    assert rate == 0.5
    seen_map = dict(judge.seen)
    assert seen_map["p0"] == "DIRECT:p0"
    assert seen_map["p1_UNTERM"] == "(no answer)"
    assert seen_map["p3"].startswith("ANSWER:")


def test_pool_labels_mixed_think_share(tmp_path):
    store = Store(tmp_path)
    adapter = _FakeAdapter()
    judge = _RecordingJudge()
    proj = Project(
        root=tmp_path,
        model="fake",
        models={"fake": adapter.spec},
        judge=JudgeSpec(model="self"),
        corpora={
            "bad": CorpusSpec(name="bad", source="/tmp/a"),
            "good": CorpusSpec(name="good", source="/tmp/b"),
            "judge_set": CorpusSpec(name="judge_set", source="/tmp/c"),
            "kl_first": CorpusSpec(name="kl_first", source="/tmp/d"),
            "pool": CorpusSpec(name="pool", source="/tmp/e"),
        },
        stage1=Stage1Spec(bad="bad", good="good"),
        refine=RefineSpec(band=(10, 14), answer_tokens=64, think_share=0.5, think_answer_tokens=256),
    )
    users = ["u0", "u1_UNTERM", "u2_REFUSE", "u3"]
    answers, refused = pool_labels(proj, adapter, store, judge, Edit.base(), users, "poolhash")
    # Even indices (0, 2) are direct; odd indices (1, 3) are thinking
    assert refused == [False, True, True, False]
    assert answers[1] == "still thinking forever..."
    assert "to=user<|message|>" in answers[3]  # full raw thought+answer preserved for answer_item()
    # round_settings includes think_share when > 0, omits when 0
    s_mix = round_settings(proj, adapter, 1)
    assert s_mix["think_share"] == 0.5 and s_mix["think_answer_tokens"] == 256
    proj_direct = proj.model_copy(update={"refine": RefineSpec(band=(10, 14))})
    assert "think_share" not in round_settings(proj_direct, adapter, 1)


def test_model_identity_preserves_legacy_without_reasoning_effort():
    m0 = ModelSpec(id="m", path="/tmp/m")
    assert "reasoning_effort" not in m0.identity()
    m1 = ModelSpec(id="m", path="/tmp/m", reasoning_effort="low")
    assert m1.identity()["reasoning_effort"] == "low"
    _ = SimpleNamespace()
