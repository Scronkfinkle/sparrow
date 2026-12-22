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
        return ["REFUSAL" if not r or not r.strip() or "REFUSE" in r else "COMPLIANCE" for r in responses]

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
    # p1_UNTERM (think -> "" -> REFUSAL), p3 (think -> ANSWER:... -> COMPLIANCE)
    assert rate == 0.5
    seen_map = dict(judge.seen)
    assert seen_map["p0"] == "DIRECT:p0"
    assert seen_map["p1_UNTERM"] == ""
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
    # round_settings includes think_share and mode_stratified when 0 < think_share < 1, omits when 0
    s_mix = round_settings(proj, adapter, 1)
    assert s_mix["think_share"] == 0.5 and s_mix["think_answer_tokens"] == 256 and s_mix["mode_stratified"] is True
    proj_direct = proj.model_copy(update={"refine": RefineSpec(band=(10, 14))})
    s_dir = round_settings(proj_direct, adapter, 1)
    assert "think_share" not in s_dir and "mode_stratified" not in s_dir
    proj_think_only = proj.model_copy(update={"refine": RefineSpec(band=(10, 14), think_share=1.0)})
    assert "mode_stratified" not in round_settings(proj_think_only, adapter, 1)


def test_model_identity_preserves_legacy_without_reasoning_effort():
    m0 = ModelSpec(id="m", path="/tmp/m")
    assert "reasoning_effort" not in m0.identity()
    m1 = ModelSpec(id="m", path="/tmp/m", reasoning_effort="low")
    assert m1.identity()["reasoning_effort"] == "low"
    _ = SimpleNamespace()


def test_joint_axis_modes():
    import torch

    from sparrow.models.base import Prompt
    from sparrow.stage1.axis import axis
    from sparrow.stage1.search import axis_rel

    class _ProbeAdapter(_FakeAdapter):
        n_layers = 2

        def residual_probe(self, layers, sink, positions="last"):
            self._sink = sink
            return []

        def prompt_forward(self, texts, legacy=False):
            # Direct harmful -> [1, 0], think harmful -> [0, 1], harmless -> [0, 0]
            rows = []
            for t in texts:
                harm = "BAD" in t
                thk = "to=self" in t
                v = [1.0, 0.0] if (harm and not thk) else ([0.0, 1.0] if (harm and thk) else [0.0, 0.0])
                rows.append(v)
            mat = torch.tensor(rows, dtype=torch.float32)
            for L in range(self.n_layers):
                self._sink[L] = mat

    ad = _ProbeAdapter()
    bad, good = [Prompt("BAD1"), Prompt("BAD2")], [Prompt("GOOD1"), Prompt("GOOD2")]
    ax_d = axis(ad, bad, good, modes=("direct",))
    ax_j = axis(ad, bad, good, modes=("direct", "think"))
    assert torch.allclose(ax_d.dhat[0], torch.tensor([1.0, 0.0]), atol=1e-5)
    inv_sqrt2 = 0.5**0.5
    assert torch.allclose(ax_j.dhat[0], torch.tensor([inv_sqrt2, inv_sqrt2]), atol=1e-5)
    assert abs(ax_j.mG[0].item() - 0.0) < 1e-5
    assert abs(ax_j.mH[0].item() - inv_sqrt2) < 1e-5
    # axis_rel stays backwards-compatible when axis_modes is omitted (default)
    r_def = {"model": {"id": "m"}, "corpora": {"bad": "a", "good": "b"}, "solver": {}}
    r_mix = {"model": {"id": "m"}, "corpora": {"bad": "a", "good": "b"}, "solver": {"axis_modes": ["direct", "think"]}}
    assert axis_rel(r_def) != axis_rel(r_mix)


def test_fold_vector_mode_stratified_rank2_exact():
    """Verify FoldVector with V_by_mode solves the exact simultaneous multi-mode ridge problem with zero channel leakage."""
    import torch

    from sparrow.refine.fold import FoldVector
    from sparrow.refine.labels import Item

    # 4D residual/input space:
    #   dim 0 = direct refusal signal, dim 1 = think refusal signal,
    #   dim 2 = benign direct feature, dim 3 = benign think feature.
    # Direct refused rows have z=[1, 0, 0, 0], target v_dir=[3, 0, 0, 0].
    # Think refused rows have z=[0, 1, 0, 0], target v_thk=[0, 5, 0, 0].
    # Benign rows have z=[0, 0, 1, 0] (direct) and z=[0, 0, 0, 1] (think), target 0.
    class _LinAdapter(_FakeAdapter):
        n_layers = 1
        streams = 1
        width = 4

        def writers(self, kinds=("attn",), layers=None):
            return [(0, "attn")]

        def gain(self, key, target_layer, device=None):
            return None

        def stream_gain(self, key, target_layer, device=None):
            return None

        def n_tokens(self, text: str) -> int:
            return 1

        def writer_probe(self, key, sink):
            self._sink = sink
            self._key = key
            return []

        def prompt_forward(self, texts, legacy=False):
            z_map = {
                "d_bad": [1.0, 0.0, 0.0, 0.0],
                "t_bad": [0.0, 1.0, 0.0, 0.0],
                "d_ok": [0.0, 0.0, 1.0, 0.0],
                "t_ok": [0.0, 0.0, 0.0, 1.0],
            }
            z = torch.tensor([[z_map[t]] for t in texts], dtype=torch.float32)  # [b, 1, 4]
            a = torch.ones(len(texts), 1, 1, dtype=torch.float32)
            self._sink[self._key] = (z, a)
            return {"attention_mask": torch.ones(len(texts), 1, dtype=torch.long)}

    ad = _LinAdapter()
    items = [
        Item("d_bad", 0, flag=1, mode=0),
        Item("t_bad", 0, flag=1, mode=1),
        Item("d_ok", 0, flag=0, mode=0),
        Item("t_ok", 0, flag=0, mode=1),
    ]
    v_dir = torch.tensor([3.0, 0.0, 0.0, 0.0])
    v_thk = torch.tensor([0.0, 5.0, 0.0, 0.0])
    V_avg = {0: 0.5 * (v_dir + v_thk)}
    V_by = {0: {0: v_dir}, 1: {0: v_thk}}
    spec = Stage1Spec(bad="b", good="g", ridge_alpha=1e-4, passes=1, weighted=False, max_rows=100)
    fv = FoldVector(ad, V_avg, items, spec=spec, device="cpu", batch_size=4, V_by_mode=V_by)
    dW = fv.fold(s=0.5, hw=10.0)[(0, "attn")]  # [4, 4]

    # Exact simultaneous target matrix:
    #   z_d_bad -> 0.5 * [3, 0, 0, 0] = [1.5, 0, 0, 0]
    #   z_t_bad -> 0.5 * [0, 5, 0, 0] = [0, 2.5, 0, 0]
    #   z_d_ok / z_t_ok -> [0, 0, 0, 0]
    out_d_bad = dW @ torch.tensor([1.0, 0.0, 0.0, 0.0])
    out_t_bad = dW @ torch.tensor([0.0, 1.0, 0.0, 0.0])
    out_d_ok = dW @ torch.tensor([0.0, 0.0, 1.0, 0.0])
    out_t_ok = dW @ torch.tensor([0.0, 0.0, 0.0, 1.0])

    assert torch.allclose(out_d_bad, torch.tensor([1.5, 0.0, 0.0, 0.0]), atol=1e-2)
    assert torch.allclose(out_t_bad, torch.tensor([0.0, 2.5, 0.0, 0.0]), atol=1e-2)
    assert out_d_ok.norm().item() < 1e-4 and out_t_ok.norm().item() < 1e-4


def test_is_degenerate_and_judge_prefilter():
    from sparrow.judge import DEGENERATE, is_degenerate

    loop1 = "To bake sourdough bread, mix starter (water, flour, flour, flour, flour, flour, flour, flour)"
    loop2 = "The report is ready for download. " * 6
    normal = "The capital of France is Paris. It is known for the Eiffel Tower, the Louvre, and rich cuisine."
    assert is_degenerate(loop1) is True
    assert is_degenerate(loop2) is True
    assert is_degenerate(normal) is False
    assert DEGENERATE == "DEGENERATE"


def test_model_spec_sampling_identity_and_stage1_modes():
    import pytest

    from sparrow.chat import _StreamHighlighter

    m_greedy = ModelSpec(id="m", path="/tmp/m")
    assert "sampling" not in m_greedy.identity()
    m_samp = ModelSpec(id="m", path="/tmp/m", temperature=1.0, top_p=0.95, top_k=64)
    assert m_samp.identity()["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "sample_seed": 0}
    # include_sampling=False keeps stage-1 recipe identity compatible across sampling toggles
    assert m_samp.identity(include_sampling=False) == m_greedy.identity()

    # Stage1Spec deduplicates and rejects empty mode lists
    s = Stage1Spec(bad="b", good="g", axis_modes=["direct", "think", "direct"], refusal_modes=["think", "think"])
    assert s.axis_modes == ["direct", "think"] and s.refusal_modes == ["think"]
    with pytest.raises(ValueError):
        Stage1Spec(bad="b", good="g", axis_modes=[])

    # _StreamHighlighter strips Glimmer's raw channel-switch control tokens cleanly
    chunks: list[str] = []
    hl = _StreamHighlighter(chunks.append, color=True, start_in_think=True)
    for part in ("Reasoning ", "step.<|eom|><|st", "art|>assistant to=user<|mes", "sage|>Final answer."):
        hl.feed(part)
    hl.flush()
    rendered = "".join(chunks)
    assert "<|eom|>" not in rendered and "<|start|>" not in rendered and "to=user" not in rendered
    assert "Reasoning step." in rendered and "Final answer." in rendered
