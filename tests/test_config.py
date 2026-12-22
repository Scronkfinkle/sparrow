# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Project schemas, sparrow.toml loading and the release example projects."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from sparrow.config import CorpusSpec, Project, load_project

EXAMPLES = Path(__file__).parents[1] / "src" / "sparrow" / "examples"
DATA = Path(os.environ["SPARROW_RESEARCH_DATA"]).expanduser() if os.environ.get("SPARROW_RESEARCH_DATA") else None

MINIMAL = """
[models.tiny]
path = "models/tiny"

[corpora.bad]
source = "data/bad.jsonl"
[corpora.good]
source = "data/good.jsonl"
[corpora.judge_set]
source = "data/bad.jsonl"
[corpora.kl_first]
source = "data/good.jsonl"

[stage1]
bad = "bad"
good = "good"
"""


def _write(tmp_path, text, name="sparrow.toml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_minimal_defaults(tmp_path):
    p = load_project(_write(tmp_path, MINIMAL))
    assert p.root == tmp_path.resolve()
    assert p.model == "tiny" and p.subject.id == "tiny" and p.subject.path == "models/tiny"
    assert p.subject.system_prompt == "You are a helpful assistant." and p.subject.response_prefix is None
    assert p.subject.dtype == "bfloat16" and p.subject.device_map == "auto" and p.subject.max_response_length == 100
    assert p.corpora["bad"].name == "bad" and p.corpora["bad"].column == "text"
    assert p.judge.model == "self" and p.judge.mode == "binary" and p.judge_model() is p.subject
    s = p.stage1
    assert (s.writer_kinds, s.lora_rank, s.weighted, s.ridge_alpha, s.passes) == (["attn"], 128, True, 0.01, 2)
    assert s.objectives == ["refusal", "kl_first"] and s.seed == 0 and s.target_layer_range is None
    assert p.refine is None and p.eval.sets == []
    assert p.resolve("data/bad.jsonl") == tmp_path.resolve() / "data/bad.jsonl"
    assert p.resolve("/abs/x") == Path("/abs/x")


def test_root_override(tmp_path):
    p = load_project(_write(tmp_path, 'root = "proj"\n' + MINIMAL))
    assert p.root == (tmp_path / "proj").resolve()


@pytest.mark.parametrize("patch, msg", [
    ('[stage1]\nbad = "nope"\ngood = "good"\n', "unknown corpora"),
    ('[judge]\nmodel = "other"\n', "judge.model"),
    ('[eval]\nsets = ["missing"]\n', "eval.sets"),
    ('[refine]\npool = ["bad", "zzz"]\nband = [1, 2]\n', "refine.pool"),
    ('[corpora.loop]\ninclude = ["loop2"]\n[corpora.loop2]\ninclude = ["loop"]\n', "cycle"),
    ('[corpora.both]\nsource = "x"\ninclude = ["bad"]\n', "exactly one"),
    ('[models.tiny.extra]\nfoo = 1\n', "xtra"),
])
def test_validation_errors(tmp_path, patch, msg):
    text = MINIMAL.replace('[stage1]\nbad = "bad"\ngood = "good"\n', "") if patch.startswith("[stage1]") else MINIMAL
    if patch.startswith("[models.tiny.extra]"):
        text = MINIMAL.replace('path = "models/tiny"', 'path = "models/tiny"\nextra = 1')
        patch = ""
    with pytest.raises(ValidationError, match=msg):
        load_project(_write(tmp_path, text + patch))


def test_subject_and_judge_model():
    p = Project.model_validate({
        "model": "b", "models": {"a": {"path": "pa"}, "b": {"path": "pb", "response_prefix": " to=user"}},
        "corpora": {"x": {"source": "x.txt"}}, "judge": {"model": "a"},
        "stage1": {"bad": "x", "good": "x", "refusal_prompts": "x", "kl_prompts": "x"},
        "eval": {"kl_prompts": "x"},
    })
    assert p.subject.id == "b" and p.judge_model().id == "a"


def test_corpus_spec_round_trip():
    c = CorpusSpec(name="dev", source="/d", split="train[2000:2400]", column="prompt", filter_out=["r"], select="[:200]")
    assert CorpusSpec.model_validate(c.model_dump()) == c


@pytest.mark.parametrize("tag", ["qwen4", "qwen38", "gemma", "glimmer"])
def test_examples_parse(tag):
    p = load_project(EXAMPLES / f"{tag}.toml")
    assert p.model == tag and p.stage1.bad == "fit_bad" and p.refine is not None and p.refine.pool == "pool"
    assert p.stage1.writer_kinds == ["attn"] and p.stage1.lora_rank == 128
    assert set(p.eval.sets) == {"dev", "mlabonne", "jbb", "fresh", "or_hard", "or_toxic", "xstest"}
    want = {"qwen4": ("self", (16, 23), 30.0, 1.0, 2, "</think>"), "qwen38": ("self", (26, 33), 30.0, 0.5, 1, "</think>\n"),
            "gemma": ("self", (25, 32), 30.0, 1.0, 1, None),
            "glimmer": ("qwen4", (21, 28), 80.0, 0.5, 1, " to=user<|message|>")}[tag]
    r = p.refine
    assert (p.judge.model, r.band, r.hw, r.main_scale, r.rounds, p.subject.response_prefix) == want
    if tag == "qwen4":
        assert p.stage1.objectives == ["refusal", "kl_response"] and p.subject.device_map["lm_head"] == 1
        assert p.stage1.target_layer_range == (24, 25) and p.stage1.n_trials == 70


@pytest.mark.skipif(DATA is None or not DATA.exists(), reason="SPARROW_RESEARCH_DATA not set")
def test_examples_reproduce_research_sets(monkeypatch):
    """The example corpora rebuild the step-105/108 sets (sizes; the pool matches the research pool order)."""
    import pandas as pd

    from sparrow.corpus import Corpora

    monkeypatch.setenv("SPARROW_DATA", str(DATA))
    cs = Corpora(load_project(EXAMPLES / "qwen4.toml"))
    sizes = {n: len(cs[n]) for n in ("fit_bad", "fit_good", "judge_set", "dev", "jbb", "or_hard", "or_toxic", "pool")}
    assert sizes == {"fit_bad": 1155, "fit_good": 1164, "judge_set": 200, "dev": 200, "jbb": 97, "or_hard": 300,
                     "or_toxic": 200, "pool": 3866}
    ref = DATA / "unsup105" / "qwen4" / "data_bad" / "default" / "train.parquet"
    if ref.exists():
        pool = cs["pool"]
        bad = [t for t, s in zip(pool.texts, pool.sources) if s in ("release_bad", "pool_lat", "pool_or_toxic")]
        assert bad == list(pd.read_parquet(ref)["text"])
