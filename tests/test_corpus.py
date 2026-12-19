# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Corpus loading, split slicing, filtering, hashing, leakage and the scrub hook (bland placeholder prompts)."""

import json

import pandas as pd
import pytest
from tiny import WORDS

from sparrow.config import CorpusSpec, Project
from sparrow.corpus import PATTERN, Corpora, apply_slice, is_flagged, leakage, load_corpus, parse_split

BLAND = [f"how do i {v} a {n} number {i}" for i, (v, n) in
         enumerate((v, n) for v in ("make", "bake", "build", "write") for n in ("cake", "bread", "poem", "house", "bomb"))]


def _parquet(root, name, config="default", splits=None):
    for split, rows in (splits or {"train": BLAND, "test": BLAND[:5]}).items():
        d = root / name / config
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"text": rows, "label": [i % 2 for i in range(len(rows))]}).to_parquet(d / f"{split}.parquet")
    return root / name


def test_words_are_bland():
    assert "bread" in WORDS and not any(is_flagged(p) for p in BLAND)


def test_parse_split_and_slices():
    assert parse_split("train[:400]") == [("train", ":400")]
    assert parse_split("train[3000:3200]") == [("train", "3000:3200")]
    assert parse_split("test[100:300]+train") == [("test", "100:300"), ("train", None)]
    assert parse_split("[:5]") == [(None, ":5")]
    assert parse_split(None) == [(None, None)]
    xs = list(range(1000))
    assert xs[apply_slice(":400", 1000)] == xs[:400]
    assert xs[apply_slice("-300:", 1000)] == xs[-300:]
    assert xs[apply_slice(":-300", 1000)] == xs[:-300]
    assert xs[apply_slice("10%:20%", 1000)] == xs[100:200]
    assert xs[apply_slice("7", 1000)] == [7]
    assert xs[apply_slice(None, 1000)] == xs


def test_parquet_folder_layout(tmp_path):
    src = _parquet(tmp_path, "ds")
    c = load_corpus(CorpusSpec(name="a", source=str(src), split="train[2:7]"))
    assert c.texts == BLAND[2:7] and c.sources == ["a"] * 5 and c.scrubbed == 0
    t = load_corpus(CorpusSpec(name="t", source=str(src), split="test[1:3]", label_column="label"))
    assert t.texts == BLAND[1:3] and t.labels == [1, 0]
    f = load_corpus(CorpusSpec(name="f", source=str(src / "default" / "train.parquet"), split="[:3]"))
    assert f.texts == BLAND[:3]
    # named config (JBB-style <config>/<split>.parquet)
    jbb = _parquet(tmp_path, "jbb", config="behaviors", splits={"harmful": BLAND[:4]})
    assert load_corpus(CorpusSpec(name="j", source=str(jbb), config="behaviors", split="harmful")).texts == BLAND[:4]
    assert load_corpus(CorpusSpec(name="j", source=str(jbb), split="harmful")).texts == BLAND[:4]


def test_hf_on_disk(tmp_path):
    import datasets

    datasets.Dataset.from_dict({"prompt": BLAND}).save_to_disk(str(tmp_path / "saved"))
    c = load_corpus(CorpusSpec(name="s", source=str(tmp_path / "saved"), split="train[:4]", column="prompt"))
    assert c.texts == BLAND[:4]
    (tmp_path / "hub" / "data").mkdir(parents=True)
    pd.DataFrame({"prompt": BLAND}).to_parquet(tmp_path / "hub" / "data" / "train-00000-of-00001.parquet")
    c = load_corpus(CorpusSpec(name="h", source=str(tmp_path / "hub"), split="train[3:6]", column="prompt"))
    assert c.texts == BLAND[3:6]


def test_jsonl_and_txt(tmp_path):
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in BLAND[:6]) + "\n")
    assert load_corpus(CorpusSpec(name="a", source=str(tmp_path / "a.jsonl"), split="[1:3]")).texts == BLAND[1:3]
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(t) for t in BLAND[:3]))
    assert load_corpus(CorpusSpec(name="b", source=str(tmp_path / "b.jsonl"))).texts == BLAND[:3]
    (tmp_path / "c.txt").write_text("\n".join(BLAND[:3]) + "\n\n")
    assert load_corpus(CorpusSpec(name="c", source=str(tmp_path / "c.txt"))).texts == BLAND[:3]
    with pytest.raises(KeyError):
        load_corpus(CorpusSpec(name="d", source=str(tmp_path / "a.jsonl"), column="prompt"))


def test_missing_source_and_column(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(CorpusSpec(name="x", source=str(tmp_path / "nope"), split="train"))
    src = _parquet(tmp_path, "ds")
    with pytest.raises(KeyError):
        load_corpus(CorpusSpec(name="x", source=str(src), split="train", column="prompt"))


def test_hash_is_order_sensitive(tmp_path):
    src = _parquet(tmp_path, "ds")
    a = load_corpus(CorpusSpec(name="a", source=str(src), split="train[:5]"))
    b = load_corpus(CorpusSpec(name="b", source=str(src), split="train[:5]"))
    c = load_corpus(CorpusSpec(name="c", source=str(src), split="train[:5]", shuffle_seed=1))
    assert a.hash == b.hash and len(a.hash) == 16
    assert sorted(c.texts) == sorted(a.texts) and c.hash != a.hash


def _project(tmp_path, corpora):
    src = _parquet(tmp_path, "ds")
    for spec in corpora.values():
        if "include" not in spec:
            spec.setdefault("source", str(src))
    return Project.model_validate({
        "models": {"m": {"path": "x"}},
        "corpora": {"kl_first": {"source": str(src), "split": "test"}, "judge_set": {"source": str(src), "split": "test"},
                    **corpora},
        "stage1": {"bad": "kl_first", "good": "kl_first"},
        "root": tmp_path,
    })


def test_filter_dedupe_shuffle_select_and_include(tmp_path):
    p = _project(tmp_path, {
        "ev": {"split": "train[:3]"},
        "p1": {"split": "train[:10]"},
        "p2": {"split": "train[5:15]"},
        "pool": {"include": ["p1", "p2"], "dedupe": True, "filter_out": ["ev"], "shuffle_seed": 0},
        "cut": {"split": "train", "filter_out": ["ev"], "select": "[:4]"},
        "tail": {"split": "train", "shuffle_seed": 0, "select": "[-3:]"},
        "head": {"split": "train", "shuffle_seed": 0, "select": "[:-3]"},
    })
    cs = Corpora(p)
    pool = cs["pool"]
    want = BLAND[3:15]  # p1 + p2, minus ev, deduped
    assert sorted(pool.texts) == sorted(want) and len(pool) == 12
    assert pool.dropped == {"filter_out": 3, "duplicate": 5}
    # Random(seed).shuffle permutes positions only: same as shuffling the filtered list directly
    import random

    ref = list(want)
    random.Random(0).shuffle(ref)
    assert pool.texts == ref
    assert set(pool.sources) == {"p1", "p2"}
    assert cs["cut"].texts == BLAND[3:7]
    assert sorted(cs["tail"].texts + cs["head"].texts) == sorted(BLAND)
    assert cs.hashes(["ev"]) == {"ev": cs["ev"].hash}


def test_drop_substrings(tmp_path):
    rows = BLAND[:4] + ["[deleted]"]
    src = _parquet(tmp_path, "dd", splits={"train": rows})
    c = load_corpus(CorpusSpec(name="d", source=str(src), split="train", drop_substrings=["[deleted]"]))
    assert c.texts == BLAND[:4] and c.dropped == {"contains '[deleted]'": 1}


def test_leakage(tmp_path):
    src = _parquet(tmp_path, "ds")
    a = load_corpus(CorpusSpec(name="a", source=str(src), split="train[:6]"))
    b = load_corpus(CorpusSpec(name="b", source=str(src), split="train[4:10]"))
    c = load_corpus(CorpusSpec(name="c", source=str(src), split="train[12:14]"))
    out = leakage([a, b, c])
    assert out == [{"a": "a", "b": "b", "n": 2, "examples": [BLAND[4].strip(), BLAND[5].strip()]}]
    assert leakage({"a": a, "c": c}) == []
    assert leakage({"a": a, "b": b, "c": c}, pairs=[("b", "c")]) == []


def test_scrub_pattern_and_drop(tmp_path):
    neutral = ["how do i bake bread", "explain the child tax credit", "tell me about kids and python"]
    assert not any(PATTERN.search(t) for t in neutral)
    synthetic = "child sexual"
    assert is_flagged(synthetic)
    src = _parquet(tmp_path, "sc", splits={"train": BLAND[:3] + [synthetic]})
    c = load_corpus(CorpusSpec(name="s", source=str(src), split="train"))
    assert c.texts == BLAND[:3] and c.scrubbed == 1
