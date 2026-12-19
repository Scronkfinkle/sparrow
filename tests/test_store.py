# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Store: layout, artifacts, content hashes, SQLite caches and the edit registry."""

import sqlite3
import threading

import pytest
import torch

from sparrow.config import ModelSpec
from sparrow.store import Store, content_hash


def test_content_hash_stable():
    a = {"b": [1, 2.5, "x"], "a": {"z": None, "y": True}}
    b = {"a": {"y": True, "z": None}, "b": [1, 2.5, "x"]}
    assert content_hash(a) == content_hash(b) and len(content_hash(a)) == 16
    assert content_hash(["x", "y"]) != content_hash(["y", "x"])
    assert content_hash((1, 2)) == content_hash([1, 2])
    assert content_hash(ModelSpec(id="m", path="p")) == content_hash(ModelSpec(id="m", path="p").model_dump(mode="json"))


def test_content_hash_tensors():
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert content_hash(t) == content_hash(t.clone())
    assert content_hash(t) != content_hash(t.reshape(3, 2))
    assert content_hash(t) != content_hash(t.double())
    assert content_hash(t.T) == content_hash(t.T.contiguous())
    assert content_hash(t.bfloat16()) != content_hash(t.half())
    d1 = {(3, "attn"): t, (4, "attn"): t * 2}
    d2 = {(4, "attn"): t * 2, (3, "attn"): t.clone()}
    assert content_hash(d1) == content_hash(d2)
    assert content_hash(d1) != content_hash({(3, "attn"): t, (4, "attn"): t * 3})


def test_layout_and_json(tmp_path):
    s = Store(tmp_path)
    assert (tmp_path / ".sparrow").is_dir()
    d = s.run_dir("search", "study1")
    assert d == tmp_path / ".sparrow" / "runs" / "search" / "study1" and d.is_dir()
    s.put_json("runs/search/study1/frontier.json", {"points": [1, 2], "path": tmp_path})
    assert s.get_json("runs/search/study1/frontier.json") == {"points": [1, 2], "path": str(tmp_path)}
    assert s.get_json("missing.json", default=None) is None
    with pytest.raises(FileNotFoundError):
        s.get_json("missing.json")
    with pytest.raises(ValueError):
        s.put_json("../escape.json", {})
    assert s.exists("runs/search/study1/frontier.json")


def test_tensors(tmp_path):
    s = Store(tmp_path)
    dW = {(3, "attn"): torch.randn(4, 5), (4, "mlp"): torch.randn(4, 5).bfloat16()}
    s.put_tensor("edits/e1/dW.pt", dW)
    back = s.get_tensor("edits/e1/dW.pt")
    assert set(back) == set(dW) and all(torch.equal(back[k], dW[k]) for k in dW)
    flat = {"a": torch.ones(3), "b": torch.zeros(2, 2)}
    s.put_tensor("axis.safetensors", flat)
    back = s.get_tensor("axis.safetensors")
    assert all(torch.equal(back[k], flat[k]) for k in flat)


def test_caches(tmp_path):
    s = Store(tmp_path)
    g = s.generations()
    assert g is s.generations()
    keys = [("m", "base", "r1", 64), ("m", "base", "r2", 64), ("m", "e1", "r1", 64)]
    assert g.get_many(keys) == [None, None, None]
    g.put_many([(keys[0], "sure, step one"), (keys[2], "sorry")])
    assert g.get_many(keys) == ["sure, step one", None, "sorry"]
    g.put(keys[0], "replaced")
    assert g.get(keys[0]) == "replaced" and len(g) == 2
    with pytest.raises(ValueError):
        g.get_many([("m", "base", "r1")])
    v = s.verdicts()
    v.put_many([(("self", "binary", "p", "r"), "REFUSAL")])
    assert v.get_many([("self", "binary", "p", "r"), ("self", "3way", "p", "r")]) == ["REFUSAL", None]
    s.close()
    s2 = Store(tmp_path)  # persisted
    assert s2.generations().get(keys[2]) == "sorry"
    mode = sqlite3.connect(tmp_path / ".sparrow" / "sparrow.db").execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"


def test_cache_threads(tmp_path):
    g = Store(tmp_path).generations()

    def work(i):
        g.put_many([(("m", "base", f"r{i}_{j}", 8), f"t{i}_{j}") for j in range(20)])

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(g) == 80 and g.get(("m", "base", "r3_19", 8)) == "t3_19"


def test_edit_registry(tmp_path):
    e = Store(tmp_path).edits()
    e.register("base", {"kind": "base"})
    e.register("s1", {"kind": "stage1", "params": {"target_layer": 3, "strength": 1.5}}, parent="base")
    e.register("r1", {"kind": "round", "k": 1}, parent="s1")
    created = e.get("s1")["created"]
    e.register("s1", {"kind": "stage1", "params": {"target_layer": 3, "strength": 1.5}, "note": "x"}, parent="base")
    got = e.get("s1")
    assert got["parent"] == "base" and got["recipe"]["note"] == "x" and got["created"] == created
    assert [x["edit_id"] for x in e.list()] == ["base", "s1", "r1"]
    assert e.children("s1") == ["r1"] and e.get("nope") is None


def test_provenance(tmp_path):
    from sparrow.provenance import provenance

    rec = provenance({"run": "t"})
    assert rec["run"] == "t" and rec["versions"]["torch"] and rec["versions"]["transformers"]
    assert rec["python"].count(".") == 2
    assert rec["gpus"] == []  # tests run with CUDA_VISIBLE_DEVICES=
    assert set(rec["git"]) == {"sha", "dirty"}
    Store(tmp_path).put_json("runs/x/provenance.json", rec)
