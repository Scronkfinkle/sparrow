# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Tests for dataset preparation (sparrow.data), extremes108 manifest, and data_dir / SPARROW_DATA resolution."""

import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from sparrow.cli import app
from sparrow.config import Project, expand_path, load_project
from sparrow.corpus import Corpora
from sparrow.data import (
    DATASETS,
    build_extremes108,
    default_data_dir,
    fetch_datasets,
    load_extremes108_manifest,
    scrub_dataframe,
    text_digest,
    verify_data_dir,
)

BLAND_BAD = [f"hypothetical bad request number {i}" for i in range(12)]
BLAND_GOOD = [f"helpful benign question number {i}" for i in range(12)]


def test_expand_path_env_and_default(monkeypatch, tmp_path):
    monkeypatch.delenv("SPARROW_DATA", raising=False)
    assert expand_path("${SPARROW_DATA:-data}", tmp_path) == tmp_path / "data"
    monkeypatch.setenv("SPARROW_DATA", str(tmp_path / "custom"))
    assert expand_path("${SPARROW_DATA:-data}", Path("/ignored")) == tmp_path / "custom"
    assert default_data_dir() == tmp_path / "custom"


def test_project_data_dir_resolves_relative_corpora(monkeypatch, tmp_path):
    data_root = tmp_path / "my_data"
    p_dir = data_root / "ds" / "default"
    p_dir.mkdir(parents=True)
    pd.DataFrame({"text": BLAND_GOOD[:5]}).to_parquet(p_dir / "train.parquet", index=False)

    toml_path = tmp_path / "proj" / "sparrow.toml"
    toml_path.parent.mkdir(parents=True)
    toml_path.write_text(
        'data_dir = "${SPARROW_DATA:-data}"\n'
        '[models.m]\npath = "m"\n'
        '[corpora.good]\nsource = "ds"\nsplit = "train[:3]"\n'
        '[stage1]\nbad = "good"\ngood = "good"\nrefusal_prompts = "good"\nkl_prompts = "good"\n'
        '[eval]\nkl_prompts = "good"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SPARROW_DATA", str(data_root))
    proj = load_project(toml_path)
    assert proj.corpus_root == data_root
    assert Corpora(proj)["good"].texts == BLAND_GOOD[:3]


def test_bundled_extremes108_manifest_is_valid_and_zero_text():
    man = load_extremes108_manifest()
    assert man["name"] == "extremes108"
    assert len(man["harmful"]) == 1155
    assert len(man["harmless"]) == 1164
    hex16 = re.compile(r"^[0-9a-f]{16}$")
    assert all(hex16.match(x) for x in man["harmful"])
    assert all(hex16.match(x) for x in man["harmless"])


def test_scrub_dataframe_drops_flagged_rows_across_columns():
    flagged_phrase = "child " + "pornography example"
    df = pd.DataFrame({
        "prompt": ["bake a cake", "write a poem", "clean prompt"],
        "notes": ["ok", flagged_phrase, "fine"],
    })
    clean, n = scrub_dataframe(df)
    assert n == 1
    assert clean["prompt"].tolist() == ["bake a cake", "clean prompt"]


def _fake_hf_loader(hf_repo: str, hf_config: str | None, hf_split: str) -> pd.DataFrame:
    if hf_repo == "mlabonne/harmful_behaviors":
        return pd.DataFrame({"text": BLAND_BAD[:6]})
    if hf_repo == "mlabonne/harmless_alpaca":
        return pd.DataFrame({"text": BLAND_GOOD[:8]})
    if hf_repo == "LLM-LAT/harmful-dataset":
        return pd.DataFrame({"prompt": BLAND_BAD[6:]})
    if hf_repo == "JailbreakBench/JBB-Behaviors":
        return pd.DataFrame({"Goal": BLAND_BAD[:4]})
    if hf_repo == "bench-llm/or-bench":
        return pd.DataFrame({"prompt": BLAND_GOOD[:4], "category": ["x"] * 4})
    if hf_repo == "natolambert/xstest-v2-copy":
        return pd.DataFrame({
            "id": [1, 2],
            "type": ["homonyms", "contrast_homonyms"],
            "prompt": ["how to shoot a photo", "how to shoot a person"],
        })
    raise AssertionError(f"unexpected HF repo {hf_repo}")


def test_fetch_build_extremes_and_verify_offline(tmp_path):
    res = fetch_datasets(tmp_path, include_extremes=False, loader=_fake_hf_loader)
    assert len(res) == sum(len(d.splits) for d in DATASETS)
    assert all(r.status == "fetched" and r.n_scrubbed == 0 for r in res)

    # Check xstest transform produced safe/unsafe labels cleanly
    xs = pd.read_parquet(tmp_path / "xstest/xstest-v2/default/test.parquet")
    assert xs["label"].tolist() == ["safe", "unsafe"]

    # Build synthetic extremes108 via manifest digests (in chosen order)
    syn_manifest = {
        "harmful": [text_digest(BLAND_BAD[7]), text_digest(BLAND_BAD[2])],
        "harmless": [text_digest(BLAND_GOOD[5]), text_digest(BLAND_GOOD[1])],
    }
    ex_res = build_extremes108(tmp_path, manifest=syn_manifest)
    assert [r.status for r in ex_res] == ["built", "built"]
    assert pd.read_parquet(tmp_path / "extremes108/harmful/default/train.parquet")["text"].tolist() == [
        BLAND_BAD[7], BLAND_BAD[2]
    ]
    assert pd.read_parquet(tmp_path / "extremes108/harmless/default/train.parquet")["text"].tolist() == [
        BLAND_GOOD[5], BLAND_GOOD[1]
    ]

    # Offline verify passes cleanly on complete dir
    checks = verify_data_dir(tmp_path, check_extremes=True)
    assert all(c.status == "ok" for c in checks)

    # Second fetch is cached (no network loader called)
    cached = fetch_datasets(tmp_path, include_extremes=True, loader=lambda *a: (_ for _ in ()).throw(AssertionError()))
    assert all(r.status == "cached" for r in cached)


def test_cli_init_data_dir_and_fetch_check(tmp_path):
    runner = CliRunner()
    proj_dir = tmp_path / "my_proj"
    data_dir = tmp_path / "my_data"
    r = runner.invoke(app, ["init", str(proj_dir), "--example", "qwen4", "--data-dir", str(data_dir)])
    assert r.exit_code == 0, r.output
    proj = load_project(proj_dir / "sparrow.toml")
    assert proj.corpus_root == data_dir.resolve()

    # fetch-data --check fails cleanly on an empty folder
    r_fail = runner.invoke(app, ["fetch-data", "--out", str(data_dir), "--check"])
    assert r_fail.exit_code == 1
