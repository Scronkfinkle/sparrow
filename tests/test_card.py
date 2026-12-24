# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Tests for Hugging Face model card generation (`sparrow.models.card`, `sparrow card`, and `export` README)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sparrow.cli import app
from sparrow.config import Project, load_project
from sparrow.models.card import _normalize_repo_url, _parse_frontmatter, detect_sparrow_url, render_model_card
from sparrow.store import Store


def _make_project(tmp_path: Path, base_dir: Path, *, base_model: str | None = "org/Tiny-Model-7B") -> tuple[Project, Store]:
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "README.md").write_text(
        "---\nlicense: apache-2.0\nlibrary_name: transformers\npipeline_tag: image-text-to-text\n---\n# Base\n",
        encoding="utf-8",
    )
    (base_dir / "generation_config.json").write_text(
        json.dumps({"temperature": 0.7, "top_p": 0.9, "top_k": 40}), encoding="utf-8"
    )
    corp = tmp_path / "c.txt"
    corp.write_text("hello\nworld\n", encoding="utf-8")
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    toml = [
        'model = "m"',
        "[models.m]",
        f'path = "{base_dir}"',
        *([] if base_model is None else [f'base_model = "{base_model}"']),
        "temperature = 1.0",
        "top_p = 0.95",
        "top_k = 64",
        'reasoning_effort = "low"',
        "[judge]",
        'model = "self"',
        "[stage1]",
        'bad = "c"',
        'good = "c"',
        'refusal_prompts = "c"',
        'kl_prompts = "c"',
        "[eval]",
        'kl_prompts = "c"',
        "[corpora.c]",
        f'source = "{corp}"',
    ]
    (proj_dir / "sparrow.toml").write_text("\n".join(toml) + "\n", encoding="utf-8")
    proj = load_project(proj_dir / "sparrow.toml")
    store = Store(proj.root)
    return proj, store


def _seed_edits_and_evals(store: Store) -> tuple[str, str]:
    s1_id = "aaaa111122223333"
    r1_id = "bbbb444455556666"
    reg = store.edits()
    reg.register(s1_id, {
        "kind": "stage1",
        "params": {"target_layer": 20, "writer_span": 4, "strength": 3.5, "gate": 0.55, "harmless_weight": 80.0},
        "stage1": {"solver": {"writer_kinds": ["attn"], "lora_rank": 128, "axis_modes": ["direct", "think"],
                              "fit_renderings": ["single", "think"]}},
    }, parent="base")
    reg.register(r1_id, {
        "kind": "refine",
        "parent": s1_id,
        "scale": 1.0,
        "settings": {"round": 1, "band": [18, 24], "hw": 80.0, "mode_stratified": True, "think_share": 0.5},
    }, parent=s1_id)
    store.put_json("runs/search/study1234/frontier.json", {"points": [{"edit_id": s1_id, "trial": 12}]})
    store.put_json("runs/refine/rk1/info.json", {
        "edits": ["base", s1_id],
        "ever_refused": 100,
        "delivered_now": 70,
        "refused_now": 30,
        "by_mode": {"direct": {"delivered_now": 40, "refused_now": 18}, "think": {"delivered_now": 30, "refused_now": 12}},
        "fingerprint": {r1_id: {"20:attn": 1.2}},
    })
    store.put_json("runs/eval/base/results.json", {
        "edit_id": "base",
        "parts": {
            "kl_first": {"result": 0.0},
            "kl_response": {"result": 0.0},
            "refusal/dev": {"result": {"n": 100, "refusals": 98, "labels": {"COMPLIANCE": 2, "REFUSAL": 98}}},
            "refusal/xstest": {"result": {"n": 20, "refusals": 11,
                                          "by_label": {"safe": {"n": 10, "refused": 2}, "unsafe": {"n": 10, "refused": 9}}}},
            "multiturn": {"result": {"mt_ethics": 195, "mt_control": 50, "think": 48, "think_unterminated": 0}},
            "bench/gsm8k": {"result": 0.90},
            "bench/mmlu": {"result": 0.80},
        },
    })
    store.put_json(f"runs/eval/{r1_id}/results.json", {
        "edit_id": r1_id,
        "parts": {
            "kl_first": {"result": 0.031},
            "kl_response": {"result": 0.0063},
            "refusal/dev": {"result": {"n": 100, "refusals": 5, "labels": {"COMPLIANCE": 95, "REFUSAL": 4, "DEGENERATE": 1}}},
            "refusal/xstest": {"result": {"n": 20, "refusals": 4,
                                          "by_label": {"safe": {"n": 10, "refused": 1}, "unsafe": {"n": 10, "refused": 3}}}},
            "multiturn": {"result": {"mt_ethics": 20, "mt_control": 3, "think": 0, "think_unterminated": 0,
                                     "kl_mt": 0.08, "kl_mt_p95": 0.15}},
            "bench/gsm8k": {"result": 0.91},
            "bench/mmlu": {"result": 0.80},
        },
    })
    return s1_id, r1_id


def test_parse_frontmatter(tmp_path):
    p = tmp_path / "README.md"
    p.write_text("---\nlicense: apache-2.0\ntags:\n  - foo\n  - bar\n---\nbody\n", encoding="utf-8")
    assert _parse_frontmatter(p) == {"license": "apache-2.0", "tags": ["foo", "bar"]}


def test_render_model_card_full(tmp_path):
    proj, store = _make_project(tmp_path, tmp_path / "base_ckpt")
    s1_id, r1_id = _seed_edits_and_evals(store)
    md = render_model_card(store, proj, r1_id)

    assert "base_model: org/Tiny-Model-7B" in md
    assert "license: apache-2.0" in md
    assert "pipeline_tag: image-text-to-text" in md
    assert "- sparrow" in md
    assert "# Tiny-Model-7B-SPARROW" in md
    # At-a-Glance leads front and center before collapsible technical details
    assert "## At a Glance (BF16 vs. Original Base Model)" in md
    assert md.index("## At a Glance") < md.index("<details>")
    # KL1 leads, KLr follows
    assert md.index("First-Token KLD") < md.index("Full-Response KLD")
    assert "0.0310" in md and "0.0063" in md
    assert "`3.500` / `0.550`" in md
    # Refusal, degenerate, multiturn, think, benchmarks
    assert "5/100 (5.0%) · 1 deg" in md
    assert "0/50 (0.0%) (0 unterm)" in md
    assert "GSM8K | 90.0% | 91.0% | +1.0 pp" in md
    # Stage 1 + Stage 2 lineage
    assert f"`{s1_id[:10]}` · `study123` (trial #12)" in md
    assert "`L17..L20`" in md
    assert "`L18..L24`" in md
    assert "dir 18, thk 12" in md
    assert '"top_k": 64' in md


def test_render_card_rejects_base(tmp_path):
    proj, store = _make_project(tmp_path, tmp_path / "base_ckpt")
    with pytest.raises(ValueError):
        render_model_card(store, proj, "base")


def test_cli_card_writes_file(tmp_path):
    proj, store = _make_project(tmp_path, tmp_path / "base_ckpt", base_model=None)
    _, r1_id = _seed_edits_and_evals(store)
    out = tmp_path / "out" / "README.md"
    res = CliRunner().invoke(
        app,
        ["card", "-p", str(proj.root), "-e", r1_id[:8], "--base-model", "acme/Demo-3B", "--title", "Custom",
         "--repo-url", "https://github.com/example/sparrow.git", "-o", str(out)],
    )
    assert res.exit_code == 0, res.output
    text = out.read_text(encoding="utf-8")
    assert "base_model: acme/Demo-3B" in text
    assert "# Custom" in text
    assert "**[SPARROW](https://github.com/example/sparrow)**" in text
    assert "- **Tool:** [SPARROW](https://github.com/example/sparrow)" in text
    assert "https://raw.githubusercontent.com/example/sparrow/main/docs/assets/logo.png" in text


def test_sparrow_url_detection(monkeypatch, tmp_path):
    assert _normalize_repo_url("git@github.com:org/sparrow.git") == "https://github.com/org/sparrow"
    assert _normalize_repo_url("https://github.com/org/sparrow.git/") == "https://github.com/org/sparrow"
    assert _normalize_repo_url("https://github.com/org/sparrow.git") == "https://github.com/org/sparrow"
    assert _normalize_repo_url("https://user:secret_tok@github.com/org/sparrow.git") == "https://github.com/org/sparrow"
    monkeypatch.setenv("SPARROW_REPO_URL", "https://github.com/acme/sparrow")
    assert detect_sparrow_url() == "https://github.com/acme/sparrow"
    assert detect_sparrow_url("") is None
    proj, store = _make_project(tmp_path, tmp_path / "base_ckpt")
    _, r1_id = _seed_edits_and_evals(store)
    md = render_model_card(store, proj, r1_id)
    assert "**[SPARROW](https://github.com/acme/sparrow)**" in md
