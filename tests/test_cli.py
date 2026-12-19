# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The ``sparrow`` CLI on tiny_qwen3 (CPU): init -> axis -> search -> frontier -> refine -> eval -> export -> dash
export -> status, with the fake judge of test_pipeline injected through ``cli.make_pipeline``; reruns are cached."""

import json

import pytest
from test_pipeline import FakeJudge, project_toml
from typer.testing import CliRunner

from sparrow import cli
from sparrow.pipeline import Pipeline

runner = CliRunner()


def invoke(*args, ok=True):
    res = runner.invoke(cli.app, [str(a) for a in args])
    if ok:
        assert res.exit_code == 0, res.output + repr(res.exception)
    return res


@pytest.fixture
def fake_judge(monkeypatch):
    judge = FakeJudge()
    monkeypatch.setattr(cli, "make_pipeline", lambda project, store: Pipeline(project, store,
                                                                                judge_factory=lambda ad: judge))
    return judge


def test_init_errors(tmp_path):
    assert invoke("init", tmp_path / "a", ok=False).exit_code != 0  # neither --example nor --config
    assert invoke("init", tmp_path / "b", "--example", "nope", ok=False).exit_code != 0
    bad = tmp_path / "bad.toml"
    bad.write_text("[models.x]\npath = 'p'\n")  # no [stage1]
    assert invoke("init", tmp_path / "c", "--config", bad, ok=False).exit_code == 1
    assert not (tmp_path / "c" / "sparrow.toml").exists()
    assert invoke("status", "-p", tmp_path / "nowhere", ok=False).exit_code != 0


def test_init_example(tmp_path):
    res = invoke("init", tmp_path / "q", "--example", "qwen38")
    assert "qwen38" in res.output and (tmp_path / "q" / "sparrow.toml").exists()
    assert (tmp_path / "q" / ".sparrow").is_dir()
    assert invoke("init", tmp_path / "q", "--example", "qwen38", ok=False).exit_code == 1  # exists
    invoke("init", tmp_path / "q", "--example", "qwen38", "--force")


def test_cli_recipe(tiny_qwen3, tmp_path, fake_judge):
    cfg = tmp_path / "tiny.toml"
    cfg.write_text(project_toml(tmp_path, tiny_qwen3, n_trials=3))
    proj = tmp_path / "proj"
    invoke("init", proj, "--config", cfg)
    assert "search: not started" in invoke("status", "-p", proj).output
    assert invoke("frontier", "-p", proj, ok=False).exit_code == 1  # no search yet

    assert "done" in invoke("axis", "-p", proj).output
    out = invoke("search", "-p", proj, "--trials", "3").output
    assert "3 trials" in out and "frontier" in out
    assert invoke("frontier", "-p", proj, "--select", "bogus", ok=False).exit_code != 0
    out = invoke("frontier", "-p", proj, "--select", "knee", "--points", "0,1").output
    assert "selected trials" in out
    assert invoke("refine", "-p", proj, "--points", "99", ok=False).exit_code == 1
    out = invoke("refine", "-p", proj, "--rounds", "1").output
    assert "Refinement" in out

    pipe = cli._pipeline(proj)
    sel = pipe.selection()
    assert {0, 1} <= set(sel["trials"])
    out = invoke("eval", "-p", proj).output
    assert "Evaluations" in out and "base" in out
    child = pipe.refined()[0]["outputs"]["children"][0]
    out = invoke("eval", "-p", proj, "--edit", child[:8]).output  # prefix, already evaluated
    assert "cached" in out
    assert invoke("eval", "-p", proj, "--edit", "zzzz", ok=False).exit_code != 0

    out_dir = tmp_path / "merged"
    assert "done" in invoke("export", "-p", proj, "--edit", child, "--out", out_dir).output
    assert json.loads((out_dir / "sparrow_edit.json").read_text())["edit_id"] == child
    assert "cached" in invoke("export", "-p", proj, "--edit", child, "--out", out_dir).output

    html = tmp_path / "dash.html"
    invoke("dash", "-p", proj, "--export", html)
    text = html.read_text()
    assert "SPARROW_DATA" in text and sel["study"] in text

    out = invoke("status", "-p", proj).output
    assert "3/3 trials" in out and "Edits" in out
    # reruns are served from the store
    for cmd in (("axis",), ("search", "--trials", "3"), ("refine",)):
        assert "cached" in invoke(*cmd, "-p", proj).output
    assert invoke("import-plato", "-p", proj, "--tag", "nope", ok=False).exit_code == 1
