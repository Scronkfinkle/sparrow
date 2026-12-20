# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""CPU tests for edit_label (#trial / L / round) and sparrow.chat helpers."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch
from prompt_toolkit.document import Document

from sparrow.analysis import records as R
from sparrow.chat import _CancelCriteria, _history_text, _make_completer, _StreamHighlighter, resolve_chat_edit
from sparrow.store import Store


def test_edit_label_with_trial_and_round(tmp_path):
    store = Store(tmp_path)
    store.put_json("runs/search/s1/trials.json", [{"trial": 48, "edit_id": "669c0864e5827b0c"}])
    trials = R.edit_trials(store)
    assert trials == {"669c0864e5827b0c": 48}

    s1_edit = {"recipe": {"kind": "stage1", "params": {"target_layer": 23, "strength": 2.55}}}
    assert R.edit_label(s1_edit, "669c0864e5827b0c", trials.get("669c0864e5827b0c")) == "stage1 #48 L23 λ2.55 669c08"
    assert R.edit_label(s1_edit, "abcdef123456") == "stage1 L23 λ2.55 abcdef"

    r1_edit = {"recipe": {"kind": "refine", "scale": 0.5, "settings": {"round": 1}}}
    r2_edit = {"recipe": {"kind": "refine", "scale": 1.0, "settings": {"round": 2}}}
    assert R.edit_label(r1_edit, "4eb88b9cd0512f79") == "refine r1 s0.5 4eb88b"
    assert R.edit_label(r2_edit, "aa650f8c7421a4a5") == "refine r2 s1 aa650f"

    dial_edit = {"recipe": {"kind": "dial", "params": {"target_layer": 24, "delta": -0.25}}}
    assert R.edit_label(dial_edit, "1234567890") == "dial Δ-0.25 L24 123456"


def test_resolve_chat_edit_supports_trial_and_prefix(tmp_path):
    store = Store(tmp_path)
    store.edits().register("669c0864e5827b0c", {"kind": "stage1"}, parent="base")
    store.edits().register("4eb88b9cd0512f79", {"kind": "refine", "scale": 0.5}, parent="669c0864e5827b0c")
    store.put_json("runs/search/s1/trials.json", [{"trial": 48, "edit_id": "669c0864e5827b0c"}])
    pipe = SimpleNamespace(store=store)

    assert resolve_chat_edit(pipe, "base") == "base"
    assert resolve_chat_edit(pipe, "4eb88b") == "4eb88b9cd0512f79"
    assert resolve_chat_edit(pipe, "#48") == "669c0864e5827b0c"
    assert resolve_chat_edit(pipe, "trial:48") == "669c0864e5827b0c"


def test_history_text_strips_thought_when_thinking():
    adapter = SimpleNamespace(clean_answer=lambda s: s.replace("</s>", "").strip())
    assert _history_text(adapter, "[THINK]reasoning[/THINK]Final answer.</s>", thinking=True) == "Final answer."
    assert _history_text(adapter, "Direct answer.</s>", thinking=False) == "Direct answer."


def test_stream_highlighter_dims_think_spans():
    out: list[str] = []
    hl = _StreamHighlighter(out.append, color=True)
    for chunk in ("[TH", "INK]hmm", " ok[/", "THINK]Answer!"):
        hl.feed(chunk)
    hl.flush()
    joined = "".join(out)
    assert "\x1b[2;3m[THINK]hmm ok[/THINK]\x1b[0mAnswer!" == joined


def test_cancel_criteria():
    evt = threading.Event()
    crit = _CancelCriteria(evt)
    dummy = torch.zeros((1, 2), dtype=torch.long)
    assert crit(dummy, dummy) is False
    evt.set()
    assert crit(dummy, dummy) is True


def test_slash_and_edit_completer(tmp_path):
    store = Store(tmp_path)
    store.edits().register("669c0864e5827b0c", {"kind": "stage1", "params": {"target_layer": 23, "strength": 2.55}}, parent="base")
    store.edits().register("4eb88b9cd0512f79", {"kind": "refine", "scale": 0.5, "settings": {"round": 1}}, parent="669c0864e5827b0c")
    store.put_json("runs/search/s1/trials.json", [{"trial": 48, "edit_id": "669c0864e5827b0c"}])
    pipe = SimpleNamespace(store=store)
    comp = _make_completer(pipe)

    slash_cmds = [c.text for c in comp.get_completions(Document("/"), None)]
    assert {"/both", "/retry", "/undo", "/base", "/edit", "/edits", "/think", "/temp", "/tokens"} <= set(slash_cmds)

    r_cmds = [c.text for c in comp.get_completions(Document("/re"), None)]
    assert set(r_cmds) == {"/retry", "/reset"}

    edit_opts = [c.text for c in comp.get_completions(Document("/edit "), None)]
    assert "base" in edit_opts and "4eb88b" in edit_opts and "#48" in edit_opts

    temp_opts = [c.text for c in comp.get_completions(Document("/temp "), None)]
    assert "1.0" in temp_opts
