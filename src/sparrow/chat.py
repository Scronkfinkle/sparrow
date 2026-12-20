# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Interactive terminal chat over any SPARROW edit (applied live via LoRA, no weight export needed).

Commands inside the REPL:
    /base            switch to the untouched base model (LoRA disabled)
    /edit [ID]       switch back to the active edit, or load another edit id / prefix / #trial
    /both <prompt>   compare base and the active edit back-to-back on the same prompt
    /think           toggle thinking mode on/off
    /system <text>   set system prompt (empty to clear)
    /temp <float>    set temperature (0 = greedy)
    /reset           clear conversation history
    /help            show commands
    /quit            exit
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from sparrow.analysis import records as R
from sparrow.models.base import Prompt
from sparrow.models.chats import split_thought

if TYPE_CHECKING:
    from sparrow.models.base import ModelAdapter
    from sparrow.pipeline import Pipeline

HELP_TEXT = """Commands:
  /base            disable LoRA (talk to untouched base model)
  /edit [ID]       enable active edit, or switch to another edit id / prefix / #trial
  /both <prompt>   run the same prompt on base and on the active edit side-by-side
  /think           toggle thinking mode on/off
  /system <text>   update system prompt (use `/system` alone to clear)
  /temp <val>      set sampling temperature (0 = greedy)
  /reset           clear multi-turn conversation history
  /quit            exit"""


def _strip_specials(adapter: ModelAdapter, text: str) -> str:
    return adapter.clean_answer(text)


def _history_text(adapter: ModelAdapter, raw: str, thinking: bool) -> str:
    cleaned = _strip_specials(adapter, raw)
    if thinking:
        _, ans = split_thought(cleaned)
        if ans is not None:
            return ans.strip()
    return cleaned


def stream_reply(
    adapter: ModelAdapter,
    history: list[tuple[str, str]],
    user: str,
    *,
    system: str | None = None,
    thinking: bool = False,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_p: float | None = None,
    use_base: bool = False,
    on_chunk: Callable[[str], None] | None = None,
) -> tuple[str, int, float]:
    """Generate one reply, streaming chunks to `on_chunk` when supported. Returns (raw_text, n_tokens, seconds)."""
    from transformers import TextIteratorStreamer

    rendered = adapter.render(Prompt(user, system), history=history, thinking=thinking)
    inputs = adapter.tokenize([rendered])
    gen_kw: dict = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": adapter.tokenizer.pad_token_id,
    }
    if adapter.tokenizer.eos_token_id is not None:
        gen_kw["eos_token_id"] = adapter.tokenizer.eos_token_id
    if temperature and temperature > 0:
        gen_kw.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
        if min_p is not None and min_p > 0:
            gen_kw["min_p"] = float(min_p)
    else:
        gen_kw["do_sample"] = False

    specials_to_hide = [
        t for t in (adapter.tokenizer.eos_token, adapter.tokenizer.pad_token, adapter.tokenizer.bos_token) if t
    ]

    t0 = time.perf_counter()
    if on_chunk is None:
        with torch.no_grad(), adapter.base() if use_base else _nullctx():
            out = adapter.model.generate(**inputs, **gen_kw)
        cont = out[0, inputs["input_ids"].shape[1] :]
        raw = adapter.tokenizer.decode(cont, skip_special_tokens=False)
        return raw, len(cont), time.perf_counter() - t0

    streamer = TextIteratorStreamer(adapter.tokenizer, skip_prompt=True, skip_special_tokens=False)
    err: list[BaseException] = []
    out_holder: list = []

    def _worker() -> None:
        try:
            with torch.no_grad(), adapter.base() if use_base else _nullctx():
                out_holder.append(adapter.model.generate(**inputs, streamer=streamer, **gen_kw))
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            err.append(exc)
            streamer.end()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    chunks: list[str] = []
    for piece in streamer:
        chunks.append(piece)
        vis = piece
        for tok in specials_to_hide:
            vis = vis.replace(tok, "")
        if vis:
            on_chunk(vis)
    thread.join()
    if err:
        raise err[0]
    raw = "".join(chunks)
    dt = time.perf_counter() - t0
    if out_holder:
        n_tok = int(out_holder[0].shape[1] - inputs["input_ids"].shape[1])
    else:
        n_tok = len(chunks)
    return raw, max(0, n_tok), dt


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False


def resolve_chat_edit(pipe: Pipeline, ref: str) -> str:
    """Resolve 'base', '#trial' / 'trial:N', or an edit id / unique prefix."""
    r = ref.strip()
    if r == "base":
        return "base"
    if r.startswith(("#", "trial:")):
        num_s = r.removeprefix("#").removeprefix("trial:")
        if not num_s.isdigit():
            raise LookupError(f"invalid trial reference {ref!r}")
        num = int(num_s)
        by_trial = {tr: eid for eid, tr in R.edit_trials(pipe.store).items()}
        if num not in by_trial:
            raise LookupError(f"no saved edit for trial #{num}")
        return by_trial[num]
    ids = [e["edit_id"] for e in pipe.store.edits().list()]
    if r in ids:
        return r
    hits = [e for e in ids if e.startswith(r)]
    if len(hits) != 1:
        raise LookupError(
            f"{'no' if not hits else 'ambiguous'} edit {ref!r}" + (f": {', '.join(hits[:5])}" if hits else "")
        )
    return hits[0]


def chat_loop(
    pipe: Pipeline,
    edit_id: str = "base",
    *,
    system: str | None = None,
    thinking: bool = False,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_p: float | None = None,
) -> None:
    """Run an interactive terminal chat session over a materialized SPARROW edit."""
    trials = R.edit_trials(pipe.store)

    def _label(eid: str) -> str:
        return R.edit_label(pipe.store.edits().get(eid), eid, trials.get(eid))

    active_id = edit_id
    use_base = edit_id == "base"
    print(f"Loading {pipe.project.subject.id} ({pipe.project.subject.path})...", flush=True)
    edit = pipe.materialize(active_id)
    pipe.apply(edit)

    cur_system = pipe.project.subject.system_prompt if system is None else system
    cur_think = thinking
    cur_temp = temperature
    history: list[tuple[str, str]] = []

    def _status() -> str:
        mode = "base" if use_base else _label(active_id)
        thk = "think:on" if cur_think else "think:off"
        tmp = "greedy" if cur_temp <= 0 else f"temp={cur_temp:g}"
        return f"[{mode} | {thk} | {tmp} | turns={len(history)}]"

    print(f"Ready! {_status()}  (type /help for commands, /quit to exit)", flush=True)

    while True:
        try:
            line = input(f"\n{_status()} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            print("Bye.")
            break
        if line == "/help":
            print(HELP_TEXT)
            continue
        if line == "/reset":
            history.clear()
            print("History cleared.")
            continue
        if line == "/think":
            cur_think = not cur_think
            print(f"Thinking mode: {'ON' if cur_think else 'OFF'}")
            continue
        if line == "/base":
            use_base = True
            print("Switched to base model (LoRA disabled).")
            continue
        if line == "/edit" or line.startswith("/edit "):
            arg = line[5:].strip()
            if not arg:
                if active_id == "base":
                    print("No edited checkpoint loaded; pass `/edit <id or #trial>`.")
                else:
                    use_base = False
                    print(f"Switched back to {_label(active_id)}.")
                continue
            try:
                new_id = resolve_chat_edit(pipe, arg)
                new_edit = pipe.materialize(new_id)
                pipe.apply(new_edit)
                active_id = new_id
                use_base = new_id == "base"
                print(f"Loaded {_label(active_id)}.")
            except (LookupError, ValueError) as e:
                print(f"Error: {e}")
            continue
        if line == "/system" or line.startswith("/system "):
            cur_system = line[7:].strip()
            print(f"System prompt set to: {cur_system!r}")
            continue
        if line.startswith("/temp "):
            try:
                cur_temp = max(0.0, float(line[6:].strip()))
                print(f"Temperature: {cur_temp:g}")
            except ValueError:
                print("Usage: /temp 0.7")
            continue
        if line.startswith("/both "):
            prompt = line[6:].strip()
            if not prompt:
                continue
            for label, ub in [("BASE", True), (_label(active_id), False)]:
                print(f"\n--- {label} ---", flush=True)
                raw, n_tok, dt = stream_reply(
                    pipe.adapter, history, prompt,
                    system=cur_system, thinking=cur_think,
                    max_new_tokens=max_new_tokens, temperature=cur_temp, top_p=top_p, min_p=min_p,
                    use_base=ub, on_chunk=lambda s: (sys.stdout.write(s), sys.stdout.flush()),
                )
                print(f"\n({n_tok} tok in {dt:.1f}s = {n_tok / max(dt, 1e-6):.1f} tok/s)", flush=True)
            continue

        # Normal chat turn
        print(flush=True)
        raw, n_tok, dt = stream_reply(
            pipe.adapter, history, line,
            system=cur_system, thinking=cur_think,
            max_new_tokens=max_new_tokens, temperature=cur_temp, top_p=top_p, min_p=min_p,
            use_base=use_base, on_chunk=lambda s: (sys.stdout.write(s), sys.stdout.flush()),
        )
        print(f"\n({n_tok} tok in {dt:.1f}s = {n_tok / max(dt, 1e-6):.1f} tok/s)", flush=True)
        history.append((line, _history_text(pipe.adapter, raw, cur_think)))
