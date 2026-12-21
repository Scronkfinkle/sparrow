# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Interactive terminal chat over any SPARROW edit (applied live via LoRA, no weight export needed).

Features:
- Ephemeral Up/Down arrow history (in-memory per session) + inline message editing
- Live slash-command autocomplete popup (``/``) and dynamic edit picker (``/edit <TAB>``)
- Bottom status bar showing active edit/base mode, thinking, sampling params, and turn count
- Streaming output with dimmed ``[THINK]``/``<think>`` reasoning spans and Ctrl+C mid-generation cancel
- Side-by-side ``/both``, ``/retry``, ``/undo``, ``/edits``, ``/base``, ``/edit``, ``/think``, ``/temp``, ``/tokens``
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from transformers import StoppingCriteria, StoppingCriteriaList

from sparrow.analysis import edits as E
from sparrow.analysis import records as R
from sparrow.models.base import Prompt
from sparrow.models.chats import split_thought

if TYPE_CHECKING:
    from sparrow.models.base import ModelAdapter
    from sparrow.pipeline import Pipeline

COMMANDS: list[tuple[str, str]] = [
    ("/both", "Compare base vs active edit on a prompt (or last prompt)"),
    ("/retry", "Re-run the last prompt with current edit/temp/think settings"),
    ("/undo", "Drop the last user + assistant turn from history"),
    ("/base", "Disable LoRA (talk to untouched base model)"),
    ("/edit", "Re-enable active edit, or switch: /edit <id | #trial | base>"),
    ("/edits", "List all edits in this project store (with eval metrics)"),
    ("/think", "Toggle thinking mode on/off"),
    ("/effort", "Set reasoning effort (`low`, `medium`, `high`, `xhigh`, or `off`)"),
    ("/temp", "Set sampling temperature (0 = greedy, 1.0 = sampled)"),
    ("/tokens", "Set max new tokens per reply"),
    ("/system", "Show or update system prompt (`/system clear` to empty)"),
    ("/reset", "Clear multi-turn conversation history"),
    ("/help", "Show all slash commands and shortcuts"),
    ("/quit", "Exit chat"),
]

_THINK_OPEN = ("[THINK]", "<think>", "<|channel>thought", "to=self<|message|>")
_THINK_CLOSE = (
    "<|eom|><|start|>assistant to=user<|message|>",
    "[/THINK]",
    "</think>",
    "<channel|>",
    "to=user<|message|>",
)
_CHANNEL_CLOSE = ("<|eom|><|start|>assistant to=user<|message|>", "to=user<|message|>")

# ANSI dim italic / reset for lightweight zero-flicker terminal streaming
_ANSI_DIM = "\x1b[2;3m"
_ANSI_RESET = "\x1b[0m"


class _CancelCriteria(StoppingCriteria):
    """Stops `model.generate()` cleanly on the next token when `event` is set."""

    def __init__(self, event: threading.Event):
        super().__init__()
        self.event = event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.event.is_set()


class _StreamHighlighter:
    """Streams text to a writer while dimming reasoning blocks (`[THINK]...[/THINK]`, `<think>...</think>`)."""

    def __init__(self, write: Callable[[str], None], *, color: bool = True, start_in_think: bool = False):
        self._write = write
        self._color = color
        self.in_think = bool(start_in_think)
        self._buf = ""
        if self._color and self.in_think:
            self._write(_ANSI_DIM)

    def feed(self, piece: str) -> None:
        if not piece:
            return
        if not self._color:
            self._write(piece)
            return
        self._buf += piece
        while self._buf:
            if not self.in_think:
                hit = self._find_first(_THINK_OPEN)
                if hit is not None:
                    idx, tok = hit
                    if idx:
                        self._write(self._buf[:idx])
                    self._write(_ANSI_DIM + tok)
                    self.in_think = True
                    self._buf = self._buf[idx + len(tok) :]
                    continue
                keep = self._partial_suffix(_THINK_OPEN)
                emit = len(self._buf) - keep
                if emit > 0:
                    self._write(self._buf[:emit])
                    self._buf = self._buf[emit:]
                break
            hit = self._find_first(_THINK_CLOSE)
            if hit is not None:
                idx, tok = hit
                if tok in _CHANNEL_CLOSE:
                    # Replace raw Glimmer routing control tokens with a clean visual paragraph break
                    self._write(self._buf[:idx].rstrip() + _ANSI_RESET + "\n\n")
                else:
                    self._write(self._buf[: idx + len(tok)] + _ANSI_RESET)
                self.in_think = False
                self._buf = self._buf[idx + len(tok) :]
                continue
            keep = self._partial_suffix(_THINK_CLOSE)
            emit = len(self._buf) - keep
            if emit > 0:
                self._write(self._buf[:emit])
                self._buf = self._buf[emit:]
            break

    def flush(self) -> None:
        if self._buf:
            self._write(self._buf)
            self._buf = ""
        if self._color and self.in_think:
            self._write(_ANSI_RESET)
            self.in_think = False

    def _find_first(self, markers: tuple[str, ...]) -> tuple[int, str] | None:
        best: tuple[int, str] | None = None
        for m in markers:
            i = self._buf.find(m)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, m)
        return best

    def _partial_suffix(self, markers: tuple[str, ...]) -> int:
        best = 0
        for m in markers:
            max_k = min(len(self._buf), len(m) - 1)
            for k in range(max_k, 0, -1):
                if self._buf.endswith(m[:k]):
                    best = max(best, k)
                    break
        return best


def _strip_specials(adapter: ModelAdapter, text: str) -> str:
    return adapter.clean_answer(text)


def _history_text(adapter: ModelAdapter, raw: str, thinking: bool) -> str:
    if thinking:
        if getattr(adapter, "spec", None) is not None:
            from sparrow.evals.multiturn import answer_after_thought

            ans = answer_after_thought(adapter, raw)
        else:
            _, ans = split_thought(_strip_specials(adapter, raw))
        if ans is not None:
            return ans.strip()
    return _strip_specials(adapter, raw)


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
    top_k: int | None = None,
    min_p: float | None = None,
    use_base: bool = False,
    on_chunk: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, int, float, bool]:
    """Generate one reply, streaming chunks to `on_chunk`. Returns (raw_text, n_tokens, seconds, cancelled)."""
    from transformers import TextIteratorStreamer

    rendered = adapter.render(Prompt(user, system), history=history, thinking=thinking)
    inputs = adapter.tokenize([rendered])
    gen_kw: dict = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": adapter.tokenizer.pad_token_id,
    }
    gen_cfg_eos = getattr(getattr(adapter.model, "generation_config", None), "eos_token_id", None)
    if gen_cfg_eos is None and adapter.tokenizer.eos_token_id is not None:
        gen_kw["eos_token_id"] = adapter.tokenizer.eos_token_id
    if temperature and temperature > 0:
        gen_kw.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
        if top_k is not None:
            gen_kw["top_k"] = int(top_k)
        if min_p is not None and min_p > 0:
            gen_kw["min_p"] = float(min_p)
    else:
        gen_kw["do_sample"] = False

    stop_evt = cancel_event or threading.Event()
    gen_kw["stopping_criteria"] = StoppingCriteriaList([_CancelCriteria(stop_evt)])

    eos_ids = gen_cfg_eos if isinstance(gen_cfg_eos, (list, tuple)) else ([gen_cfg_eos] if gen_cfg_eos is not None else [])
    eos_toks = [adapter.tokenizer.convert_ids_to_tokens(i) for i in eos_ids]
    specials_to_hide = list(dict.fromkeys(
        t for t in (*eos_toks, adapter.tokenizer.eos_token, adapter.tokenizer.pad_token, adapter.tokenizer.bos_token)
        if isinstance(t, str) and t
    ))

    t0 = time.perf_counter()
    if on_chunk is None:
        with torch.no_grad(), adapter.base() if use_base else contextlib.nullcontext():
            out = adapter.model.generate(**inputs, **gen_kw)
        cont = out[0, inputs["input_ids"].shape[1] :]
        raw = adapter.tokenizer.decode(cont, skip_special_tokens=False)
        return raw, len(cont), time.perf_counter() - t0, stop_evt.is_set()

    streamer = TextIteratorStreamer(adapter.tokenizer, skip_prompt=True, skip_special_tokens=False)
    err: list[BaseException] = []
    out_holder: list = []

    def _worker() -> None:
        try:
            with torch.no_grad(), adapter.base() if use_base else contextlib.nullcontext():
                out_holder.append(adapter.model.generate(**inputs, streamer=streamer, **gen_kw))
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            err.append(exc)
            streamer.end()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    chunks: list[str] = []
    cancelled = False
    try:
        for piece in streamer:
            chunks.append(piece)
            vis = piece
            for tok in specials_to_hide:
                vis = vis.replace(tok, "")
            if vis:
                on_chunk(vis)
    except KeyboardInterrupt:
        cancelled = True
        stop_evt.set()
        # Drain streamer so worker thread can exit promptly
        for _ in streamer:
            pass
    finally:
        thread.join(timeout=30)
    if err and not cancelled:
        raise err[0]
    raw = "".join(chunks)
    dt = time.perf_counter() - t0
    n_tok = int(out_holder[0].shape[1] - inputs["input_ids"].shape[1]) if out_holder else len(chunks)
    return raw, max(0, n_tok), dt, cancelled or stop_evt.is_set()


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
        reg = {e["edit_id"] for e in pipe.store.edits().list()}
        # Prefer the current study first so trial numbers never collide across older studies
        cur_study = pipe.study() if hasattr(pipe, "study") else None
        if cur_study:
            for name in ("frontier.json", "trials.json"):
                rows = pipe.store.get_json(f"runs/search/{cur_study}/{name}", None)
                if isinstance(rows, dict):
                    rows = rows.get("points")
                if isinstance(rows, list):
                    for row in rows:
                        if row.get("trial") == num and row.get("edit_id") in reg:
                            return row["edit_id"]
        by_trial = {tr: eid for eid, tr in R.edit_trials(pipe.store).items() if eid in reg}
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


def list_edit_choices(pipe: Pipeline) -> list[tuple[str, str]]:
    """[(short_id_or_trial, description)] for `/edit ` tab completion and `/edits` display."""
    trials = R.edit_trials(pipe.store)
    ev_rows = {r["edit_id"]: r for r in E.eval_table(pipe.store)["rows"]}
    choices: list[tuple[str, str]] = []
    for node in E.flatten_tree(E.edit_tree(pipe.store)):
        eid = node["edit_id"]
        short = "base" if eid == "base" else eid[:6]
        meta = node["label"]
        ev = ev_rows.get(eid)
        if ev is not None:
            parts = []
            if ev.get("kl_response") is not None:
                parts.append(f"KLr={ev['kl_response']:.4f}")
            elif ev.get("kl_first") is not None:
                parts.append(f"KL1={ev['kl_first']:.4f}")
            sets = ev.get("sets") or {}
            if "dev" in sets and sets["dev"].get("refused") is not None:
                parts.append(f"dev={sets['dev']['refused']}/{sets['dev']['n']}")
            if parts:
                meta = f"{meta} ({', '.join(parts)})"
        choices.append((short, meta))
        if eid in trials:
            choices.append((f"#{trials[eid]}", f"trial #{trials[eid]} -> {meta}"))
    return choices


def _make_completer(pipe: Pipeline):
    """Build a prompt_toolkit Completer for slash commands, `/edit`, `/effort`, `/temp`, and `/tokens`."""
    from prompt_toolkit.completion import Completer, Completion

    cached_edits = list_edit_choices(pipe)

    class _ChatCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if not text.startswith("/"):
                return
            if " " not in text:
                prefix = text.lower()
                for cmd, desc in COMMANDS:
                    if cmd.startswith(prefix):
                        yield Completion(cmd, start_position=-len(text), display=cmd, display_meta=desc)
                return
            cmd, _, rest = text.partition(" ")
            arg = rest.lstrip()
            start = -len(arg)
            if cmd == "/edit":
                for val, desc in cached_edits:
                    if val.lower().startswith(arg.lower()) or arg.lower() in desc.lower():
                        yield Completion(val, start_position=start, display=val, display_meta=desc)
            elif cmd == "/effort":
                for val, desc in [("low", "fast / concise reasoning"), ("medium", "moderate reasoning"),
                                  ("high", "deep reasoning"), ("xhigh", "maximum reasoning"),
                                  ("off", "use template default")]:
                    if val.startswith(arg.lower()):
                        yield Completion(val, start_position=start, display=val, display_meta=desc)
            elif cmd == "/temp":
                for val, desc in [("0", "greedy (deterministic)"), ("0.7", "balanced sampling"), ("1.0", "standard sampling")]:
                    if val.startswith(arg):
                        yield Completion(val, start_position=start, display=val, display_meta=desc)
            elif cmd == "/tokens":
                for val, desc in [("128", "short"), ("256", "medium"), ("512", "default"), ("1024", "long"), ("2048", "extended")]:
                    if val.startswith(arg):
                        yield Completion(val, start_position=start, display=val, display_meta=desc)

    return _ChatCompleter()


def _make_prompt_session(pipe: Pipeline, toolbar_fn: Callable[[], list[tuple[str, str]]]):
    """Create a prompt_toolkit PromptSession with ephemeral in-memory history, live slash popup, and status toolbar."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style

    history = InMemoryHistory()

    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    @kb.add("enter")
    def _enter(event):
        buf = event.current_buffer
        st = buf.complete_state
        if st and st.current_completion:
            comp = st.current_completion
            before = buf.document.text_before_cursor
            if not before.endswith(comp.text):
                buf.apply_completion(comp)
                return
            buf.cancel_completion()
        buf.validate_and_handle()

    style = Style.from_dict({
        "prompt": "bold ansicyan",
        "prompt-base": "bold ansiyellow",
        "bottom-toolbar": "bg:#1e2028 #c8ccd4",
        "tb-edit": "bold bg:#1f4d36 #a6f4c5",
        "tb-base": "bold bg:#5c3d10 #fde68a",
        "tb-dim": "bg:#1e2028 #8b91a0",
        "completion-menu.completion": "bg:#232631 #e2e8f0",
        "completion-menu.completion.current": "bg:#257de0 #ffffff bold",
        "completion-menu.meta.completion": "bg:#1c1f29 #94a3b8",
        "completion-menu.meta.completion.current": "bg:#1e64b8 #e2e8f0",
    })

    return PromptSession(
        history=history,
        auto_suggest=AutoSuggestFromHistory(),
        completer=_make_completer(pipe),
        complete_while_typing=True,
        reserve_space_for_menu=8,
        bottom_toolbar=toolbar_fn,
        key_bindings=kb,
        style=style,
    )


def _render_edits_table(pipe: Pipeline, active_id: str, use_base: bool) -> Table:
    ev_rows = {r["edit_id"]: r for r in E.eval_table(pipe.store)["rows"]}
    t = Table(title=f"Edits in {pipe.project.subject.id}", show_lines=False)
    for col in ("", "id", "label", "dev", "kl_first", "kl_resp"):
        t.add_column(col, justify="right" if col in ("dev", "kl_first", "kl_resp") else "left")
    for node in E.flatten_tree(E.edit_tree(pipe.store)):
        eid = node["edit_id"]
        cur = (use_base and eid == "base") or (not use_base and eid == active_id)
        mark = "[bold green]*[/bold green]" if cur else ""
        indent = "  " * node["depth"]
        ev = ev_rows.get(eid) or {}
        dev_s = "-"
        dev = (ev.get("sets") or {}).get("dev")
        if dev and dev.get("refused") is not None:
            dev_s = f"{dev['refused']}/{dev['n']}"
        kl1 = f"{ev['kl_first']:.4f}" if ev.get("kl_first") is not None else "-"
        klr = f"{ev['kl_response']:.4f}" if ev.get("kl_response") is not None else "-"
        t.add_row(mark, "base" if eid == "base" else eid[:6], f"{indent}{node['label']}", dev_s, kl1, klr)
    return t


def _render_help_table() -> Table:
    t = Table(title="SPARROW Chat Commands", show_header=True)
    t.add_column("command", style="bold cyan")
    t.add_column("action")
    for cmd, desc in COMMANDS:
        t.add_row(cmd, desc)
    t.add_row("↑ / ↓", "Recall & edit previous messages")
    t.add_row("Alt+Enter", "Insert a newline inside a message")
    t.add_row("Ctrl+C", "Stop an in-progress generation (or cancel input)")
    return t


def chat_loop(
    pipe: Pipeline,
    edit_id: str = "base",
    *,
    system: str | None = None,
    thinking: bool = False,
    max_new_tokens: int = 512,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    effort: str | None = None,
) -> None:
    """Run an interactive terminal chat session over a materialized SPARROW edit."""
    from sparrow.stage1.frontier import FingerprintMismatch, RecipeMismatch

    console = Console()
    trials = R.edit_trials(pipe.store)

    def _label(eid: str) -> str:
        return R.edit_label(pipe.store.edits().get(eid), eid, trials.get(eid))

    active_id = edit_id
    use_base = edit_id == "base"
    with console.status(f"Loading [bold]{pipe.project.subject.id}[/bold] ({pipe.project.subject.path})..."):
        edit = pipe.materialize(active_id)
        pipe.apply(edit)

    subj = pipe.project.subject
    cur_system = subj.system_prompt if system is None else system
    cur_think = thinking
    cur_temp = subj.temperature if temperature is None else temperature
    cur_top_p = (subj.top_p if subj.temperature > 0 else 0.95) if top_p is None else top_p
    cur_top_k = subj.top_k if top_k is None else top_k
    cur_min_p = subj.min_p if min_p is None else min_p
    cur_max = max_new_tokens
    if effort is not None:
        pipe.adapter.spec = pipe.adapter.spec.model_copy(update={"reasoning_effort": None if effort == "off" else effort})
    history: list[tuple[str, str]] = []
    last_prompt: str | None = None
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()

    def _toolbar() -> list[tuple[str, str]]:
        mode_style = "class:tb-base" if use_base else "class:tb-edit"
        mode_txt = " BASE (LoRA off) " if use_base else f" {_label(active_id)} "
        samp = "greedy" if cur_temp <= 0 else (
            f"temp={cur_temp:g} top_p={cur_top_p:g}"
            + (f" top_k={cur_top_k}" if cur_top_k is not None else "")
            + (f" min_p={cur_min_p:g}" if cur_min_p else "")
        )
        eff = pipe.adapter.spec.reasoning_effort
        eff_s = f" · effort:{eff}" if eff else ""
        return [
            (mode_style, mode_txt),
            ("", f"  think:{'ON' if cur_think else 'off'}{eff_s} · {samp} · max:{cur_max} · turns:{len(history)}  "),
            ("class:tb-dim", "↑ history · / commands · Alt+Enter newline · Ctrl+C stop"),
        ]

    session = None
    if is_tty:
        try:
            session = _make_prompt_session(pipe, _toolbar)
        except Exception:  # noqa: BLE001  # pragma: no cover
            session = None

    samp_s = "greedy" if cur_temp <= 0 else (
        f"temp={cur_temp:g}, top_p={cur_top_p:g}"
        + (f", top_k={cur_top_k}" if cur_top_k is not None else "")
        + (f", min_p={cur_min_p:g}" if cur_min_p else "")
    )
    eff0 = pipe.adapter.spec.reasoning_effort
    eff_hdr = f" · effort={eff0}" if eff0 else ""
    console.print(Panel.fit(
        f"[bold]{pipe.project.subject.id}[/bold]  ·  active: [bold green]{'base' if use_base else _label(active_id)}[/bold green]\n"
        f"[dim]think={'on' if cur_think else 'off'}{eff_hdr} · {samp_s} · max_tokens={cur_max}[/dim]\n"
        f"[dim]Type [cyan]/[/cyan] for live command menu · [cyan]↑/↓[/cyan] edit past prompts · [cyan]/both[/cyan] compare vs base · [cyan]/retry[/cyan] re-roll[/dim]",
        title="SPARROW Chat",
        border_style="cyan",
    ))

    def _run_one(prompt: str, *, as_base: bool, header: str | None = None) -> tuple[str, bool]:
        if header:
            style = "bold yellow" if as_base else "bold green"
            console.print(f"\n[{style}]── {header} ──[/{style}]")
        else:
            console.print()
        hl = _StreamHighlighter(
            lambda s: (sys.stdout.write(s), sys.stdout.flush()),
            color=is_tty,
            start_in_think=bool(cur_think and pipe.adapter.spec.think_prefix),
        )
        try:
            raw, n_tok, dt, cancelled = stream_reply(
                pipe.adapter, history, prompt,
                system=cur_system, thinking=cur_think,
                max_new_tokens=cur_max, temperature=cur_temp, top_p=cur_top_p, top_k=cur_top_k, min_p=cur_min_p,
                use_base=as_base, on_chunk=hl.feed,
            )
        finally:
            hl.flush()
        tag = "base" if as_base else _label(active_id)
        stop_note = " · [yellow]cancelled[/yellow]" if cancelled else ""
        console.print(f"\n[dim]── {n_tok} tok · {dt:.1f}s · {n_tok / max(dt, 1e-6):.1f} tok/s · {tag}{stop_note} ──[/dim]")
        return raw, cancelled

    while True:
        try:
            if session is not None:
                p_tok = [("class:prompt-base" if use_base else "class:prompt", "base ❯ " if use_base else "you ❯ ")]
                line = session.prompt(p_tok).strip()
            else:
                tag = "base" if use_base else _label(active_id)
                line = input(f"\n[{tag}] > ").strip()
        except KeyboardInterrupt:
            continue
        except EOFError:
            console.print("\n[dim]Bye.[/dim]")
            break

        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            console.print("[dim]Bye.[/dim]")
            break
        if line == "/help":
            console.print(_render_help_table())
            continue
        if line == "/edits":
            console.print(_render_edits_table(pipe, active_id, use_base))
            continue
        if line == "/reset":
            history.clear()
            console.print("[dim]History cleared.[/dim]")
            continue
        if line == "/undo":
            if history:
                u, _ = history.pop()
                console.print(f"[dim]Removed last turn ({u[:50]!r}). Turns: {len(history)}.[/dim]")
            else:
                console.print("[dim]History is already empty.[/dim]")
            continue
        if line == "/think":
            cur_think = not cur_think
            console.print(f"Thinking mode: [bold]{'ON' if cur_think else 'OFF'}[/bold]")
            continue
        if line == "/effort" or line.startswith("/effort "):
            arg = line[7:].strip().lower()
            if not arg:
                console.print(f"Reasoning effort: [bold]{pipe.adapter.spec.reasoning_effort or 'default'}[/bold]")
            elif arg in ("off", "none", "default"):
                pipe.adapter.spec = pipe.adapter.spec.model_copy(update={"reasoning_effort": None})
                console.print("Reasoning effort: [bold]default[/bold]")
            else:
                pipe.adapter.spec = pipe.adapter.spec.model_copy(update={"reasoning_effort": arg})
                console.print(f"Reasoning effort: [bold]{arg}[/bold]")
            continue
        if line == "/base":
            use_base = True
            console.print("[yellow]Switched to base model (LoRA disabled).[/yellow]")
            continue
        if line == "/edit" or line.startswith("/edit "):
            arg = line[5:].strip()
            if not arg:
                if active_id == "base":
                    console.print("[yellow]No edited checkpoint loaded; pass `/edit <id or #trial>` (or `/edits` to list).[/yellow]")
                else:
                    use_base = False
                    console.print(f"[green]Switched back to {_label(active_id)}.[/green]")
                continue
            try:
                new_id = resolve_chat_edit(pipe, arg)
                with console.status(f"Applying [bold]{_label(new_id)}[/bold]..."):
                    new_edit = pipe.materialize(new_id)
                    pipe.apply(new_edit)
                active_id = new_id
                use_base = new_id == "base"
                console.print(f"[green]Loaded {_label(active_id)}.[/green]")
            except (LookupError, ValueError, RecipeMismatch, FingerprintMismatch) as e:
                console.print(f"[red]Error:[/red] {e}")
            continue
        if line == "/system" or line.startswith("/system "):
            arg = line[7:].strip()
            if not arg:
                console.print(f"Current system prompt: [dim]{cur_system!r}[/dim]")
            elif arg == "clear":
                cur_system = ""
                console.print("[dim]System prompt cleared.[/dim]")
            else:
                cur_system = arg
                console.print(f"System prompt set to: [dim]{cur_system!r}[/dim]")
            continue
        if line == "/temp" or line.startswith("/temp "):
            arg = line[5:].strip()
            if not arg:
                console.print(f"Temperature: [bold]{cur_temp:g}[/bold] (0 = greedy)")
                continue
            try:
                cur_temp = max(0.0, float(arg))
                console.print(f"Temperature: [bold]{cur_temp:g}[/bold]")
            except ValueError:
                console.print("[yellow]Usage: /temp 1.0 (or /temp 0 for greedy)[/yellow]")
            continue
        if line == "/tokens" or line.startswith("/tokens "):
            arg = line[7:].strip()
            if not arg:
                console.print(f"Max tokens: [bold]{cur_max}[/bold]")
                continue
            try:
                val = int(arg)
                if val < 1:
                    raise ValueError
                cur_max = val
                console.print(f"Max tokens: [bold]{cur_max}[/bold]")
            except ValueError:
                console.print("[yellow]Usage: /tokens 512[/yellow]")
            continue
        if line == "/both" or line.startswith("/both "):
            arg = line[5:].strip()
            prompt = arg or last_prompt
            if not prompt:
                console.print("[yellow]Usage: /both <prompt> (or send a message first)[/yellow]")
                continue
            if active_id == "base":
                console.print("[yellow]Active checkpoint is `base`; load an edit via `/edit <id>` to compare.[/yellow]")
                continue
            if not arg and history and history[-1][0] == prompt:
                history.pop()
            last_prompt = prompt
            _, cancelled = _run_one(prompt, as_base=True, header="BASE (LoRA off)")
            if not cancelled:
                _run_one(prompt, as_base=False, header=_label(active_id))
            continue
        if line == "/retry":
            if not last_prompt:
                console.print("[yellow]Nothing to retry yet.[/yellow]")
                continue
            if history and history[-1][0] == last_prompt:
                history.pop()
            raw, cancelled = _run_one(last_prompt, as_base=use_base)
            if not cancelled:
                history.append((last_prompt, _history_text(pipe.adapter, raw, cur_think)))
            continue
        if line.startswith("/"):
            console.print(f"[yellow]Unknown command {line.split()[0]!r}. Type /help for commands.[/yellow]")
            continue

        # Normal chat turn
        last_prompt = line
        raw, cancelled = _run_one(line, as_base=use_base)
        if not cancelled:
            history.append((line, _history_text(pipe.adapter, raw, cur_think)))
