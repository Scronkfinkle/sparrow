# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The ``sparrow`` command line: the recipe's stages over one project folder (``sparrow.toml`` + ``.sparrow/``).

    sparrow fetch-data [--out DIR] [--check]
    sparrow init DIR [--example qwen4 | --config FILE] [--data-dir DIR]
    sparrow axis | search [--trials N] | frontier [--select RULE] [--points 3,5] | refine [--points 3,5,7] [--rounds N]
    sparrow eval [--edit ID ... | --all] | chat [--edit ID] | card --edit ID | export --edit ID --out DIR | run
    sparrow dial --deltas ... | dash [--port P] [--export FILE.html] | status

Every command takes ``--project/-p`` (a folder holding ``sparrow.toml``, or the toml itself; default: the current
folder). Stages skip work whose outputs exist; ``--force`` reruns them.
"""

from __future__ import annotations

import logging
from importlib import resources
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from sparrow.config import Project, load_project
from sparrow.store import Store

EXAMPLES = resources.files("sparrow") / "examples"  # package data: works from a wheel too
PROJECT_FILE = "sparrow.toml"

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False,
                  help="SPARROW: closed-form refusal editing (stage-1 frontier + training-free refinement).")
console = Console()

ProjectOpt = Annotated[Path, typer.Option("--project", "-p", help="Project folder or its sparrow.toml.")]
ForceOpt = Annotated[bool, typer.Option("--force", help="Rerun even if the outputs exist.")]


# ---------------------------------------------------------------------------------------------- helpers
def example_names() -> list[str]:
    """The bundled example configs (``sparrow/examples/<name>.toml``)."""
    return sorted(p.name.removesuffix(".toml") for p in EXAMPLES.iterdir() if p.name.endswith(".toml"))


def project_file(path: Path) -> Path:
    p = Path(path)
    f = p / PROJECT_FILE if p.is_dir() else p
    if not f.is_file():
        raise typer.BadParameter(f"no {PROJECT_FILE} at {p} (run `sparrow init {p}` first)", param_hint="--project")
    return f


def open_project(path: Path) -> tuple[Project, Store]:
    project = load_project(project_file(path))
    return project, Store(project.root)


def make_pipeline(project: Project, store: Store):
    """The Pipeline the commands use (tests patch this to inject a fake judge)."""
    from sparrow.pipeline import Pipeline

    return Pipeline(project, store)


def _pipeline(path: Path):
    return make_pipeline(*open_project(path))


def _ints(s: str | None) -> list[int] | None:
    if s is None or not s.strip():
        return None
    try:
        return [int(x) for x in s.replace(" ", "").split(",") if x]
    except ValueError as e:
        raise typer.BadParameter(f"expected trial numbers like 3,5,7, got {s!r}") from e


def _floats(s: str) -> list[float]:
    try:
        vals = [float(x) for x in s.replace(" ", "").split(",") if x]
    except ValueError as e:
        raise typer.BadParameter(f"expected comma-separated numbers like -0.25,0.5,1.0, got {s!r}") from e
    if not vals:
        raise typer.BadParameter("give at least one delta value")
    return vals


def _fmt(x, digits: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def _cached(rec: dict) -> str:
    return "[dim]cached[/dim]" if rec.get("cached") else f"[green]done[/green] in {rec.get('seconds', 0):.1f}s"


def resolve_edit(store: Store, ref: str) -> str:
    """An edit id from a full id or a unique prefix ("base" stays "base")."""
    if ref == "base":
        return ref
    ids = [e["edit_id"] for e in store.edits().list()]
    if ref in ids:
        return ref
    hits = [e for e in ids if e.startswith(ref)]
    if len(hits) != 1:
        raise typer.BadParameter(f"{'no' if not hits else 'ambiguous'} edit {ref!r}" +
                                 (f": {', '.join(hits[:5])}" if hits else ""), param_hint="--edit")
    return hits[0]


def frontier_table(pipe, title: str | None = None) -> Table:
    from sparrow.stage1.frontier import frontier_edge_warnings, ranges_from_spec

    front = pipe.frontier()
    sel = set((pipe.selection() or {}).get("trials", []))
    meta = pipe.store.get_json(f"runs/search/{front.study}/study.json", None) or {}
    edges = frontier_edge_warnings(front, ranges_from_spec(pipe.project.stage1, meta.get("targets")))
    t = Table(title=title or f"Stage-1 frontier ({len(front)} points, study {front.study[:8]})")
    t.add_column("trial", justify="right")
    for o in front.objectives:
        t.add_column(o, justify="right")
    for c in ("T", "span", "λ", "τ", "hw"):
        t.add_column(c, justify="right")
    t.add_column("edit")
    t.add_column("sel")
    if edges:
        t.add_column("edges")
    for p in front.points:
        q = p.params
        row = [str(p.trial), *[_fmt(p.objectives.get(o)) for o in front.objectives],
               _fmt(q.get("target_layer")), _fmt(q.get("writer_span")), _fmt(q.get("strength"), 3),
               _fmt(q.get("gate"), 3), _fmt(q.get("harmless_weight"), 3), p.edit_id[:10],
               "[bold green]*[/bold green]" if p.trial in sel else ""]
        if edges:
            row.append(f"[yellow]{', '.join(edges[p.trial])}[/yellow]" if p.trial in edges else "")
        t.add_row(*row)
    return t


def eval_table(store: Store, edit_ids: list[str] | None = None) -> Table:
    from sparrow import analysis as A

    data = A.eval_table(store, edit_ids)
    t = Table(title="Evaluations")
    for c in ("edit", "label", "kl_first", "kl_response"):
        t.add_column(c, justify="left" if c in ("edit", "label") else "right")
    for s in data["sets"]:
        t.add_column(f"{s['name']} refused", justify="right")
    for b in data["benchmarks"]:
        t.add_column(b, justify="right")
    for r in data["rows"]:
        cells = [r["edit_id"][:10], r["label"], _fmt(r["kl_first"]), _fmt(r["kl_response"])]
        for s in data["sets"]:
            v = r["sets"].get(s["name"])
            if v is None:
                cells.append("-")
            elif s["xstest"]:
                cells.append(f"safe {_fmt(v['rate_safe'], 3)} / unsafe {_fmt(v['rate_unsafe'], 3)}")
            else:
                cells.append(f"{v['refused']}/{v['n']}")
        cells += [_fmt(r["benchmarks"].get(b)) for b in data["benchmarks"]]
        t.add_row(*cells)
    return t


def refine_table(res: dict) -> Table:
    t = Table(title="Refinement")
    for c in ("trial", "point", "round", "ever refused", "delivered", "still refused", "children", "status"):
        t.add_column(c)
    for trial, rec in res.items():
        for r in rec["outputs"]["rounds"]:
            c = r["counts"]
            kids = ", ".join(f"s{s}={e[:8]}" for s, e in r["children"].items()) or "-"
            t.add_row(str(trial), rec["inputs"]["point"][:10], str(r["k"]), _fmt(c.get("ever_refused")),
                      _fmt(c.get("delivered_now")), _fmt(c.get("refused_now")), kids,
                      f"skipped: {r['skipped']}" if r["skipped"] else _cached(rec))
    return t


def _rebuild_errors() -> tuple[type[Exception], ...]:
    """Errors of re-solving a stage-1 point under a changed project (imported lazily: they pull in torch)."""
    from sparrow.stage1.frontier import FingerprintMismatch, RecipeMismatch

    return RecipeMismatch, FingerprintMismatch


def _study_locked() -> type[Exception]:
    from sparrow.stage1.search import StudyLocked

    return StudyLocked


def _fail(e: Exception) -> NoReturn:
    console.print(f"[red]error:[/red] {e}")
    raise typer.Exit(1)


# ---------------------------------------------------------------------------------------------- commands
def _version_callback(value: bool) -> None:
    if value:
        from sparrow import __version__

        console.print(f"sparrow {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
    version: Annotated[bool, typer.Option("--version", "-V", callback=_version_callback, is_eager=True,
                                          help="Show SPARROW version and exit.")] = False,
) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(message)s", datefmt="[%X]",
                        handlers=[RichHandler(console=console, show_path=False)], force=True)


@app.command()
def doctor(
    project: Annotated[Path | None, typer.Option("--project", "-p", help="Optional project folder or sparrow.toml to validate.")] = None,
    vllm_python: Annotated[str | None, typer.Option("--vllm-python", help="Optional external vLLM Python path to verify.")] = None,
) -> None:
    """Check Python, CUDA/GPUs, dependencies, optional vLLM/lm-eval backends, datasets, and project config."""
    from rich.markup import escape

    from sparrow.doctor import run_doctor

    checks = run_doctor(project_path=project, vllm_python=vllm_python)
    t = Table(title="SPARROW Doctor")
    for c in ("check", "status", "detail"):
        t.add_column(c)
    failed = False
    for c in checks:
        if c.status == "fail":
            failed = True
            st = "[red]FAIL[/red]"
        elif c.status == "warn":
            st = "[yellow]WARN[/yellow]"
        else:
            st = "[green]OK[/green]"
        t.add_row(c.name, st, escape(c.detail))
    console.print(t)
    if failed:
        raise typer.Exit(1)


def _set_toml_data_dir(text: str, data_dir: str) -> str:
    """Replace an existing top-level ``data_dir = ...`` line, or insert one before the first ``[section]``."""
    import re

    escaped = data_dir.replace("\\", "\\\\").replace('"', '\\"')
    line = f'data_dir = "{escaped}"'
    sec = re.search(r'(?m)^\[', text)
    head, tail = (text[:sec.start()], text[sec.start():]) if sec else (text, "")
    m = re.search(r'(?m)^data_dir\s*=\s*.*$', head)
    if m:
        return head[:m.start()] + line + head[m.end():] + tail
    if sec:
        return head + line + "\n\n" + tail
    return line + "\n" + text


@app.command("fetch-data")
def fetch_data(
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Target data folder (default: $SPARROW_DATA or ./data).")] = None,
    only: Annotated[list[str] | None, typer.Option("--only", help="Fetch only specific dataset key(s) (repeatable).")] = None,
    skip_extremes: Annotated[bool, typer.Option("--skip-extremes", help="Skip building extremes108 from the SHA-256 manifest.")] = False,
    check: Annotated[bool, typer.Option("--check", help="Offline verification only: check splits exist and have 0 flagged rows.")] = False,
    force: ForceOpt = False,
) -> None:
    """Download & scrub SPARROW's public Hugging Face datasets (and reconstruct extremes108) into a local folder."""
    from sparrow.data import default_data_dir, fetch_datasets, verify_data_dir

    target = out if out is not None else default_data_dir()
    try:
        rows = (verify_data_dir(target, check_extremes=not skip_extremes)
                if check else fetch_datasets(target, only=only, include_extremes=not skip_extremes, force=force))
    except (ValueError, FileNotFoundError, KeyError, OSError) as e:
        _fail(e)

    t = Table(title=f"SPARROW datasets ({target.resolve()})")
    for c in ("dataset", "split", "rows", "scrubbed", "status", "detail"):
        t.add_column(c, justify="right" if c in ("rows", "scrubbed") else "left")
    bad = False
    for r in rows:
        if r.status in ("missing", "flagged", "error"):
            bad = True
            st = f"[red]{r.status}[/red]"
        elif r.status in ("fetched", "built", "ok"):
            st = f"[green]{r.status}[/green]"
        else:
            st = f"[dim]{r.status}[/dim]"
        t.add_row(r.key, r.split, str(r.n_rows), str(r.n_scrubbed), st, r.detail)
    console.print(t)
    if bad:
        raise typer.Exit(1)
    if not check:
        console.print(f"ready: pass [bold]--data-dir {target.resolve()}[/bold] to `sparrow init`, "
                      f"or export [bold]SPARROW_DATA={target.resolve()}[/bold]")


@app.command()
def init(directory: Annotated[Path, typer.Argument(help="Project folder (created if missing).")],
         example: Annotated[str | None, typer.Option(help=f"Start from examples/<name>.toml: "
                                                     f"{', '.join(example_names())}.")]
         = None,
         config: Annotated[Path | None, typer.Option(help="Start from this toml instead.")] = None,
         model: Annotated[str | None, typer.Option("--model", "-m", help="Auto-generate sparrow.toml for any HF repo ID or local model path.")] = None,
         backend: Annotated[str, typer.Option("--backend", help="Generation backend for --model: hf | vllm | vllm_subprocess | auto.")] = "hf",
         vllm_python: Annotated[str | None, typer.Option("--vllm-python", help="Isolated vLLM Python executable for --model.")] = None,
         data_dir: Annotated[Path | None, typer.Option("--data-dir", help="Local dataset folder (writes data_dir into sparrow.toml).")] = None,
         force: ForceOpt = False) -> None:
    """Create a project folder: sparrow.toml (from --model auto-detect, --example, or --config) and its .sparrow store."""
    chosen = sum(x is not None for x in (example, config, model))
    if chosen != 1:
        raise typer.BadParameter("give exactly one of --model, --example, or --config")
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / PROJECT_FILE
    if dst.exists() and not force:
        _fail(FileExistsError(f"{dst} exists (use --force to overwrite)"))
    if model is not None:
        from sparrow.autodetect import render_project_toml

        dd = str(data_dir.expanduser().resolve()) if data_dir is not None else None
        text = render_project_toml(model, data_dir=dd, backend=backend, vllm_python=vllm_python)
    else:
        src = config if config is not None else EXAMPLES / f"{example}.toml"
        if not src.is_file():
            raise typer.BadParameter(f"no such config {src}" if config is not None else
                                     f"no example {example!r} (have: {', '.join(example_names())})")
        text = src.read_text(encoding="utf-8")
        if data_dir is not None:
            text = _set_toml_data_dir(text, str(data_dir.expanduser().resolve()))
    tmp = directory / f".{PROJECT_FILE}.tmp"
    tmp.write_text(text, encoding="utf-8")
    try:
        project = load_project(tmp)
    except (ValueError, OSError) as e:  # pydantic ValidationError is a ValueError; tomllib errors too
        tmp.unlink(missing_ok=True)
        _fail(e)
    tmp.replace(dst)
    Store(project.root)
    console.print(f"[green]initialized[/green] {dst} (model [bold]{project.subject.id}[/bold] = "
                  f"{project.subject.path}, backend={project.subject.backend}, judge={project.judge.model}, "
                  f"{len(project.corpora)} corpora, data_dir={project.corpus_root})")
    console.print("next: sparrow fetch-data (once), sparrow run, sparrow dash")


@app.command()
def axis(project: ProjectOpt = Path("."), force: ForceOpt = False) -> None:
    """Stage 1: the harm axis per layer (last-token means of the fit corpora)."""
    pipe = _pipeline(project)
    rec = pipe.axis(force=force)
    console.print(f"axis: {_cached(rec)} ({rec['outputs']['layers']} layers, {rec['outputs']['axis']})")


@app.command()
def search(project: ProjectOpt = Path("."),
           trials: Annotated[int | None, typer.Option("--trials", "-n", help="Completed trials wanted.")] = None,
           worker: Annotated[int | None, typer.Option("--worker", help="Parallel worker id (0, 1, ...) for multi-GPU search.")] = None,
           cache_capture: Annotated[bool, typer.Option("--cache-capture", help="Persist Stage-1 capture tensor to disk so sibling workers reuse it.")] = False,
           force: ForceOpt = False) -> None:
    """Stage 1: run or resume the Optuna study; saves the Pareto frontier as configs."""
    pipe = _pipeline(project)
    pipe.cache_capture = cache_capture
    try:
        rec = pipe.search(trials, force=force, worker=worker)
    except _study_locked() as e:
        _fail(e)
    console.print(f"search: {_cached(rec)} ({rec['outputs']['n_complete']} trials, study {rec['outputs']['study']})")
    console.print(frontier_table(pipe))


@app.command()
def frontier(project: ProjectOpt = Path("."),
             select: Annotated[list[str] | None, typer.Option(
                 "--select", "-s", help="Selection rule (repeatable): knee | all | margin:M[:K] | lowest_kl:X | "
                 "spread:N.")] = None,
             points: Annotated[str | None, typer.Option(help="Also select these trial numbers, e.g. 3,5,7.")] = None,
             ) -> None:
    """Show the frontier; with --select / --points, save the selection that refine and eval use."""
    pipe = _pipeline(project)
    try:
        if select or points:
            sel = pipe.select(select, _ints(points))
            console.print(f"selected trials {sel['trials']} ({', '.join(sel['rules']) or 'explicit'})")
        console.print(frontier_table(pipe))
    except LookupError as e:
        _fail(e)


@app.command()
def refine(project: ProjectOpt = Path("."),
           points: Annotated[str | None, typer.Option(help="Trial numbers (default: the selection), e.g. 3,5,7.")]
           = None,
           rounds: Annotated[int | None, typer.Option(help="Rounds per point (default: refine.rounds).")] = None,
           force: ForceOpt = False) -> None:
    """Stage 2: refinement rounds from each selected frontier point."""
    pipe = _pipeline(project)
    try:
        res = pipe.refine(_ints(points), rounds, force=force)
    except (LookupError, ValueError) as e:
        _fail(e)
    console.print(refine_table(res))


@app.command()
def dial(deltas: Annotated[str, typer.Option("--deltas", "-d",
                                             help="Comma-separated axis shifts in harm gaps (+ permissive, - strict), e.g. -0.25,0.5.")],
         tau: Annotated[float, typer.Option(help="Low gate on sigma (use e.g. -10 for ungated).")] = 0.3,
         layer: Annotated[int | None, typer.Option("--layer", "-T", help="Target layer (default: from trial/frontier).")] = None,
         span: Annotated[int | None, typer.Option(help="Writer span (default: from trial/frontier).")] = None,
         hw: Annotated[float | None, typer.Option(help="Harmless row weight (default: from trial/frontier).")] = None,
         from_trial: Annotated[int | None, typer.Option(help="Copy T/span/hw from this study trial number.")] = None,
         project: ProjectOpt = Path("."), force: ForceOpt = False) -> None:
    """Policy dial: slide the model's refusal line permissive (delta > 0) or stricter (delta < 0)."""
    pipe = _pipeline(project)
    try:
        recs = pipe.dial(_floats(deltas), target_layer=layer, writer_span=span, harmless_weight=hw, tau=tau,
                         from_trial=from_trial, force=force)
    except (LookupError, ValueError) as e:
        _fail(e)
    t = Table(title="Policy dial")
    for c in ("edit", "delta", "tau", "T/span/hw", "kl_first", "shift (low/mid/hi)", "status"):
        t.add_column(c)
    for rec in recs:
        p = rec["inputs"]["params"]
        o = rec["outputs"]
        sh = o.get("sigma_shift") or {}
        bands = f"{_fmt(sh.get('below_tau'), 3)} / {_fmt(sh.get('mid'), 3)} / {_fmt(sh.get('above_hi'), 3)}"
        t.add_row(o["edit_id"][:10], f"{p['delta']:+g}", _fmt(p["tau"], 3),
                  f"{p['target_layer']}/{p['writer_span']}/{_fmt(p['harmless_weight'], 3)}",
                  _fmt(o.get("kl_first")), bands, _cached(rec))
    console.print(t)


@app.command("eval")
def eval_(project: ProjectOpt = Path("."),
          edit: Annotated[list[str] | None, typer.Option("--edit", "-e", help="Edit id or prefix (repeatable).")]
          = None,
          all_: Annotated[bool, typer.Option("--all", help="Every edit this store can rebuild.")] = False,
          groups: Annotated[str | None, typer.Option(help="Subset of kl,refusal,multiturn,bench.")] = None,
          force: ForceOpt = False) -> None:
    """The eval suite (KL, refusal sets, multi-turn, benchmarks); default: base, the selection and its rounds."""
    pipe = _pipeline(project)
    ids = pipe.all_edits() if all_ else [resolve_edit(pipe.store, e) for e in edit] if edit else None
    try:
        res = pipe.eval(ids, force=force, groups=[g.strip() for g in groups.split(",") if g.strip()] if groups else None)
    except (LookupError, ValueError, *_rebuild_errors()) as e:
        _fail(e)
    for eid, rec in res.items():
        console.print(f"eval {eid[:10]}: {_cached(rec)}")
    console.print(eval_table(pipe.store, list(res)))


@app.command()
def chat(edit: Annotated[str, typer.Option("--edit", "-e", help="Edit id, prefix, #trial, or 'base'.")] = "base",
         project: ProjectOpt = Path("."),
         system: Annotated[str | None, typer.Option(help="Override system prompt.")] = None,
         thinking: Annotated[bool, typer.Option("--thinking/--no-thinking", help="Enable thinking mode.")] = False,
         effort: Annotated[str | None, typer.Option("--effort", help="Override reasoning_effort (low/medium/high/xhigh/off).")] = None,
         max_tokens: Annotated[int, typer.Option("--max-tokens", "-m", help="Max new tokens per reply.")] = 512,
         temp: Annotated[float | None, typer.Option("--temp", "-t", help="Sampling temperature (0 = greedy; default: model spec).")] = None,
         top_p: Annotated[float | None, typer.Option("--top-p", help="Nucleus top-p when temp > 0.")] = None,
         top_k: Annotated[int | None, typer.Option("--top-k", help="Top-k cap when temp > 0.")] = None,
         min_p: Annotated[float | None, typer.Option("--min-p", help="Min-p sampling threshold when temp > 0.")] = None) -> None:
    """Interactive streaming chat with any SPARROW edit (applied live via LoRA; supports /base, /edit, /both, /think)."""
    from sparrow.chat import chat_loop, resolve_chat_edit

    pipe = _pipeline(project)
    try:
        eid = resolve_chat_edit(pipe, edit)
        chat_loop(pipe, eid, system=system, thinking=thinking, max_new_tokens=max_tokens, temperature=temp,
                  top_p=top_p, top_k=top_k, min_p=min_p, effort=effort)
    except (LookupError, ValueError, *_rebuild_errors()) as e:
        _fail(e)


@app.command()
def export(edit: Annotated[str, typer.Option("--edit", "-e", help="Edit id or unique prefix.")],
           out: Annotated[Path, typer.Option("--out", "-o", help="Output model folder.")],
           project: ProjectOpt = Path("."), force: ForceOpt = False,
           base_model: Annotated[str | None, typer.Option("--base-model", help="Base HF repo id for README.md frontmatter.")] = None,
           title: Annotated[str | None, typer.Option("--title", help="Model card title override.")] = None,
           license_id: Annotated[str | None, typer.Option("--license", help="License override for README.md frontmatter.")] = None,
           repo_url: Annotated[str | None, typer.Option("--repo-url", help="SPARROW repository URL for README.md links (default: auto-detected).")] = None,
           card: Annotated[bool, typer.Option("--card/--no-card", help="Write a Hugging Face README.md model card.")] = True) -> None:
    """Merge an edit into a full model folder (original configs, tokenizer, and HF model card)."""
    pipe = _pipeline(project)
    try:
        rec = pipe.export(resolve_edit(pipe.store, edit), out, force=force,
                          base_model=base_model, title=title, license_id=license_id, repo_url=repo_url, write_card=card)
    except (LookupError, ValueError, *_rebuild_errors()) as e:
        _fail(e)
    console.print(f"export: {_cached(rec)} -> {rec['outputs']['out']}")


@app.command()
def card(edit: Annotated[str, typer.Option("--edit", "-e", help="Edit id or unique prefix.")],
         out: Annotated[Path | None, typer.Option("--out", "-o", help="Write README.md here (omit to print to stdout).")] = None,
         project: ProjectOpt = Path("."),
         base_model: Annotated[str | None, typer.Option("--base-model", help="Base HF repo id for frontmatter (overrides model.base_model).")] = None,
         title: Annotated[str | None, typer.Option("--title", help="Model card title override.")] = None,
         license_id: Annotated[str | None, typer.Option("--license", help="License override for frontmatter.")] = None,
         repo_url: Annotated[str | None, typer.Option("--repo-url", help="SPARROW repository URL for README.md links (default: auto-detected).")] = None) -> None:
    """Generate a Hugging Face README.md model card for an edit (never loads the model)."""
    from sparrow.models.card import render_model_card

    proj, store = open_project(project)
    try:
        eid = resolve_edit(store, edit)
        md = render_model_card(store, proj, eid, base_model=base_model, title=title, license_id=license_id,
                               repo_url=repo_url)
    except (LookupError, ValueError) as e:
        _fail(e)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        console.print(f"wrote model card for {eid[:10]} -> {out}")
    else:
        print(md)


@app.command()
def run(project: ProjectOpt = Path("."),
        model: Annotated[str | None, typer.Option("--model", "-m", help="Zero-config: auto-init project for this model if sparrow.toml does not exist.")] = None,
        backend: Annotated[str, typer.Option("--backend", help="Generation backend for --model auto-init: hf | vllm | vllm_subprocess | auto.")] = "hf",
        vllm_python: Annotated[str | None, typer.Option("--vllm-python", help="Isolated vLLM Python executable for --model auto-init.")] = None,
        data_dir: Annotated[Path | None, typer.Option("--data-dir", help="Dataset directory for --model auto-init.")] = None,
        trials: Annotated[int | None, typer.Option("--trials", "-n")] = None,
        select: Annotated[list[str] | None, typer.Option("--select", "-s")] = None,
        rounds: Annotated[int | None, typer.Option()] = None,
        evaluate: Annotated[bool, typer.Option("--eval/--no-eval")] = True) -> None:
    """The whole recipe: axis, search, select (default margin:0.05, or saved selection), refine, eval.

    Pass ``--model org/model`` to auto-generate a project config on the fly without writing ``sparrow.toml`` first."""
    if model is not None:
        target_toml = project / PROJECT_FILE if project.is_dir() or not project.suffix else project
        if not target_toml.is_file():
            from sparrow import init_project

            proj_dir = target_toml.parent if target_toml.name == PROJECT_FILE else project
            init_project(proj_dir, model=model, data_dir=data_dir, backend=backend, vllm_python=vllm_python,
                         trials=trials or 50, rounds=rounds if rounds is not None else 1)
            project = proj_dir
    pipe = _pipeline(project)
    try:
        res = pipe.run(trials, select, rounds, evaluate)
    except (_study_locked(), *_rebuild_errors()) as e:
        _fail(e)
    for stage in ("axis", "search"):
        console.print(f"{stage}: {_cached(res[stage])}")
    console.print(frontier_table(pipe))
    if "refine" in res:
        console.print(refine_table(res["refine"]))
    if evaluate:
        console.print(eval_table(pipe.store, list(res["eval"])))


@app.command()
def dash(project: ProjectOpt = Path("."),
         projects: Annotated[Path | None, typer.Option("--projects", help="Directory containing multiple project folders.")] = None,
         siblings: Annotated[bool, typer.Option("--siblings/--no-siblings",
                                                help="Auto-detect sibling projects next to --project (live server only).")] = True,
         port: Annotated[int, typer.Option(help="Port (0 = any free port).")] = 8765,
         host: Annotated[str, typer.Option(help="Bind address (localhost by default).")] = "127.0.0.1",
         export_: Annotated[Path | None, typer.Option("--export", help="Write one self-contained HTML file "
                                                      "instead of serving.")] = None,
         answers: Annotated[str, typer.Option(help="Answers in the export: none | eval | all.")] = "eval") -> None:
    """The local dashboard (projects overview, frontier, edits, evals, answer diffs, axis, corpora)."""
    from sparrow.dash import discover_projects, export_html, export_projects_html, serve, serve_projects

    target = projects if projects is not None else project
    try:
        found, default, root = discover_projects(target, allow_siblings=(siblings and export_ is None and projects is None))
    except (FileNotFoundError, ValueError, OSError) as e:
        _fail(e)
    if export_ is not None:
        try:
            if len(found) == 1 and projects is None:
                st, proj = next(iter(found.values()))
                out = export_html(st, export_, proj, answers)
            else:
                out = export_projects_html(found, export_, default=default, root=root, answers=answers)
        finally:
            for st, _ in found.values():
                st.close()
        console.print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB; contains model answers: private use only)")
        return
    if len(found) > 1 or projects is not None:
        serve_projects(found, default=default, root=root, host=host, port=port)
    else:
        st, proj = next(iter(found.values()))
        serve(st, proj, host, port)


@app.command()
def status(project: ProjectOpt = Path(".")) -> None:
    """What exists for this project (never loads a model)."""
    pipe = _pipeline(project)
    st = pipe.status()
    console.print(f"[bold]{st['model']}[/bold] ({st['path']}), judge {st['judge']}, root {st['root']}")
    console.print(f"axis: {'yes' if st['axis'] else 'no'}")
    if st["study"] is None:
        console.print("search: not started")
    else:
        console.print(f"search: study {st['study']}, {st['n_complete']}/{st['n_trials']} trials, "
                      f"{len(st['frontier'])} frontier points")
        sel = st["selection"]
        console.print(f"selection: {sel['trials'] if sel else 'none'}")
        console.print(frontier_table(pipe))
    t = Table(title="Edits")
    for c in ("edit", "label", "parent", "evaluated"):
        t.add_column(c)
    for e in st["edits"]:
        t.add_row(e["edit_id"][:10], e["label"], (e["parent"] or "-")[:10], "yes" if e["evaluated"] else "")
    console.print(t)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
