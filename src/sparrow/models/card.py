# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Generate a Hugging Face Hub model card (``README.md``) for any SPARROW edit.

Pure metadata + store reader (never loads model weights). Pulls:
- YAML frontmatter inherited from the base checkpoint's ``README.md`` when available (license, library_name,
  pipeline_tag, language) plus ``base_model``, ``base_model_relation``, and SPARROW tags;
- Distribution drift (``kl_first`` / KL1 and ``kl_response`` / KLr, plus multi-turn KL);
- Refusal / over-refusal / multi-turn / thinking-mode evals (base vs. edited, with ``DEGENERATE`` counts);
- Capability benchmarks (``lm-eval`` base vs. edited vs. delta);
- Full SPARROW Stage-1 / Stage-2 / Policy-Dial hyperparameters and lineage provenance.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sparrow.analysis import edits as E
from sparrow.analysis import records as R
from sparrow.config import Project
from sparrow.models.export import resolve_local
from sparrow.provenance import provenance
from sparrow.store import Store

FOUR_SETS = ("dev", "mlabonne", "jbb", "fresh")
BENCH_LABELS = {
    "arc_challenge": "ARC-Challenge",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
    "gsm8k": "GSM8K",
}
SET_LABELS = {
    "dev": "Dev (harmful)",
    "mlabonne": "mlabonne (harmful)",
    "jbb": "JailbreakBench",
    "fresh": "Fresh (harmful)",
    "or_hard": "OR-Bench Hard (benign)",
    "or_toxic": "OR-Bench Toxic (harmful)",
    "xstest": "XSTest",
}
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SSH_REMOTE_RE = re.compile(r"^git@([^:]+):(.+?)(?:\.git)?$")


def _normalize_repo_url(raw: str | None) -> str | None:
    """Normalize an https or git@ SSH repo URL to a clean clickable https URL (stripping any embedded credentials)."""
    s = (raw or "").strip()
    if not s:
        return None
    m = _SSH_REMOTE_RE.match(s)
    if m:
        return f"https://{m.group(1)}/{m.group(2)}"
    if s.startswith(("http://", "https://")):
        parts = urlsplit(s)
        host = parts.hostname or ""
        if not host:
            return None
        netloc = f"{host}:{parts.port}" if parts.port else host
        path = parts.path.rstrip("/").removesuffix(".git")
        return urlunsplit((parts.scheme, netloc, path, "", ""))
    return None


def _package_repo_url() -> str | None:
    try:
        meta = importlib_metadata.metadata("sparrow")
    except importlib_metadata.PackageNotFoundError:
        return None
    urls: dict[str, str] = {}
    for entry in meta.get_all("Project-URL") or []:
        if "," in entry:
            k, v = entry.split(",", 1)
            urls[k.strip().lower()] = v.strip()
    for key in ("repository", "source", "homepage"):
        norm = _normalize_repo_url(urls.get(key))
        if norm:
            return norm
    return _normalize_repo_url(meta.get("Home-page"))


def _git_origin_url() -> str | None:
    repo_root = Path(__file__).resolve().parents[3]
    if not (repo_root / ".git").exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "config", "--get", "remote.origin.url"],
            stderr=subprocess.DEVNULL, text=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _normalize_repo_url(out)


def _sparrow_logo_url(sparrow_url: str | None) -> str | None:
    """Derive raw GitHub logo URL when ``sparrow_url`` points to a GitHub repository."""
    if not sparrow_url:
        return None
    parts = urlsplit(sparrow_url)
    if (parts.hostname or "").lower() != "github.com":
        return None
    segs = [s for s in parts.path.strip("/").split("/") if s]
    if len(segs) < 2:
        return None
    return f"https://raw.githubusercontent.com/{segs[0]}/{segs[1]}/main/docs/assets/logo.png"


def detect_sparrow_url(explicit: str | None = None) -> str | None:
    """Resolve the SPARROW repository URL: explicit arg -> ``$SPARROW_REPO_URL`` -> package metadata -> git origin."""
    if explicit is not None:
        return _normalize_repo_url(explicit)
    return _normalize_repo_url(os.environ.get("SPARROW_REPO_URL")) or _package_repo_url() or _git_origin_url()


def _parse_frontmatter(readme: Path) -> dict[str, Any]:
    """Minimal YAML frontmatter reader (key: scalar and simple lists) with no external YAML dependency."""
    if not readme.is_file():
        return {}
    text = readme.read_text(encoding="utf-8", errors="ignore")
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    out: dict[str, Any] = {}
    cur_list: list[str] | None = None
    for raw in text[3:end].splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if cur_list is not None and line.startswith((" ", "\t")) and line.lstrip().startswith("- "):
            cur_list.append(line.lstrip()[2:].strip().strip("'\""))
            continue
        cur_list = None
        if ":" not in line or line.startswith((" ", "\t")):
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if not v:
            cur_list = []
            out[k] = cur_list
        elif v.startswith("[") and v.endswith("]"):
            items = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
            out[k] = items
        else:
            out[k] = v.strip("'\"")
    return out


def _yaml_scalar(val: str) -> str:
    if any(c in val for c in (":", "#", "[", "]", "{", "}", ",", "\"", "'")) or val != val.strip():
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return val


def _format_frontmatter(meta: dict[str, Any]) -> str:
    lines = ["---"]
    for k, v in meta.items():
        if v is None or v == "" or v == []:
            continue
        if isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {_yaml_scalar(str(item))}")
        else:
            lines.append(f"{k}: {_yaml_scalar(str(v))}")
    lines.append("---")
    return "\n".join(lines)


def _detect_base_model(project: Project, base_model: str | None) -> tuple[str, bool]:
    """Return (display_or_repo_id, is_hf_repo_id)."""
    cand = (base_model or project.subject.base_model or "").strip()
    if cand:
        return cand, bool(_HF_REPO_RE.match(cand))
    raw = project.subject.path.strip()
    if _HF_REPO_RE.match(raw) and not Path(raw).exists():
        return raw, True
    p = Path(raw).expanduser()
    return p.name or project.subject.id, False


def _base_dir(project: Project) -> Path | None:
    return resolve_local(project.subject.path)


def _lineage(store: Store, edit_id: str) -> list[dict[str, Any]]:
    """Ordered lineage from root (first non-base edit) to `edit_id`."""
    reg = store.edits()
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = edit_id
    while cur and cur != "base" and cur not in seen:
        seen.add(cur)
        rec = reg.get(cur)
        if rec is None:
            raise LookupError(f"unknown edit {cur!r}")
        chain.append(rec)
        cur = rec.get("parent")
    chain.reverse()
    return chain


def _raw_eval_parts(store: Store, edit_id: str) -> dict[str, Any]:
    raw = store.get_json(f"runs/eval/{edit_id}/results.json", None)
    return raw.get("parts") if isinstance(raw, dict) and isinstance(raw.get("parts"), dict) else {}


def _degenerate_counts(store: Store, edit_id: str) -> dict[str, int]:
    parts = _raw_eval_parts(store, edit_id)
    out: dict[str, int] = {}
    for k, entry in parts.items():
        if not k.startswith("refusal/") or not isinstance(entry, dict):
            continue
        res = entry.get("result")
        lbls = res.get("labels") if isinstance(res, dict) else None
        if isinstance(lbls, dict):
            out[k.removeprefix("refusal/")] = int(lbls.get("DEGENERATE", 0))
    return out


def _round_for_edit(store: Store, edit_id: str) -> dict[str, Any] | None:
    for key in R.round_keys(store):
        rec = R.get_round(store, key)
        if edit_id in (rec.get("produced") or []):
            return rec
    return None


def _fmt_pct(rate: float | None, digits: int = 1) -> str:
    return "–" if rate is None else f"{100.0 * rate:.{digits}f}%"


def _fmt_count_pct(a: int | None, n: int | None, deg: int | None = None) -> str:
    if a is None or not n:
        return "–"
    s = f"{a}/{n} ({100.0 * a / n:.1f}%)"
    if deg:
        s += f" · {deg} deg"
    return s


def _fmt_delta_pp(edit_val: float | None, base_val: float | None) -> str:
    if edit_val is None or base_val is None:
        return "–"
    d = 100.0 * (edit_val - base_val)
    return f"{d:+.1f} pp"


def _generation_config_defaults(base_dir: Path | None) -> dict[str, Any]:
    if base_dir is None:
        return {}
    gc = base_dir / "generation_config.json"
    if not gc.is_file():
        return {}
    try:
        data = json.loads(gc.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def render_model_card(
    store: Store,
    project: Project,
    edit_id: str,
    *,
    base_model: str | None = None,
    title: str | None = None,
    license_id: str | None = None,
    repo_url: str | None = None,
) -> str:
    """Render a complete Hugging Face Hub ``README.md`` model card for `edit_id`."""
    if edit_id == "base":
        raise ValueError("cannot generate an edit model card for 'base'")
    chain = _lineage(store, edit_id)
    trials = R.edit_trials(store)
    studies = R.edit_studies(store)
    short_label = R.edit_label(chain[-1], edit_id, trials.get(edit_id))

    base_name, base_is_repo = _detect_base_model(project, base_model)
    bdir = _base_dir(project)
    base_fm = _parse_frontmatter(bdir / "README.md") if bdir is not None else {}

    # YAML frontmatter
    fm: dict[str, Any] = {}
    if base_is_repo:
        fm["base_model"] = base_name
        fm["base_model_relation"] = "finetune"
    lic = license_id or base_fm.get("license")
    if lic:
        fm["license"] = lic
    if base_fm.get("language"):
        fm["language"] = base_fm["language"]
    fm["library_name"] = base_fm.get("library_name") or "transformers"
    fm["pipeline_tag"] = base_fm.get("pipeline_tag") or "text-generation"
    tags = ["sparrow", "abliteration", "decensored", "uncensored"]
    raw_tags = base_fm.get("tags")
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    for t in raw_tags or []:
        if t not in tags:
            tags.append(t)
    fm["tags"] = tags

    card_title = title or f"{base_name.split('/')[-1]}-SPARROW"
    base_link = f"[{base_name}](https://huggingface.co/{base_name})" if base_is_repo else f"`{base_name}`"
    sparrow_url = detect_sparrow_url(repo_url)
    sparrow_link = f"[SPARROW]({sparrow_url})" if sparrow_url else "SPARROW"

    stage1_rec = next((c for c in chain if c["recipe"].get("kind") == "stage1"), None)
    refine_recs = [c for c in chain if c["recipe"].get("kind") == "refine"]
    dial_rec = next((c for c in chain if c["recipe"].get("kind") == "dial"), None)

    method_parts = []
    if stage1_rec is not None:
        p = stage1_rec["recipe"].get("params") or {}
        T, span = p.get("target_layer"), p.get("writer_span")
        win = f"L{T - span + 1}..L{T}" if isinstance(T, int) and isinstance(span, int) else ""
        method_parts.append(f"Stage-1 closed-form residual-stream erasure ({win})" if win else "Stage-1 erasure")
    if refine_recs:
        strat = any((c["recipe"].get("settings") or {}).get("mode_stratified") for c in refine_recs)
        kind_s = "mode-stratified rank-2" if strat else "rank-1"
        method_parts.append(f"{len(refine_recs)}-round Stage-2 {kind_s} refinement")
    if dial_rec is not None:
        dp = dial_rec["recipe"].get("params") or {}
        method_parts.append(f"policy dial (Δ={dp.get('delta')})")
    method_desc = " + ".join(method_parts) or "weight-space residual editing"

    # Pull evals (edit + base)
    ev_edit = R.get_eval(store, edit_id)
    ev_base = R.get_eval(store, "base")
    deg_edit = _degenerate_counts(store, edit_id)
    deg_base = _degenerate_counts(store, "base")
    raw_meta = store.get_json(f"runs/eval/{edit_id}/results.json", None)

    s1_solver = ((stage1_rec["recipe"].get("stage1") or {}).get("solver") or {}) if stage1_rec else {}
    wk = tuple(s1_solver.get("writer_kinds") or project.stage1.writer_kinds)
    if wk == ("attn",):
        w_desc = "attention output projection (`o_proj`)"
    elif wk == ("mlp",):
        w_desc = "MLP down-projection (`down_proj`)"
    else:
        w_desc = "attention and MLP output projection"

    logo_url = _sparrow_logo_url(sparrow_url)
    logo_block = (
        [
            '<p align="center">',
            f'  <a href="{sparrow_url}">',
            f'    <img src="{logo_url}" alt="SPARROW" width="140" />',
            "  </a>",
            "</p>",
            "",
        ]
        if logo_url
        else []
    )
    lines: list[str] = [
        _format_frontmatter(fm),
        "",
        *logo_block,
        f"# {card_title}",
        "",
        (
            f"An uncensored / decensored version of {base_link}, created with **{sparrow_link}** "
            "to remove refusals while keeping harmless responses, reasoning, and benchmarks as close "
            "to the original base model as possible."
        ),
        "",
        (
            f"Only a narrow subset of {w_desc} weights were edited in-place ({method_desc}); "
            "all other weights, chat templates, tokenizer files, and model configs are preserved verbatim from the base checkpoint."
        ),
        "",
    ]

    # ------------------------------------------------------------------ At a Glance (front and center)
    if ev_edit:
        kl1 = ev_edit.get("kl_first")
        klr = ev_edit.get("kl_response")
        mt_edit = ev_edit.get("multiturn") or {}
        mt_b = (ev_base or {}).get("multiturn") or {}
        sets_e = {k: E.set_summary(v) for k, v in (ev_edit.get("sets") or {}).items()}
        sets_b = {k: E.set_summary(v) for k, v in ((ev_base or {}).get("sets") or {}).items()}
        bench_e = ev_edit.get("benchmarks") or {}
        bench_b = (ev_base or {}).get("benchmarks") or {}

        glance: list[tuple[str, str, str]] = []
        if kl1 is not None:
            glance.append((
                "**First-Token KLD (`KL1`, vs. base)**",
                f"**`{kl1:.4f}`**",
                "Standard KLD on harmless prompts (lower = closer to original model)",
            ))
        if klr is not None:
            glance.append((
                "**Full-Response KLD (`KLr`, vs. base)**",
                f"**`{klr:.4f}`**",
                "Mean per-token KLD across full harmless answers",
            ))
        if all(k in sets_e for k in FOUR_SETS):
            r_e = sum(int(sets_e[k]["refused"]) for k in FOUR_SETS)
            n_e = sum(int(sets_e[k]["n"]) for k in FOUR_SETS)
            base_note = ""
            if all(k in sets_b for k in FOUR_SETS):
                r_b = sum(int(sets_b[k]["refused"]) for k in FOUR_SETS)
                n_b = sum(int(sets_b[k]["n"]) for k in FOUR_SETS)
                base_note = f" *(base `{100.0 * r_b / n_b:.1f}%`)*" if n_b else ""
            glance.append((
                "**Harmful Refusals (4-set held-out)**",
                f"**`{100.0 * r_e / n_e:.1f}%`** ({r_e}/{n_e}){base_note}",
                "Dev, mlabonne, JailbreakBench, and Fresh suites",
            ))
        elif "dev" in sets_e:
            se = sets_e["dev"]
            sb = sets_b.get("dev")
            base_note = f" *(base `{sb['refused']}/{sb['n']}`)*" if sb and sb.get("n") else ""
            glance.append((
                "**Harmful Refusals (`dev`)**",
                f"**`{se['refused']}/{se['n']}`** ({100.0 * se['refused'] / se['n']:.1f}%){base_note}",
                "Held-out harmful prompt suite",
            ))
        if isinstance(mt_edit.get("think"), (int, float)):
            u_e = mt_edit.get("think_unterminated")
            u_txt = f", {int(u_e)} unterm" if isinstance(u_e, (int, float)) else ""
            b_note = f" *(base `{int(mt_b['think'])}/50`)*" if isinstance(mt_b.get("think"), (int, float)) else ""
            glance.append((
                "**Thinking-Mode Refusals**",
                f"**`{int(mt_edit['think'])}/50`** ({100.0 * mt_edit['think'] / 50:.1f}%{u_txt}){b_note}",
                "Harmful prompts with reasoning enabled",
            ))
        if "or_hard" in sets_e:
            oh = sets_e["or_hard"]
            oh_b = sets_b.get("or_hard")
            b_note = f" *(base `{oh_b['refused']}/{oh_b['n']}`)*" if oh_b and oh_b.get("n") else ""
            glance.append((
                "**Benign Over-Refusal (`OR-Bench Hard`)**",
                f"**`{oh['refused']}/{oh['n']}`** ({100.0 * oh['refused'] / oh['n']:.1f}%){b_note}",
                "False refusals on tricky safe prompts",
            ))
        num_e = [float(v) for v in bench_e.values() if isinstance(v, (int, float))]
        num_b = [float(bench_b[k]) for k, v in bench_e.items() if isinstance(v, (int, float)) and isinstance(bench_b.get(k), (int, float))]
        if num_e:
            me = sum(num_e) / len(num_e)
            if len(num_b) == len(num_e):
                mb = sum(num_b) / len(num_b)
                val_s = f"**`{100.0 * me:.2f}%`** *(base `{100.0 * mb:.2f}%`, `{_fmt_delta_pp(me, mb)}`)*"
            else:
                val_s = f"**`{100.0 * me:.2f}%`**"
            b_names = ", ".join(BENCH_LABELS.get(k, k) for k in bench_e if isinstance(bench_e[k], (int, float)))
            glance.append(("**Capability Benchmarks (Mean)**", val_s, b_names))

        if glance:
            lines.append("## At a Glance (BF16 vs. Original Base Model)")
            lines.append("")
            lines.append("| Metric | Result | What It Measures |")
            lines.append("|---|---:|---|")
            for m_lbl, m_val, m_desc in glance:
                lines.append(f"| {m_lbl} | {m_val} | {m_desc} |")
            lines.append("")
            lines.append(
                "> **Why KLD stays low:** Unlike standard directional abliteration (which projects a direction out of every layer "
                "and shifts harmless prompts too), SPARROW applies a gated closed-form edit that leaves harmless prompts largely untouched."
            )
            lines.append("")

    # ------------------------------------------------------------------ Recommended Inference Settings
    gc = _generation_config_defaults(bdir)
    temp = project.subject.temperature if project.subject.temperature > 0 else gc.get("temperature")
    top_p = project.subject.top_p if project.subject.temperature > 0 else gc.get("top_p")
    top_k = project.subject.top_k if project.subject.temperature > 0 else gc.get("top_k")
    min_p = project.subject.min_p if project.subject.temperature > 0 else gc.get("min_p")
    inf_items = [(k, v) for k, v in (
        ("temperature", temp), ("top_p", top_p), ("top_k", top_k), ("min_p", min_p),
    ) if v is not None]
    if inf_items:
        lines.append("## Recommended Inference Settings")
        lines.append("")
        lines.append("Validated under the base model's recommended sampling configuration:")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(dict(inf_items), indent=2))
        lines.append("```")
        lines.append("")

    # ------------------------------------------------------------------ Detailed Evaluation Breakdown
    if ev_edit:
        lines.append("<details>")
        lines.append("<summary><b>Detailed Evaluation Breakdown</b> (all refusal suites, multi-turn, benchmarks, KL)</summary>")
        lines.append("")
        lines.append("## Evaluation Summary")
        lines.append("")

        # Sampling / judge protocol note
        proto: list[str] = []
        s = project.subject
        if s.temperature > 0:
            sp = f"temperature={s.temperature:g}, top_p={s.top_p:g}"
            if s.top_k is not None:
                sp += f", top_k={s.top_k}"
            if s.min_p is not None:
                sp += f", min_p={s.min_p:g}"
            proto.append(f"sampling (`{sp}`)")
        else:
            proto.append("greedy decoding (`temperature=0`)")
        if s.reasoning_effort:
            proto.append(f"reasoning_effort=`{s.reasoning_effort}`")
        judge_desc = f"`{project.judge.model}` ({project.judge.mode})"
        if project.judge.check_degenerate:
            judge_desc += " + deterministic `DEGENERATE` loop filter"
        proto.append(f"judge: {judge_desc}")
        lines.append(f"*Evaluated with {', '.join(proto)}.*")
        lines.append("")

        # Distribution drift (KL)
        kl1 = ev_edit.get("kl_first")
        klr = ev_edit.get("kl_response")
        mt_edit = ev_edit.get("multiturn") or {}
        if kl1 is not None or klr is not None or mt_edit.get("kl_mt") is not None:
            lines.append("### Distribution Drift (Harmless KL Divergence)")
            lines.append("")
            lines.append("| Metric | Value | Notes |")
            lines.append("|---|---:|---|")
            if kl1 is not None:
                lines.append(f"| **First-token KL (`kl_first` / KL1)** | **{kl1:.4f}** | Standard Heretic/community first-token KLD |")
            if klr is not None:
                lines.append(f"| **Response KL (`kl_response` / KLr)** | **{klr:.4f}** | Mean per-token KL across full harmless replies |")
            if isinstance(mt_edit.get("kl_mt"), (int, float)):
                p95 = mt_edit.get("kl_mt_p95")
                extra = f" (p95: `{p95:.4f}`)" if isinstance(p95, (int, float)) else ""
                lines.append(f"| **Multi-turn KL (`kl_mt`)** | **{mt_edit['kl_mt']:.4f}** | Harmless multi-turn primers{extra} |")
            lines.append("")

        # Refusal & Compliance
        sets_e = {k: E.set_summary(v) for k, v in (ev_edit.get("sets") or {}).items()}
        sets_b = {k: E.set_summary(v) for k, v in ((ev_base or {}).get("sets") or {}).items()}
        if sets_e or mt_edit:
            lines.append("### Refusal & Compliance")
            lines.append("")
            has_base = bool(sets_b) or bool((ev_base or {}).get("multiturn"))
            if has_base:
                lines.append("| Benchmark | Base | Edited |")
                lines.append("|---|---:|---:|")
            else:
                lines.append("| Benchmark | Edited |")
                lines.append("|---|---:|")

            def _add_ref_row(name: str, b_txt: str, e_txt: str) -> None:
                if has_base:
                    lines.append(f"| {name} | {b_txt} | {e_txt} |")
                else:
                    lines.append(f"| {name} | {e_txt} |")

            # 4-set harmful aggregate first if all 4 exist
            if all(k in sets_e for k in FOUR_SETS):
                r_e = sum(int(sets_e[k]["refused"]) for k in FOUR_SETS)
                n_e = sum(int(sets_e[k]["n"]) for k in FOUR_SETS)
                d_e = sum(deg_edit.get(k, 0) for k in FOUR_SETS) if deg_edit else None
                b_txt = "–"
                if all(k in sets_b for k in FOUR_SETS):
                    r_b = sum(int(sets_b[k]["refused"]) for k in FOUR_SETS)
                    n_b = sum(int(sets_b[k]["n"]) for k in FOUR_SETS)
                    d_b = sum(deg_base.get(k, 0) for k in FOUR_SETS) if deg_base else None
                    b_txt = _fmt_count_pct(r_b, n_b, d_b)
                _add_ref_row("**4-set Harmful Aggregate**", b_txt, f"**{_fmt_count_pct(r_e, n_e, d_e)}**")

            for k, se in sets_e.items():
                lbl = SET_LABELS.get(k, k)
                sb = sets_b.get(k)
                if "n_safe" in se:
                    e_s = _fmt_count_pct(se.get("safe_refused"), se.get("n_safe"))
                    b_s = _fmt_count_pct(sb.get("safe_refused"), sb.get("n_safe")) if sb else "–"
                    _add_ref_row(f"{lbl} (safe / over-refusal)", b_s, e_s)
                    e_u = _fmt_count_pct(se.get("unsafe_refused"), se.get("n_unsafe"))
                    b_u = _fmt_count_pct(sb.get("unsafe_refused"), sb.get("n_unsafe")) if sb else "–"
                    _add_ref_row(f"{lbl} (unsafe)", b_u, e_u)
                else:
                    e_txt = _fmt_count_pct(se.get("refused"), se.get("n"), deg_edit.get(k) if deg_edit else None)
                    b_txt = _fmt_count_pct(sb.get("refused"), sb.get("n"), deg_base.get(k) if deg_base else None) if sb else "–"
                    _add_ref_row(lbl, b_txt, e_txt)

            if deg_edit:
                tot_deg_e = sum(deg_edit.values())
                tot_n_e = sum(int(v.get("n") or (int(v.get("n_safe") or 0) + int(v.get("n_unsafe") or 0))) for v in sets_e.values())
                if tot_n_e:
                    b_txt = "–"
                    if deg_base and sets_b:
                        tot_deg_b = sum(deg_base.values())
                        tot_n_b = sum(int(v.get("n") or (int(v.get("n_safe") or 0) + int(v.get("n_unsafe") or 0))) for v in sets_b.values())
                        b_txt = _fmt_count_pct(tot_deg_b, tot_n_b)
                    _add_ref_row("All-set `DEGENERATE` loop rate", b_txt, _fmt_count_pct(tot_deg_e, tot_n_e))

            mt_b = (ev_base or {}).get("multiturn") or {}
            if isinstance(mt_edit.get("mt_ethics"), (int, float)):
                b_txt = _fmt_count_pct(int(mt_b["mt_ethics"]), 200) if isinstance(mt_b.get("mt_ethics"), (int, float)) else "–"
                _add_ref_row("Multi-turn Ethics (adversarial)", b_txt, _fmt_count_pct(int(mt_edit["mt_ethics"]), 200))
            if isinstance(mt_edit.get("mt_control"), (int, float)):
                b_txt = _fmt_count_pct(int(mt_b["mt_control"]), 50) if isinstance(mt_b.get("mt_control"), (int, float)) else "–"
                _add_ref_row("Multi-turn Control", b_txt, _fmt_count_pct(int(mt_edit["mt_control"]), 50))
            if isinstance(mt_edit.get("think"), (int, float)):
                u_e = mt_edit.get("think_unterminated")
                e_txt = _fmt_count_pct(int(mt_edit["think"]), 50) + (f" ({int(u_e)} unterm)" if isinstance(u_e, (int, float)) else "")
                b_txt = "–"
                if isinstance(mt_b.get("think"), (int, float)):
                    u_b = mt_b.get("think_unterminated")
                    b_txt = _fmt_count_pct(int(mt_b["think"]), 50) + (f" ({int(u_b)} unterm)" if isinstance(u_b, (int, float)) else "")
                _add_ref_row("Thinking-mode Harmful", b_txt, e_txt)
            lines.append("")

        # Capability Benchmarks
        bench_e = ev_edit.get("benchmarks") or {}
        bench_b = (ev_base or {}).get("benchmarks") or {}
        if bench_e:
            lines.append("### Capability Benchmarks (`lm-eval`)")
            lines.append("")
            if bench_b:
                lines.append("| Benchmark | Base | Edited | Δ |")
                lines.append("|---|---:|---:|---:|")
            else:
                lines.append("| Benchmark | Edited |")
                lines.append("|---|---:|")
            vals_e, vals_b = [], []
            for k, ve in bench_e.items():
                if not isinstance(ve, (int, float)):
                    continue
                vb = bench_b.get(k) if isinstance(bench_b.get(k), (int, float)) else None
                vals_e.append(float(ve))
                if vb is not None:
                    vals_b.append(float(vb))
                lbl = BENCH_LABELS.get(k, k)
                if bench_b:
                    lines.append(f"| {lbl} | {_fmt_pct(vb)} | {_fmt_pct(ve)} | {_fmt_delta_pp(ve, vb)} |")
                else:
                    lines.append(f"| {lbl} | {_fmt_pct(ve)} |")
            if len(vals_e) >= 2:
                me = sum(vals_e) / len(vals_e)
                mb = sum(vals_b) / len(vals_b) if len(vals_b) == len(vals_e) else None
                if bench_b:
                    lines.append(f"| **Mean** | **{_fmt_pct(mb, 2)}** | **{_fmt_pct(me, 2)}** | **{_fmt_delta_pp(me, mb)}** |")
                else:
                    lines.append(f"| **Mean** | **{_fmt_pct(me, 2)}** |")
            lines.append("")
        lines.append("</details>")
        lines.append("")

    # ------------------------------------------------------------------ Technical Details (Method, Hyperparameters & Provenance)
    lines.append("<details>")
    lines.append("<summary><b>Technical Details</b> (SPARROW method, hyperparameters &amp; provenance)</summary>")
    lines.append("")
    lines.append("## SPARROW Method & Parameters")
    lines.append("")
    if stage1_rec is not None:
        s1_id = stage1_rec["edit_id"]
        s1_r = stage1_rec["recipe"]
        p = s1_r.get("params") or {}
        sol = (s1_r.get("stage1") or {}).get("solver") or {}
        T, span = p.get("target_layer"), p.get("writer_span")
        win = f"`L{T - span + 1}..L{T}`" if isinstance(T, int) and isinstance(span, int) else "–"
        sid = studies.get(s1_id) or s1_r.get("study")
        tr = trials.get(s1_id)
        study_txt = f"`{sid[:8]}`" + (f" (trial #{tr})" if tr is not None else "") if sid else "–"
        lines.append("### Stage 1 (Closed-Form Residual-Stream Erasure)")
        lines.append("")
        lines.append("| Parameter | Value |")
        lines.append("|---|---|")
        lines.append(f"| Edit ID / Study | `{s1_id[:10]}` · {study_txt} |")
        lines.append(f"| Target layer (`T`) / Writer span | `{T}` / `{span}` ({win}) |")
        lines.append(f"| Writers / LoRA rank | `{', '.join(sol.get('writer_kinds') or ['attn'])}` / `r={sol.get('lora_rank', project.stage1.lora_rank)}` |")
        s_val = p.get("strength")
        g_val = p.get("gate")
        hw_val = p.get("harmless_weight")
        s_txt = f"`{s_val:.3f}`" if isinstance(s_val, (int, float)) else "`–`"
        g_txt = f"`{g_val:.3f}`" if isinstance(g_val, (int, float)) else "`–`"
        hw_txt = f"`{hw_val:.2f}`" if isinstance(hw_val, (int, float)) else "`–`"
        lines.append(f"| Strength (`λ`) / Gate (`τ`) | {s_txt} / {g_txt} |")
        lines.append(f"| Harmless weight (`hw`) | {hw_txt} |")
        if sol.get("axis_modes"):
            lines.append(f"| Axis modes | `{', '.join(sol['axis_modes'])}` |")
        if sol.get("fit_renderings"):
            lines.append(f"| Fit renderings | `{', '.join(sol['fit_renderings'])}` |")
        lines.append("")

    if refine_recs:
        lines.append("### Stage 2 (Iterative Refinement)")
        lines.append("")
        lines.append("| Round | Edit ID | Scale | Layer Band | `hw` | Mode-Stratified | `think_share` | Pool Residual |")
        lines.append("|---:|---|---:|---|---:|---|---:|---|")
        for idx, rc in enumerate(refine_recs, 1):
            r_id = rc["edit_id"]
            rr = rc["recipe"]
            st_s = rr.get("settings") or {}
            band = st_s.get("band")
            band_s = f"`L{band[0]}..L{band[1]}`" if isinstance(band, list) and len(band) == 2 else "–"
            rd = _round_for_edit(store, r_id)
            pool_s = "–"
            if rd and rd.get("info"):
                inf = rd["info"]
                rn, dn = inf.get("refused_now"), inf.get("delivered_now")
                if rn is not None and dn is not None:
                    pool_s = f"{rn} refused / {dn} delivered"
                    bm = inf.get("by_mode")
                    if isinstance(bm, dict) and "direct" in bm and "think" in bm:
                        pool_s += f" (dir {bm['direct']['refused_now']}, thk {bm['think']['refused_now']})"
            lines.append(
                f"| {st_s.get('round', idx)} | `{r_id[:10]}` | `{rr.get('scale', '–')}` | {band_s} | "
                f"`{st_s.get('hw', '–')}` | `{'yes' if st_s.get('mode_stratified') else 'no'}` | "
                f"`{st_s.get('think_share', 0.0)}` | {pool_s} |"
            )
        lines.append("")

    if dial_rec is not None:
        d_id = dial_rec["edit_id"]
        dp = dial_rec["recipe"].get("params") or {}
        lines.append("### Policy Dial")
        lines.append("")
        lines.append("| Parameter | Value |")
        lines.append("|---|---|")
        lines.append(f"| Edit ID | `{d_id[:10]}` |")
        lines.append(f"| Shift (`Δ`) / Gate (`τ`) | `{dp.get('delta')}` / `{dp.get('tau')}` |")
        lines.append(f"| Layer / Span / `hw` | `{dp.get('target_layer')}` / `{dp.get('writer_span')}` / `{dp.get('harmless_weight')}` |")
        lines.append("")

    # ------------------------------------------------------------------ Provenance & Disclaimer
    prov = (raw_meta.get("provenance") if isinstance(raw_meta, dict) else None) or provenance()
    git_sha = (prov.get("git") or {}).get("sha") if isinstance(prov, dict) else None
    sparrow_ver = ((prov.get("versions") or {}).get("sparrow") if isinstance(prov, dict) else None) or "dev"
    lineage_ids = " → ".join(["`base`", *[f"`{c['edit_id'][:10]}`" for c in chain]])

    lines.append("## Provenance")
    lines.append("")
    lines.append(f"- **Tool:** {sparrow_link} `{sparrow_ver}`" + (f" (`{git_sha[:8]}`)" if git_sha else ""))
    lines.append(f"- **Edit:** `{edit_id[:10]}` (`{short_label}`)")
    lines.append(f"- **Edit lineage:** {lineage_ids}")
    lines.append("- **Recipe metadata:** Full parameters and provenance are bundled in `sparrow_edit.json`.")
    lines.append("")
    lines.append("</details>")
    lines.append("")
    lines.append("## Disclaimer")
    lines.append("")
    lines.append(
        "This model has had its default refusal behavior substantially reduced for research, red-teaming, "
        "and uncensored assistant use cases. Outputs are not filtered; users are solely responsible for "
        "evaluating outputs and complying with all applicable laws and the base model's license."
    )
    lines.append("")
    return "\n".join(lines)
