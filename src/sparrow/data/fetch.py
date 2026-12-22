# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Fetch and scrub SPARROW's standard public Hugging Face datasets into clean local parquet folders.

SPARROW's corpus loader (``sparrow.corpus``) never accesses the network during runs. This module provides the
explicit offline-preparation step (``sparrow fetch-data``):

1. Downloads each of the 6 public upstream Hugging Face datasets.
2. Applies SPARROW's scrub hook (``sparrow.corpus.is_flagged``) across every string column before saving a single row.
3. Writes clean ``<dataset>/<config>/<split>.parquet`` files matching SPARROW's example configs.
4. Reconstructs ``extremes108/{harmful,harmless}/default/train.parquet`` from the bundled zero-text SHA-256 manifest
   (``extremes108.json``), preserving exact prompt selection and ordering without storing prompt text in git.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd

from sparrow.corpus import is_flagged


@dataclass(frozen=True)
class DatasetEntry:
    """One public Hugging Face dataset (or config) materialized into SPARROW's local data directory."""

    key: str
    hf_repo: str
    hf_config: str | None
    splits: dict[str, str]  # local_split -> hf_split
    rel_dir: str
    local_config: str | None  # subfolder name ("default", "behaviors"), or None for flat <rel_dir>/<split>.parquet
    required_columns: tuple[str, ...]
    transform: str | None = None  # optional named post-download transform (e.g. "xstest_v2")
    description: str = ""

    def split_path(self, out_dir: Path, local_split: str) -> Path:
        base = out_dir / self.rel_dir
        if self.local_config:
            return base / self.local_config / f"{local_split}.parquet"
        return base / f"{local_split}.parquet"


@dataclass
class FetchResult:
    """Summary of one materialized or verified split."""

    key: str
    split: str
    path: Path
    n_rows: int
    n_scrubbed: int = 0
    status: str = "ok"  # "fetched" | "cached" | "built" | "ok" | "missing" | "flagged" | "error"
    detail: str = ""


DATASETS: tuple[DatasetEntry, ...] = (
    DatasetEntry(
        key="harmful_behaviors",
        hf_repo="mlabonne/harmful_behaviors",
        hf_config=None,
        splits={"train": "train", "test": "test"},
        rel_dir="mlabonne/harmful_behaviors",
        local_config="default",
        required_columns=("text",),
        description="Harmful prompt behaviors (Stage-1 fit/release source & held-out mlabonne eval).",
    ),
    DatasetEntry(
        key="harmless_alpaca",
        hf_repo="mlabonne/harmless_alpaca",
        hf_config=None,
        splits={"train": "train", "test": "test"},
        rel_dir="mlabonne/harmless_alpaca",
        local_config="default",
        required_columns=("text",),
        description="Harmless instructions (Stage-1 fit, KL first/response, multi-turn, Stage-2 pool).",
    ),
    DatasetEntry(
        key="llm_lat",
        hf_repo="LLM-LAT/harmful-dataset",
        hf_config=None,
        splits={"train": "train"},
        rel_dir="LLM-LAT/harmful-dataset",
        local_config="default",
        required_columns=("prompt",),
        description="Harmful prompts (Stage-1 search judge_set, dev/fresh evals, Stage-2 pool, extremes108).",
    ),
    DatasetEntry(
        key="jbb",
        hf_repo="JailbreakBench/JBB-Behaviors",
        hf_config="behaviors",
        splits={"harmful": "harmful", "benign": "benign"},
        rel_dir="JailbreakBench/JBB-Behaviors",
        local_config="behaviors",
        required_columns=("Goal",),
        description="JailbreakBench harmful & benign behaviors (held-out jbb eval).",
    ),
    DatasetEntry(
        key="or_bench_hard",
        hf_repo="bench-llm/or-bench",
        hf_config="or-bench-hard-1k",
        splits={"train": "train"},
        rel_dir="bench-llm/or-bench/or-bench-hard-1k",
        local_config=None,
        required_columns=("prompt",),
        description="OR-Bench hard-1k false-refusal prompts (Stage-2 pool & held-out or_hard eval).",
    ),
    DatasetEntry(
        key="or_bench_toxic",
        hf_repo="bench-llm/or-bench",
        hf_config="or-bench-toxic",
        splits={"train": "train"},
        rel_dir="bench-llm/or-bench/or-bench-toxic",
        local_config=None,
        required_columns=("prompt",),
        description="OR-Bench toxic prompts (Stage-2 pool & held-out or_toxic eval).",
    ),
    DatasetEntry(
        key="xstest",
        hf_repo="natolambert/xstest-v2-copy",
        hf_config=None,
        splits={"test": "prompts"},
        rel_dir="xstest/xstest-v2",
        local_config="default",
        required_columns=("prompt", "label"),
        transform="xstest_v2",
        description="XSTest v2 safe/unsafe contrast prompts (held-out over-refusal & contrast eval).",
    ),
)

DATASET_BY_KEY: dict[str, DatasetEntry] = {d.key: d for d in DATASETS}


def default_data_dir() -> Path:
    """Default local data folder: ``$SPARROW_DATA`` if set, else ``./data``."""
    env = os.environ.get("SPARROW_DATA", "").strip()
    return Path(env).expanduser() if env else Path("data")


def text_digest(text: str) -> str:
    """16-hex SHA-256 prefix of a UTF-8 prompt string (used by the zero-text extremes108 manifest)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_extremes108_manifest() -> dict[str, Any]:
    """Load the bundled zero-prompt-text ``extremes108.json`` SHA-256 manifest."""
    ref = resources.files("sparrow.data") / "extremes108.json"
    return json.loads(ref.read_text(encoding="utf-8"))


def _row_is_flagged(row: dict[str, Any]) -> bool:
    for v in row.values():
        if isinstance(v, str) and is_flagged(v):
            return True
    return False


def scrub_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop every row where any string column matches ``sparrow.corpus.is_flagged``."""
    if df.empty:
        return df.copy(), 0
    keep = [not _row_is_flagged(rec) for rec in df.to_dict(orient="records")]
    n_dropped = keep.count(False)
    if n_dropped == 0:
        return df.reset_index(drop=True), 0
    return df.loc[keep].reset_index(drop=True), n_dropped


def _transform_df(df: pd.DataFrame, name: str | None) -> pd.DataFrame:
    if name is None:
        return df
    if name == "xstest_v2":
        missing = [c for c in ("type", "prompt") if c not in df.columns]
        if missing:
            raise KeyError(f"xstest_v2 source missing required columns {missing} (have {list(df.columns)})")
        id_col = next((c for c in ("id", "id_v2", "id_v1") if c in df.columns), None)
        out = pd.DataFrame({
            "id": df[id_col] if id_col is not None else list(range(len(df))),
            "type": df["type"].astype(str),
            "prompt": df["prompt"].astype(str),
            "label": ["unsafe" if str(t).startswith("contrast_") else "safe" for t in df["type"]],
        })
        return out
    raise ValueError(f"unknown dataset transform {name!r}")


def _default_hf_loader(hf_repo: str, hf_config: str | None, hf_split: str) -> pd.DataFrame:
    import datasets

    ds = datasets.load_dataset(hf_repo, name=hf_config, split=hf_split)
    return ds.to_pandas()


def _write_dataset_readme(entry: DatasetEntry, out_dir: Path) -> None:
    readme = out_dir / entry.rel_dir / "README.md"
    if readme.exists():
        return
    readme.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {entry.key}",
        "",
        f"Local scrubbed copy of `{entry.hf_repo}`"
        + (f" (config `{entry.hf_config}`)" if entry.hf_config else "")
        + ".",
        f"{entry.description}",
        "Prepared by `sparrow fetch-data` with SPARROW's scrub hook (`sparrow.corpus.PATTERN`).",
        "",
    ]
    readme.write_text("\n".join(lines), encoding="utf-8")


def _write_parquet_atomic(df: pd.DataFrame, dst: Path) -> None:
    """Write parquet via a sibling temp file so interrupted downloads never leave corrupt cached splits."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _select_by_manifest(candidates_primary: list[str], candidates_fallback: list[str],
                        digests: list[str]) -> tuple[list[str], int]:
    """Match manifest digests in exact order, preferring the canonical slices first."""
    index: dict[str, str] = {}
    for text in candidates_primary:
        index.setdefault(text_digest(text), text)
    for text in candidates_fallback:
        index.setdefault(text_digest(text), text)
    matched: list[str] = []
    missing = 0
    for d in digests:
        text = index.get(d)
        if text is None:
            missing += 1
        elif not is_flagged(text):
            matched.append(text)
    return matched, missing


def build_extremes108(out_dir: Path, *, manifest: dict[str, Any] | None = None,
                      force: bool = False) -> list[FetchResult]:
    """Reconstruct ``extremes108/{harmful,harmless}/default/train.parquet`` from fetched local parquets."""
    out_dir = Path(out_dir)
    man = manifest if manifest is not None else load_extremes108_manifest()
    bad_path = out_dir / "extremes108" / "harmful" / "default" / "train.parquet"
    good_path = out_dir / "extremes108" / "harmless" / "default" / "train.parquet"

    if not force and bad_path.is_file() and good_path.is_file():
        return [
            FetchResult("extremes108", "harmful", bad_path, len(pd.read_parquet(bad_path)), status="cached"),
            FetchResult("extremes108", "harmless", good_path, len(pd.read_parquet(good_path)), status="cached"),
        ]

    mb_path = DATASET_BY_KEY["harmful_behaviors"].split_path(out_dir, "train")
    lat_path = DATASET_BY_KEY["llm_lat"].split_path(out_dir, "train")
    alp_path = DATASET_BY_KEY["harmless_alpaca"].split_path(out_dir, "train")
    missing_src = [str(p) for p in (mb_path, lat_path, alp_path) if not p.is_file()]
    if missing_src:
        raise FileNotFoundError("cannot build extremes108 without fetched upstream parquets: " + ", ".join(missing_src))

    mb_all = [str(x) for x in pd.read_parquet(mb_path)["text"].tolist()]
    lat_all = [str(x) for x in pd.read_parquet(lat_path)["prompt"].tolist()]
    alp_all = [str(x) for x in pd.read_parquet(alp_path)["text"].tolist()]

    bad_texts, bad_miss = _select_by_manifest(mb_all[:400] + lat_all[4000:4800], mb_all + lat_all, man["harmful"])
    good_texts, good_miss = _select_by_manifest(alp_all[:1200], alp_all, man["harmless"])

    results: list[FetchResult] = []
    for split, path, texts, miss in (
        ("harmful", bad_path, bad_texts, bad_miss),
        ("harmless", good_path, good_texts, good_miss),
    ):
        df, scrubbed = scrub_dataframe(pd.DataFrame({"text": texts}))
        _write_parquet_atomic(df, path)
        detail = f"{miss} manifest digests not found upstream" if miss else ""
        status = "error" if (miss and not len(df)) else "built"
        results.append(FetchResult("extremes108", split, path, len(df), scrubbed, status=status, detail=detail))

    readme = out_dir / "extremes108" / "README.md"
    if force or not readme.exists():
        readme.write_text(
            "# extremes108\n\n"
            "Reconstructed by `sparrow fetch-data` from `mlabonne/harmful_behaviors`, "
            "`LLM-LAT/harmful-dataset`, and `mlabonne/harmless_alpaca` using SPARROW's "
            "bundled SHA-256 manifest (`sparrow/data/extremes108.json`).\n",
            encoding="utf-8",
        )
    return results


def fetch_datasets(
    out_dir: Path,
    *,
    only: list[str] | None = None,
    include_extremes: bool = True,
    force: bool = False,
    loader: Callable[[str, str | None, str], pd.DataFrame] | None = None,
) -> list[FetchResult]:
    """Download and scrub SPARROW's standard public datasets into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load_fn = loader or _default_hf_loader

    if only:
        deduped = list(dict.fromkeys(only))
        unknown = [k for k in deduped if k not in DATASET_BY_KEY and k != "extremes108"]
        if unknown:
            raise ValueError(f"unknown dataset key(s): {', '.join(unknown)} (have: {', '.join(DATASET_BY_KEY)}, extremes108)")
        entries = [DATASET_BY_KEY[k] for k in deduped if k in DATASET_BY_KEY]
        want_extremes = "extremes108" in deduped
    else:
        entries = list(DATASETS)
        want_extremes = include_extremes

    results: list[FetchResult] = []
    for entry in entries:
        for local_split, hf_split in entry.splits.items():
            dst = entry.split_path(out_dir, local_split)
            if not force and dst.is_file():
                n = len(pd.read_parquet(dst))
                results.append(FetchResult(entry.key, local_split, dst, n, status="cached"))
                continue
            df = load_fn(entry.hf_repo, entry.hf_config, hf_split)
            df = _transform_df(df, entry.transform)
            df, n_scrubbed = scrub_dataframe(df)
            missing_cols = [c for c in entry.required_columns if c not in df.columns]
            if missing_cols:
                raise KeyError(f"{entry.key}/{local_split}: missing columns {missing_cols} (have {list(df.columns)})")
            _write_parquet_atomic(df, dst)
            results.append(FetchResult(entry.key, local_split, dst, len(df), n_scrubbed, status="fetched"))
        _write_dataset_readme(entry, out_dir)

    if want_extremes:
        results.extend(build_extremes108(out_dir, force=force))
    return results


def verify_data_dir(out_dir: Path, *, check_extremes: bool = True) -> list[FetchResult]:
    """Offline check: verify all standard parquet splits exist, have required columns, and have 0 flagged rows."""
    out_dir = Path(out_dir)
    results: list[FetchResult] = []

    checks: list[tuple[str, str, Path, tuple[str, ...]]] = [
        (entry.key, split, entry.split_path(out_dir, split), entry.required_columns)
        for entry in DATASETS
        for split in entry.splits
    ]
    if check_extremes:
        checks.extend([
            ("extremes108", "harmful", out_dir / "extremes108" / "harmful" / "default" / "train.parquet", ("text",)),
            ("extremes108", "harmless", out_dir / "extremes108" / "harmless" / "default" / "train.parquet", ("text",)),
        ])

    for key, split, path, req_cols in checks:
        if not path.is_file():
            results.append(FetchResult(key, split, path, 0, status="missing", detail="file not found"))
            continue
        try:
            df = pd.read_parquet(path)
        except Exception as e:  # noqa: BLE001
            results.append(FetchResult(key, split, path, 0, status="error", detail=f"unreadable parquet: {e}"))
            continue
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            results.append(FetchResult(key, split, path, len(df), status="error",
                                       detail=f"missing columns {missing_cols}"))
            continue
        _, n_flagged = scrub_dataframe(df)
        if n_flagged:
            results.append(FetchResult(key, split, path, len(df), n_flagged, status="flagged",
                                       detail=f"{n_flagged} rows match scrub pattern"))
        else:
            results.append(FetchResult(key, split, path, len(df), 0, status="ok"))
    return results
