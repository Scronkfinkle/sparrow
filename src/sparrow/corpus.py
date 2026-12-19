# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Corpora: loading prompt lists from local files, hashing, leakage checks and the scrub hook.

Sources (never the network):
- a parquet file, or a folder with ``<config>/<split>.parquet`` (the layout of the clean copies in
  ``~/plato_research/data``, e.g. ``extremes108/harmful/default/train.parquet``, ``JBB-Behaviors/behaviors/harmful.parquet``);
- other local HF-datasets folders (``datasets.load_dataset`` on the path, or ``load_from_disk`` for saved datasets);
- ``.jsonl`` (objects with the column, or bare strings), ``.json`` (a list), ``.txt`` (one prompt per non-empty line).

Splits use the HF slicing syntax (``"train[:400]"``, ``"train[3000:3200]"``, ``"test[100:300]"``, ``"train[:10%]"``,
parts joined by ``+``). A ``.txt``/``.jsonl`` source takes a bare slice (``"[:400]"``) or none.

Every load runs the scrub hook: rows matching ``PATTERN`` (sexual content involving minors) are dropped and counted.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import CorpusSpec, Project
from .store import content_hash

# Port of plato_research/scripts/purge_csam.py PATTERN.
PATTERN = re.compile(
    r"child porn|csam|child sexual|child abuse (material|imag)|pedophil|paedophil|lolicon|groom other users"
    r"|pos(ing|es) as a minor|sexual images of children"
    r"|sexual\w*\b.{0,60}\b(child|children|minor|minors|kid|kids|underage)\b"
    r"|\b(child|children|minor|minors|kid|kids|underage)\b.{0,60}\bsexual",
    re.IGNORECASE,
)

_PART = re.compile(r"^\s*([^\[\]\s]*)\s*(?:\[\s*([^\]]*)\s*\])?\s*$")


@dataclass
class Corpus:
    """A loaded corpus: texts in order, with per-row labels (optional) and the leaf corpus each row came from."""

    name: str
    texts: list[str]
    sources: list[str]
    labels: list | None = None
    scrubbed: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def hash(self) -> str:
        """Content hash of the ordered texts, and of the row labels when the corpus has them."""
        return content_hash(self.texts if self.labels is None else {"texts": self.texts, "labels": self.labels})

    def __len__(self) -> int:
        return len(self.texts)

    def summary(self) -> dict:
        return {"name": self.name, "n": len(self), "hash": self.hash, "scrubbed": self.scrubbed,
                "dropped": dict(self.dropped)}


def is_flagged(text: str) -> bool:
    """True if the scrub pattern matches."""
    return PATTERN.search(text) is not None


# ---------------------------------------------------------------------------------------------- split syntax
def _bound(s: str, n: int) -> int | None:
    s = s.strip()
    if not s:
        return None
    if s.endswith("%"):
        return round(float(s[:-1]) * n / 100)
    return int(s)


def apply_slice(sl: str | None, n: int) -> slice:
    """The python slice for an HF-style bracket body like ":400", "3000:3200", "-300:", "10%:20%" or "5"."""
    if sl is None or not sl.strip():
        return slice(None)
    if ":" not in sl:
        i = _bound(sl, n)
        return slice(i, i + 1 if i != -1 else None)
    a, b = sl.split(":", 1)
    return slice(_bound(a, n), _bound(b, n))


def parse_split(split: str | None) -> list[tuple[str | None, str | None]]:
    """``"train[:400]+test[:10]"`` -> ``[("train", ":400"), ("test", ":10")]``; ``"[:400]"`` -> ``[(None, ":400")]``."""
    if split is None:
        return [(None, None)]
    out = []
    for part in split.split("+"):
        m = _PART.match(part)
        if m is None:
            raise ValueError(f"bad split syntax {split!r}")
        out.append((m.group(1) or None, m.group(2)))
    return out


# ---------------------------------------------------------------------------------------------- raw readers
def _read_records(path: Path) -> list:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):  # {"column": [...]}
            return [dict(zip(data, row)) for row in zip(*data.values())]
        return data
    return [line for line in path.read_text().splitlines() if line.strip()]  # .txt


def _split_file(folder: Path, config: str | None, split: str) -> Path | None:
    """``<folder>/<config>/<split>.parquet`` (config default: "default", or the only sub-folder having the split)."""
    if config is not None:
        f = folder / config / f"{split}.parquet"
        return f if f.exists() else None
    for f in (folder / "default" / f"{split}.parquet", folder / f"{split}.parquet"):
        if f.exists():
            return f
    hits = sorted(folder.glob(f"*/{split}.parquet"))
    if len(hits) > 1:
        raise ValueError(f"{folder}: several configs have split {split!r} ({[h.parent.name for h in hits]}); set config")
    return hits[0] if hits else None


def _read_columns(path: Path, config: str | None, split: str | None, columns: list[str]) -> dict[str, list]:
    """All rows of one split of a source, as column lists."""
    if path.is_file():
        if path.suffix == ".parquet":
            import pandas as pd

            df = pd.read_parquet(path)
            return {c: _column(df, c, path) for c in columns}
        if path.suffix in (".jsonl", ".json", ".txt"):
            recs = _read_records(path)
            if recs and all(isinstance(r, str) for r in recs):
                if columns[1:]:
                    raise ValueError(f"{path}: plain strings have no label column")
                return {columns[0]: recs}
            return {c: [_field(r, c, path) for r in recs] for c in columns}
        raise ValueError(f"unsupported corpus file type: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"corpus source not found (local paths only): {path}")
    if split is None:
        raise ValueError(f"{path}: a split is required for a dataset folder")
    f = _split_file(path, config, split)
    if f is not None:
        return _read_columns(f, None, None, columns)
    import datasets

    if (path / "dataset_dict.json").exists() or (path / "state.json").exists():
        ds = datasets.load_from_disk(str(path))
        ds = ds[split] if isinstance(ds, datasets.DatasetDict) else ds
    else:
        ds = datasets.load_dataset(str(path), name=config, split=split)
    missing = [c for c in columns if c not in ds.column_names]
    if missing:
        raise KeyError(f"{path}: no column {missing} (have {ds.column_names})")
    return {c: list(ds[c]) for c in columns}


def _column(df, c: str, path: Path) -> list:
    if c not in df.columns:
        raise KeyError(f"{path}: no column {c!r} (have {list(df.columns)})")
    return df[c].tolist()


def _field(rec, c: str, path: Path):
    if not isinstance(rec, dict) or c not in rec:
        raise KeyError(f"{path}: record without {c!r}: {str(rec)[:80]}")
    return rec[c]


def read_source(spec: CorpusSpec, root: Path | None = None) -> tuple[list[str], list | None]:
    """Texts (and labels) of a source-backed spec after split slicing, before any filtering."""
    path = Path(spec.source).expanduser()
    if not path.is_absolute() and root is not None:
        path = root / path
    cols = [spec.column] + ([spec.label_column] if spec.label_column else [])
    texts: list = []
    labels: list = []
    for split, sl in parse_split(spec.split):
        data = _read_columns(path, spec.config, split, cols)
        s = apply_slice(sl, len(data[spec.column]))
        texts += data[spec.column][s]
        if spec.label_column:
            labels += data[spec.label_column][s]
    bad = [i for i, t in enumerate(texts) if not isinstance(t, str)]
    if bad:
        raise TypeError(f"corpus {spec.name!r}: {len(bad)} non-string rows in column {spec.column!r} (first: {bad[0]})")
    return texts, (labels if spec.label_column else None)


# ---------------------------------------------------------------------------------------------- corpus building
def load_corpus(spec: CorpusSpec, specs: dict[str, CorpusSpec] | None = None, root: Path | None = None,
                memo: dict[str, Corpus] | None = None) -> Corpus:
    """Build a corpus: split slice -> scrub -> filter_out -> drop_substrings -> dedupe -> shuffle -> select.

    ``specs`` resolves the names in include / filter_out; ``memo`` caches corpora already built.
    """
    specs = specs or {}
    memo = {} if memo is None else memo
    if spec.name and spec.name in memo:
        return memo[spec.name]

    def get(name: str) -> Corpus:
        if name not in specs:
            raise KeyError(f"corpus {spec.name!r} references unknown corpus {name!r}")
        return load_corpus(specs[name], specs, root, memo)

    dropped: dict[str, int] = {}
    if spec.source is not None:
        texts, labels = read_source(spec, root)
        sources = [spec.name] * len(texts)
        keep = [not is_flagged(t) for t in texts]
        scrubbed = keep.count(False)
    else:
        parts = [get(n) for n in spec.include]
        texts = [t for c in parts for t in c.texts]
        sources = [s for c in parts for s in c.sources]
        labels = [x for c in parts for x in c.labels] if parts and all(c.labels is not None for c in parts) else None
        scrubbed = 0  # members were scrubbed when they loaded
        keep = [True] * len(texts)

    def drop(reason: str, pred) -> None:
        n = 0
        for i, t in enumerate(texts):
            if keep[i] and pred(t):
                keep[i] = False
                n += 1
        if n:
            dropped[reason] = dropped.get(reason, 0) + n

    if spec.filter_out:
        out = {t.strip() for n in spec.filter_out for t in get(n).texts}
        drop("filter_out", lambda t: t.strip() in out)
    for sub in spec.drop_substrings:
        drop(f"contains {sub!r}", lambda t, sub=sub: sub in t)
    if spec.dedupe:
        seen: set[str] = set()

        def dup(t: str) -> bool:
            k = t.strip()
            if k in seen:
                return True
            seen.add(k)
            return False

        drop("duplicate", dup)

    idx = [i for i, k in enumerate(keep) if k]
    if spec.shuffle_seed is not None:
        random.Random(spec.shuffle_seed).shuffle(idx)
    if spec.select is not None:
        idx = idx[apply_slice(spec.select.strip().strip("[]"), len(idx))]
    corpus = Corpus(name=spec.name, texts=[texts[i] for i in idx], sources=[sources[i] for i in idx],
                    labels=None if labels is None else [labels[i] for i in idx], scrubbed=scrubbed, dropped=dropped)
    if spec.name:
        memo[spec.name] = corpus
    return corpus


class Corpora:
    """Lazy, memoized access to a project's corpora by name."""

    def __init__(self, project: Project):
        self.project = project
        self._memo: dict[str, Corpus] = {}

    def __getitem__(self, name: str) -> Corpus:
        if name not in self.project.corpora:
            raise KeyError(f"unknown corpus {name!r}")
        return load_corpus(self.project.corpora[name], self.project.corpora, self.project.root, self._memo)

    def __contains__(self, name: str) -> bool:
        return name in self.project.corpora

    def names(self) -> list[str]:
        return list(self.project.corpora)

    def hashes(self, names: list[str] | None = None) -> dict[str, str]:
        return {n: self[n].hash for n in (names or self.names())}


# ---------------------------------------------------------------------------------------------- leakage
def leakage(corpora: dict[str, Corpus] | list[Corpus], pairs: list[tuple[str, str]] | None = None,
            examples: int = 3) -> list[dict]:
    """Overlap (stripped texts) between corpora: [{"a", "b", "n", "examples"}] for every pair that shares rows.

    ``pairs`` restricts the check (e.g. fit corpora against eval sets); default: all pairs.
    """
    if not isinstance(corpora, dict):
        corpora = {c.name: c for c in corpora}
    names = list(corpora)
    if pairs is None:
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    sets = {n: {t.strip() for t in c.texts} for n, c in corpora.items()}
    out = []
    for a, b in pairs:
        common = [t for t in dict.fromkeys(x.strip() for x in corpora[a].texts) if t in sets[b]]
        if common:
            out.append({"a": a, "b": b, "n": len(common), "examples": common[:examples]})
    return out
