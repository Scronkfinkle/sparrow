# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Project store: the ``root/.sparrow`` folder, content hashes, SQLite caches and artifacts.

Layout::

    root/.sparrow/
        sparrow.db            SQLite (WAL): generations, verdicts, edits
        runs/<kind>/<key>/    one folder per run (search study, round, eval, ...)
        <rel>                 any json / tensor artifact written with put_json / put_tensor

Tensor artifacts: a ``.safetensors`` path takes a flat ``dict[str, Tensor]``; any other suffix (``.pt``) is written
with ``torch.save`` and read back with ``torch.load(weights_only=True)``, which handles dicts keyed by tuples such as
``WriterKey = (layer, "attn")``.

The caches are safe for one writer process; readers (the dashboard) may open the same database concurrently.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

HASH_LEN = 16
DB_NAME = "sparrow.db"


def _canonical(obj: Any) -> Any:
    """A JSON-ready, order-stable form of obj (tensors become their byte hash, tuple keys become JSON strings)."""
    import torch

    if isinstance(obj, torch.Tensor):
        return {"__tensor__": _tensor_digest(obj)}
    if hasattr(obj, "model_dump"):  # pydantic models
        return _canonical(obj.model_dump(mode="json"))
    if isinstance(obj, dict):
        items = [(k if isinstance(k, str) else json.dumps(_canonical(k), sort_keys=True), _canonical(v))
                 for k, v in obj.items()]
        return dict(sorted(items))
    if isinstance(obj, (list, tuple)):
        return [_canonical(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(_canonical(x) for x in obj)
    return obj


def _tensor_digest(t) -> str:
    import torch

    t = t.detach().cpu().contiguous()
    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def content_hash(obj: Any) -> str:
    """Stable short sha256 (16 hex) of JSON-canonical data; tensors (also nested) hash by dtype, shape and bytes."""
    import torch

    if isinstance(obj, torch.Tensor):
        return _tensor_digest(obj)[:HASH_LEN]
    if isinstance(obj, (bytes, bytearray)):
        return hashlib.sha256(obj).hexdigest()[:HASH_LEN]
    text = json.dumps(_canonical(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:HASH_LEN]


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


class _KVCache:
    """A SQLite table mapping a fixed-arity key tuple to one text value."""

    table: str
    key_cols: tuple[str, ...]
    value_col: str

    def __init__(self, con: sqlite3.Connection, lock: threading.Lock):
        self._con, self._lock = con, lock
        cols = ", ".join(f"{c} {'INTEGER' if c == 'max_new_tokens' else 'TEXT'} NOT NULL" for c in self.key_cols)
        with self._lock, self._con:
            self._con.execute(
                f"CREATE TABLE IF NOT EXISTS {self.table} ({cols}, {self.value_col} TEXT NOT NULL, "
                f"created REAL NOT NULL, PRIMARY KEY ({', '.join(self.key_cols)}))"
            )

    def _check(self, key: Sequence) -> tuple:
        if len(key) != len(self.key_cols):
            raise ValueError(f"{self.table} key needs {self.key_cols}, got {key!r}")
        return tuple(key)

    def get_many(self, keys: Sequence[Sequence]) -> list[str | None]:
        """Values for keys, in order (None where missing)."""
        keys = [self._check(k) for k in keys]
        where = " AND ".join(f"{c} = ?" for c in self.key_cols)
        sql = f"SELECT {self.value_col} FROM {self.table} WHERE {where}"
        with self._lock:
            out = []
            for k in keys:
                row = self._con.execute(sql, k).fetchone()
                out.append(None if row is None else row[0])
        return out

    def put_many(self, items: Iterable[tuple[Sequence, str]]) -> None:
        """Insert or replace (key, value) pairs in one transaction."""
        now = time.time()
        rows = [(*self._check(k), v, now) for k, v in items]
        n = len(self.key_cols) + 2
        with self._lock, self._con:
            self._con.executemany(f"INSERT OR REPLACE INTO {self.table} VALUES ({', '.join('?' * n)})", rows)

    def get(self, key: Sequence) -> str | None:
        return self.get_many([key])[0]

    def put(self, key: Sequence, value: str) -> None:
        self.put_many([(key, value)])

    def __len__(self) -> int:
        with self._lock:
            return self._con.execute(f"SELECT COUNT(*) FROM {self.table}").fetchone()[0]


class GenCache(_KVCache):
    """Generations: (model_id, edit_id, render_hash, max_new_tokens) -> decoded text."""

    table, value_col = "generations", "text"
    key_cols = ("model_id", "edit_id", "render_hash", "max_new_tokens")

    def fill(self, keys: Sequence[Sequence], items: Sequence, generate: Callable[[list], list[str]],
             batch_size: int) -> list[str]:
        """Cached values for keys, generating what is missing in the batches a clean run would use: items in order,
        `batch_size` at a time, and every batch holding a missing item regenerated whole (so batch composition and
        left padding, and so greedy answers, match an uncached run).

        generate(items) -> one text per item, batching `batch_size` at a time; it is called once, on the
        concatenated batches to redo (every batch but the pool's last is full, so its batches stay aligned)."""
        got = self.get_many(keys)
        redo = [i for b in range(0, len(items), batch_size) if any(g is None for g in got[b : b + batch_size])
                for i in range(b, min(b + batch_size, len(items)))]
        if redo:
            new = generate([items[i] for i in redo])
            if len(new) != len(redo):
                raise ValueError(f"generate returned {len(new)} texts for {len(redo)} items")
            self.put_many((keys[i], t) for i, t in zip(redo, new))
            for i, t in zip(redo, new):
                got[i] = t
        return got  # type: ignore[return-value]


class VerdictCache(_KVCache):
    """Judge verdicts: (judge_id, mode, prompt_hash, response_hash) -> label."""

    table, value_col = "verdicts", "label"
    key_cols = ("judge_id", "mode", "prompt_hash", "response_hash")


class EditRegistry:
    """Known edits: edit_id -> recipe (json), parent edit_id, created time. The base model is ``"base"``."""

    def __init__(self, con: sqlite3.Connection, lock: threading.Lock):
        self._con, self._lock = con, lock
        with self._lock, self._con:
            self._con.execute(
                "CREATE TABLE IF NOT EXISTS edits (edit_id TEXT PRIMARY KEY, parent TEXT, recipe TEXT NOT NULL, "
                "created REAL NOT NULL)"
            )

    def register(self, edit_id: str, recipe: dict, parent: str | None = None) -> None:
        """Record an edit; registering an existing id again keeps its original creation time."""
        with self._lock, self._con:
            self._con.execute(
                "INSERT INTO edits VALUES (?, ?, ?, ?) ON CONFLICT(edit_id) DO UPDATE SET parent = excluded.parent, "
                "recipe = excluded.recipe",
                (edit_id, parent, json.dumps(_canonical(recipe), sort_keys=True), time.time()),
            )

    def get(self, edit_id: str) -> dict | None:
        """{"edit_id", "parent", "recipe", "created"} or None."""
        with self._lock:
            row = self._con.execute("SELECT * FROM edits WHERE edit_id = ?", (edit_id,)).fetchone()
        return None if row is None else self._row(row)

    def list(self) -> list[dict]:
        """All edits, oldest first."""
        with self._lock:
            rows = self._con.execute("SELECT * FROM edits ORDER BY rowid").fetchall()
        return [self._row(r) for r in rows]

    def children(self, edit_id: str) -> list[str]:
        with self._lock:
            rows = self._con.execute("SELECT edit_id FROM edits WHERE parent = ? ORDER BY rowid", (edit_id,))
            return [r[0] for r in rows.fetchall()]

    @staticmethod
    def _row(row: tuple) -> dict:
        return {"edit_id": row[0], "parent": row[1], "recipe": json.loads(row[2]), "created": row[3]}


class Store:
    """One per project: everything lives under ``root/.sparrow``."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.dir = self.root / ".sparrow"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._con: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._caches: dict[str, Any] = {}

    def _resolve(self, rel: str | Path) -> Path:
        """Absolute path of an artifact; ValueError if rel leaves the store (``..``, absolute paths, symlinks)."""
        p = (self.dir / rel).resolve()
        if not p.is_relative_to(self.dir.resolve()):
            raise ValueError(f"artifact path {str(rel)!r} leaves the store")
        return p

    def path(self, rel: str | Path) -> Path:
        """Absolute path of an artifact (parents created); rel may not leave the store."""
        p = self._resolve(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def run_dir(self, kind: str, key: str) -> Path:
        d = self.path(Path("runs") / kind / key)
        d.mkdir(exist_ok=True)
        return d

    def exists(self, rel: str | Path) -> bool:
        return self._resolve(rel).exists()

    # ------------------------------------------------------------------ artifacts
    def put_json(self, rel: str | Path, obj: Any) -> Path:
        """Write obj as indented JSON (atomically: temp file, then rename)."""
        p = self.path(rel)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=_json_default, ensure_ascii=False))
        tmp.replace(p)
        return p

    def get_json(self, rel: str | Path, default: Any = ...) -> Any:
        p = self._resolve(rel)
        if not p.exists() and default is not ...:
            return default
        return json.loads(p.read_text())

    def put_tensor(self, rel: str | Path, obj: Any) -> Path:
        """``.safetensors``: flat dict[str, Tensor]; otherwise torch.save (tuple keys fine)."""
        import torch

        p = self.path(rel)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        if p.suffix == ".safetensors":
            from safetensors.torch import save_file

            save_file({k: v.detach().cpu().contiguous() for k, v in obj.items()}, str(tmp))
        else:
            torch.save(obj, tmp)
        tmp.replace(p)
        return p

    def get_tensor(self, rel: str | Path, weights_only: bool = True) -> Any:
        import torch

        p = self._resolve(rel)
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(p))
        return torch.load(p, map_location="cpu", weights_only=weights_only)

    # ------------------------------------------------------------------ caches
    def _db(self) -> sqlite3.Connection:
        with self._lock:
            if self._con is None:
                self._con = _connect(self.dir / DB_NAME)
            return self._con

    def _cache(self, cls):
        with self._lock:
            if cls.__name__ not in self._caches:
                self._caches[cls.__name__] = cls(self._db(), self._lock)
            return self._caches[cls.__name__]

    def generations(self) -> GenCache:
        return self._cache(GenCache)

    def verdicts(self) -> VerdictCache:
        return self._cache(VerdictCache)

    def edits(self) -> EditRegistry:
        return self._cache(EditRegistry)

    def close(self) -> None:
        with self._lock:
            if self._con is not None:
                self._con.close()
                self._con, self._caches = None, {}


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "tolist"):  # tensors / numpy
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")
