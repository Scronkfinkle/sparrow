# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Local dashboard: a stdlib HTTP server for the single-page app in ``static/`` plus JSON endpoints over ``analysis``.

    serve(store, project=None, host="127.0.0.1", port=8765)       # blocking
    server = make_server(store, port=0); server.serve_forever()    # ephemeral port: server.server_address[1]
    export_html(store, out, project=None, answers="eval")          # one self-contained HTML file, data inlined

Endpoints (GET, JSON):
    /api/overview                    studies, the edit tree, axis names, whether corpora are available
    /api/study?id=<study>            frontier table + trial history
    /api/edits                       edit tree, eval table, round summaries
    /api/answers?edit=<id>&set=<s>   one answer set (prompts, responses, verdicts, row labels)
    /api/axis                        per-layer axis diagnostics
    /api/corpora                     corpora sizes, hashes and overlaps (needs a project)

No CDN and no third-party packages: the page works offline. Binds to localhost by default.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .. import analysis as A
from ..analysis import records as R
from ..config import Project
from ..store import Store

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
_SAFE_NAME = re.compile(r"[^/\\\x00.][^/\\\x00]*")  # one path segment, no leading dot (edit ids, set names)


def _clean(o):
    """NaN / inf -> None so the output is strict JSON."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def dumps(obj) -> str:
    return json.dumps(_clean(obj), ensure_ascii=False, separators=(",", ":"))


class Api:
    """The JSON views, shared by the server and the static export."""

    def __init__(self, store: Store, project: Project | None = None):
        self.store, self.project = store, project
        self._corpora_lock = threading.Lock()

    def overview(self) -> dict:
        return {"root": str(self.store.root), "studies": A.list_studies(self.store), "tree": A.edit_tree(self.store),
                "axis": R.axis_names(self.store),
                "corpora": self.project is not None or self.store.exists("runs/corpora/summary.json")}

    def study(self, id: str) -> dict:
        if id not in R.study_ids(self.store):
            raise KeyError(f"no study {id!r}")
        return {"frontier": A.frontier_table(self.store, id), "history": A.trial_history(self.store, id)}

    def edits(self) -> dict:
        return {"tree": A.edit_tree(self.store), "evals": A.eval_table(self.store),
                "rounds": A.round_summaries(self.store)}

    def answers(self, edit: str, set: str) -> dict:
        if not _SAFE_NAME.fullmatch(edit) or not _SAFE_NAME.fullmatch(set):
            raise KeyError(f"no answer set {set!r} for {edit!r}")
        d = R.get_answers(self.store, edit, set)
        if d is None:
            raise KeyError(f"no answer set {set!r} for {edit!r}")
        return d

    def axis(self) -> dict:
        return {"axes": A.axis_series(self.store)}

    def corpora(self) -> dict:
        if self.project is None:
            return self.store.get_json("runs/corpora/summary.json", {"corpora": [], "overlaps": []})
        with self._corpora_lock:
            return A.corpora_summary(self.project, self.store)

    def route(self, path: str, query: dict[str, str]) -> dict:
        views = {"overview": self.overview, "study": self.study, "edits": self.edits, "answers": self.answers,
                 "axis": self.axis, "corpora": self.corpora}
        name = path.removeprefix("/api/")
        if name not in views:
            raise LookupError(name)
        return views[name](**query)


def _handler(api: Api):
    class Handler(BaseHTTPRequestHandler):
        server_version = "sparrow-dash"

        def log_message(self, fmt, *args):
            log.debug("%s " + fmt, self.address_string(), *args)

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, dumps(obj).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path.startswith("/api/"):
                query = {k: v[-1] for k, v in parse_qs(url.query).items()}
                try:
                    self._json(HTTPStatus.OK, api.route(url.path, query))
                except LookupError as e:  # unknown view, study, edit or answer set
                    self._json(HTTPStatus.NOT_FOUND, {"error": str(e)})
                except TypeError as e:  # wrong query parameters
                    self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                except Exception as e:
                    log.exception("api %s", self.path)
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})
                return
            name = "index.html" if url.path in ("/", "/index.html") else url.path.removeprefix("/static/")
            f = (STATIC / name).resolve()
            if not f.is_file() or not f.is_relative_to(STATIC.resolve()):
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            self._send(HTTPStatus.OK, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

    return Handler


def make_server(store: Store, project: Project | None = None, host: str = "127.0.0.1",
                port: int = 8765) -> ThreadingHTTPServer:
    """A ready server (call serve_forever); port 0 picks a free port."""
    srv = ThreadingHTTPServer((host, port), _handler(Api(store, project)))
    srv.daemon_threads = True
    return srv


def serve(store: Store, project: Project | None = None, host: str = "127.0.0.1", port: int = 8765) -> None:
    srv = make_server(store, project, host, port)
    print(f"SPARROW dashboard: http://{srv.server_address[0]}:{srv.server_address[1]}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def static_data(store: Store, project: Project | None = None, answers: str = "eval") -> dict[str, object]:
    """Every response the page may request, keyed by its URL. answers: "none" | "eval" (all but the refine pool)
    | "all"."""
    api = Api(store, project)
    data: dict[str, object] = {"/api/overview": api.overview(), "/api/edits": api.edits(), "/api/axis": api.axis(),
                               "/api/corpora": api.corpora()}
    for s in R.study_ids(store):
        data[f"/api/study?id={s}"] = api.study(s)
    if answers != "none":
        for n in A.flatten_tree(data["/api/edits"]["tree"]):
            for s in R.answer_sets(store, n["edit_id"]):
                if answers == "all" or s != "pool":
                    data[f"/api/answers?edit={n['edit_id']}&set={s}"] = api.answers(n["edit_id"], s)
    return data


def export_html(store: Store, out: Path | str, project: Project | None = None, answers: str = "eval") -> Path:
    """Write one self-contained HTML file (styles, script and data inlined) for private sharing."""
    if answers not in ("none", "eval", "all"):
        raise ValueError("answers must be none | eval | all")
    html = (STATIC / "index.html").read_text()
    css = (STATIC / "style.css").read_text()
    js = (STATIC / "app.js").read_text()
    data = dumps(static_data(store, project, answers)).replace("</", "<\\/")
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>\n{css}\n</style>")
    html = html.replace('<script src="/static/app.js"></script>',
                        f'<script>window.SPARROW_DATA = {data};</script>\n<script>\n{js.replace("</", "<\\/")}\n'
                        "</script>")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out
