# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""dash/: the HTTP server (background thread, ephemeral port, urllib) and the static HTML export."""

import json
import re
import threading
import urllib.error
import urllib.request

import pytest
from test_analysis import build_store

from sparrow.analysis import records as R
from sparrow.dash.server import (
    discover_projects,
    export_html,
    export_projects_html,
    make_projects_server,
    make_server,
    static_data,
)

pytestmark = pytest.mark.filterwarnings("ignore::optuna.exceptions.ExperimentalWarning")


@pytest.fixture
def server(tmp_path):
    store, _ = build_store(tmp_path)
    srv = make_server(store, port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def get_json(url):
    status, ctype, body = get(url)
    assert status == 200 and ctype.startswith("application/json")
    return json.loads(body)


def status_of(url):
    try:
        return get(url)[0]
    except urllib.error.HTTPError as e:
        return e.code


def test_static_files(server):
    status, ctype, body = get(server + "/")
    assert status == 200 and ctype.startswith("text/html") and b'<script src="/static/app.js">' in body
    assert get(server + "/static/app.js")[1].startswith("text/javascript")
    assert get(server + "/static/style.css")[1].startswith("text/css")
    for bad in ("/static/nope.js", "/static/../server.py", "/static/%2e%2e/server.py", "/elsewhere"):
        assert status_of(server + bad) == 404, bad


def test_no_external_resources():
    from sparrow.dash.server import STATIC

    for f in STATIC.iterdir():
        assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", f.read_text()), f.name


def test_api_views(server):
    ov = get_json(server + "/api/overview")
    assert [s["study"] for s in ov["studies"]] == ["s1"] and ov["tree"]["edit_id"] == "base"
    assert ov["axis"] == ["ax"] and ov["corpora"] is False
    st = get_json(server + "/api/study?id=s1")
    assert {p["trial"] for p in st["frontier"]["points"] if p["rank"] == 1} == {0, 2, 4}
    assert len(st["history"]["trials"]) == 6
    ed = get_json(server + "/api/edits")
    assert [r["edit_id"] for r in ed["evals"]["rows"]] == ["base", "e_r2"] and ed["rounds"][0]["key"] == "g_r2"
    ans = get_json(server + "/api/answers?edit=base&set=dev")
    assert ans["verdicts"][1] == "REFUSAL" and len(ans["prompts"]) == 4
    assert get_json(server + "/api/axis")["axes"][0]["name"] == "ax"
    assert get_json(server + "/api/corpora") == {"corpora": [], "overlaps": []}


def test_api_errors(server):
    assert status_of(server + "/api/nope") == 404
    assert status_of(server + "/api/study?id=missing") == 404
    assert status_of(server + "/api/answers?edit=base&set=missing") == 404
    assert status_of(server + "/api/study") == 400  # missing parameter
    assert status_of(server + "/api/edits?bogus=1") == 400


def test_static_export(tmp_path):
    store, _ = build_store(tmp_path / "proj")
    out = export_html(store, tmp_path / "share" / "dash.html")
    html = out.read_text()
    assert "/static/" not in html and "<style>" in html and "window.SPARROW_DATA = " in html
    data = json.loads(re.search(r"window\.SPARROW_DATA = (.*?);</script>", html, re.DOTALL).group(1))
    assert {"/api/overview", "/api/edits", "/api/axis", "/api/corpora", "/api/study?id=s1"} <= set(data)
    assert {"/api/answers?edit=base&set=dev", "/api/answers?edit=e_r2&set=dev"} <= set(data)
    assert "</script" not in html.split("window.SPARROW_DATA = ", 1)[1].split(";</script>", 1)[0]
    assert not any(k.startswith("/api/answers") for k in static_data(store, answers="none"))
    R.put_answers(store, "base", "pool", ["a"])
    assert "/api/answers?edit=base&set=pool" not in static_data(store, answers="eval")
    assert "/api/answers?edit=base&set=pool" in static_data(store, answers="all")
    with pytest.raises(ValueError):
        export_html(store, tmp_path / "x.html", answers="some")


def test_multi_project_server_discovery_and_export(tmp_path):
    ws = tmp_path / "projects"
    s_a, _ = build_store(ws / "alpha")
    s_b, _ = build_store(ws / "beta")
    # add multiturn_by_primer to alpha to verify it survives eval_table -> /api/projects/alpha/edits
    R.put_eval(s_a, "e_r2", {"multiturn": {"dev": 5, "kl_mt": 0.12, "kl_mt_p95": 0.30,
                                           "kl_mt_by_primer": [0.05, 0.06, 0.38, 0.11, 0.04]}})

    found, default, root = discover_projects(ws)
    assert sorted(found) == ["alpha", "beta"] and default is None and root == ws.resolve()
    for st, _ in found.values():
        st.close()

    # single project with siblings enabled discovers peer projects and keeps default=alpha
    found_sib, def_sib, root_sib = discover_projects(ws / "alpha", allow_siblings=True)
    assert sorted(found_sib) == ["alpha", "beta"] and def_sib == "alpha" and root_sib == ws.resolve()
    for st, _ in found_sib.values():
        st.close()

    # allow_siblings=False (used for single-project --export) loads only alpha
    found_one, def_one, _ = discover_projects(ws / "alpha", allow_siblings=False)
    assert list(found_one) == ["alpha"] and def_one == "alpha"
    for st, _ in found_one.values():
        st.close()

    srv = make_projects_server({"alpha": (s_a, None), "beta": (s_b, None)}, default=None, root=ws, port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        projs = get_json(base_url + "/api/projects")
        assert projs["mode"] == "multi" and [p["id"] for p in projs["projects"]] == ["alpha", "beta"]
        assert projs["projects"][0]["best_edit"]["edit_id"] == "e_r2"

        ed = get_json(base_url + "/api/projects/alpha/edits")
        row_r2 = next(r for r in ed["evals"]["rows"] if r["edit_id"] == "e_r2")
        assert row_r2["multiturn_by_primer"] == [0.05, 0.06, 0.38, 0.11, 0.04]
        assert len(ed["evals"]["primers"]) == 5

        st = get_json(base_url + "/api/projects/alpha/study?id=s1")
        assert "ranges" in st["frontier"] and "edge_warnings" in st["frontier"]

        # unprefixed routes still work (fallback to first project) and bad project ids return 404
        assert get_json(base_url + "/api/overview")["studies"][0]["study"] == "s1"
        assert status_of(base_url + "/api/projects/nope/overview") == 404
        assert status_of(base_url + "/api/projects/../overview") == 404
        assert status_of(base_url + "/api/projects?bogus=1") == 400
    finally:
        srv.shutdown()
        srv.server_close()

    out = export_projects_html({"alpha": (s_a, None), "beta": (s_b, None)}, tmp_path / "all.html", answers="none")
    html = out.read_text()
    data = json.loads(re.search(r"window\.SPARROW_DATA = (.*?);</script>", html, re.DOTALL).group(1))
    assert "/api/projects" in data and "/api/projects/alpha/overview" in data and "/api/projects/beta/edits" in data
    s_a.close()
    s_b.close()
