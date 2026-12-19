# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Local dashboard (stdlib HTTP server + static single-page app)."""

from .server import (
    discover_projects,
    export_html,
    export_projects_html,
    make_projects_server,
    make_server,
    serve,
    serve_projects,
)

__all__ = [
    "discover_projects", "export_html", "export_projects_html", "make_projects_server", "make_server", "serve",
    "serve_projects",
]
