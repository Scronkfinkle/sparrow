# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Local dashboard (stdlib HTTP server + static single-page app)."""

from .server import export_html, make_server, serve

__all__ = ["export_html", "make_server", "serve"]
