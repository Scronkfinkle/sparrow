# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""PLACEHOLDER, UNTESTED: adapter shape for NemoChonk (huggingface/transformers#52217, not installed here).

From the PR description: every decoder layer carries S = 3 hyper-connection streams and outputs [b, s, 3, H]; the
attention and FFN hyper-connection modules (`attn_hc`, `ffn_hc`) return (post, comb, collapsed), where `post`
[b, s, 3] is the weight with which the block's output is written into each stream.

So: read view = the streams flattened to [b, s, 3H]; reach = `post`. Module and config names are guesses from the
PR and must be checked against the merged modeling file before use (writer paths, the stream-count field, whether
`post` needs a reshape, and whether the layer output really is [b, s, 3, H]).
"""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from sparrow.models.generic import GenericAdapter

MODEL_TYPES = ("nemochonk", "nemochonk_text")
HC_NAMES = {"attn": "attn_hc", "mlp": "ffn_hc"}


class NemoChonkAdapter(GenericAdapter):
    """UNTESTED placeholder (see module docstring)."""

    def find_streams(self) -> int:
        cfg = self.text_config
        for name in ("hc_count", "num_hc_streams", "hyper_connection_streams", "num_streams"):
            if getattr(cfg, name, None):
                return int(getattr(cfg, name))
        return 3

    def read_view(self, h: Tensor) -> Tensor:
        return h.flatten(-2) if h.dim() == 4 else h

    def injection(self, L: int, kind: str) -> tuple[nn.Module, Any] | None:
        hc = getattr(self._layers[L], HC_NAMES[kind], None)
        return None if hc is None else (hc, lambda o: o[0])  # (post, comb, collapsed): post = the write weights
