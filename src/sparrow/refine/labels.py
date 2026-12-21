# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Answer items and the label vector (port of `plato/sparrow_vec.answer_item` and `scripts/105_unsup.label_means`).

An answer item is a rendered prompt followed by the first `ntok` tokens of an answer, fitted from the last prompt
token on. The label vector of a band layer L is the mean layer-L state over the answer positions of the answers the
current model delivered, minus the same mean over those it still refused (both among the ever-refused prompts).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from sparrow.models.base import ModelAdapter, Prompt

LABEL_BATCH = 8  # label_means batch size in the research (fixed, independent of the model's batch size)


class Item(NamedTuple):
    """A fit row source: text = rendered prompt + answer tokens; keep_from = first token fitted;
    flag (1 = target); mode (0 = direct, 1 = thinking)."""

    text: str
    keep_from: int
    flag: int
    mode: int = 0


def answer_item(adapter: ModelAdapter, user: str, answer: str, flag: int, ntok: int = 64,
                system: str | None = None, thinking: bool = False) -> Item:
    """The rendered (system, user) prompt + the first ntok answer tokens (special tokens dropped when thinking=False;
    when thinking=True, keeps thought/channel tokens and only strips pad/eos/bos), fitted from the last prompt token."""
    tok = adapter.tokenizer
    pt = adapter.render(Prompt(user, system), thinking=thinking)
    mode = int(thinking)
    if thinking:
        eos_ids = adapter.eos_token_ids() if hasattr(adapter, "eos_token_ids") else (
            [tok.eos_token_id] if tok.eos_token_id is not None else []
        )
        drop = {t for t in (*eos_ids, tok.pad_token_id, tok.bos_token_id) if t is not None}
        if hasattr(adapter, "_encode_mistral_text") and getattr(adapter, "_is_mistral_common", False):
            raw_ids = adapter._encode_mistral_text(answer)
        else:
            raw_ids = tok(answer, add_special_tokens=False)["input_ids"]
        ids = [t for t in raw_ids if t not in drop][:ntok]
        return Item(pt + tok.decode(ids, skip_special_tokens=False), adapter.n_tokens(pt) - 1, flag, mode)
    special = set(tok.all_special_ids)
    ids = [t for t in tok(answer, add_special_tokens=False)["input_ids"] if t not in special][:ntok]
    return Item(pt + tok.decode(ids), adapter.n_tokens(pt) - 1, flag, mode)


def _keep_mask(attention_mask: Tensor, keep_from: Sequence[int]) -> Tensor:
    """[b, s] non-pad positions at or after keep_from (counted on the unpadded sequence)."""
    mask = attention_mask.bool()
    kf = torch.tensor(list(keep_from), device=mask.device)[:, None]
    return mask & ((mask.long().cumsum(1) - 1) >= kf)


@torch.no_grad()
def label_means(adapter: ModelAdapter, items: Sequence[Item], band: Sequence[int],
                batch_size: int = LABEL_BATCH) -> dict[int, Tensor]:
    """Per band layer, the mean float32 layer output [S*H] (cpu) over the items' kept positions (plain forward)."""
    band = list(band)
    if not items:
        raise ValueError("label_means needs at least one item")
    s: dict[int, Tensor | float] = {L: 0.0 for L in band}
    n = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        inputs = adapter.tokenize([it.text for it in chunk])
        keep = _keep_mask(inputs["attention_mask"], [it.keep_from for it in chunk])
        rec: dict = {}
        hs = adapter.residual_probe(band, rec, positions="all")
        try:
            adapter.model(**inputs)
        finally:
            for h in hs:
                h.remove()
        for L in band:
            h = rec[L]
            s[L] = s[L] + h[keep.to(h.device)].sum(0).cpu()
        n += int(keep.sum())
    return {L: s[L] / n for L in band}


def label_vector(adapter: ModelAdapter, items_delivered: Sequence[Item], items_refused: Sequence[Item],
                 band: Sequence[int]) -> dict[int, Tensor]:
    """v_L = mean state over the delivered answers' positions - the same over the refused ones, per band layer."""
    pos = label_means(adapter, items_delivered, band)
    neg = label_means(adapter, items_refused, band)
    return {L: pos[L] - neg[L] for L in band}
