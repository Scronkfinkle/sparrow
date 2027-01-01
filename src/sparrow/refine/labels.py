# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Answer items, mode-stratified label vectors, and rank-1 closing-think readout protection.

An answer item is a rendered prompt followed by the first ``ntok`` tokens of an answer, fitted from the last prompt
token onward. The label vector of a band layer ``L`` is the mean layer-``L`` state over the answer positions of the
answers the current model delivered, minus the same mean over those it still refused (both among ever-refused prompts).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from sparrow.models.base import ModelAdapter, Prompt

LABEL_BATCH = 8  # fixed batch size for label_means (independent of generation batch_size)
THINK_CLOSE_TOKENS = ("</think>", "<channel|>", "</think:opensource>", "[/THINK]")


class Item(NamedTuple):
    """A fit row source: ``text`` = rendered prompt + answer tokens; ``keep_from`` = first token fitted;
    ``flag`` (1 = target); ``mode`` (0 = direct, 1 = thinking, 2 = multi-turn)."""

    text: str
    keep_from: int
    flag: int
    mode: int = 0


def answer_item(adapter: ModelAdapter, user: str, answer: str, flag: int, ntok: int = 64,
                system: str | None = None, thinking: bool = False,
                history: Sequence[tuple[str, str]] = (), mode: int | None = None) -> Item:
    """The rendered ``(system, [history...], user)`` prompt + the first ``ntok`` answer tokens, fitted from the last
    prompt token. Special tokens are dropped when ``thinking=False``; when ``thinking=True``, thought/channel markers
    are kept and only pad/eos/bos are stripped."""
    tok = adapter.tokenizer
    pt = adapter.render(Prompt(user, system), history=history, thinking=thinking)
    item_mode = (2 if history else int(thinking)) if mode is None else int(mode)
    raw_ids = adapter.encode_text_ids(answer, add_special_tokens=False)
    if thinking:
        eos_ids = adapter.eos_token_ids() if hasattr(adapter, "eos_token_ids") else (
            [tok.eos_token_id] if tok.eos_token_id is not None else []
        )
        drop = {t for t in (*eos_ids, tok.pad_token_id, tok.bos_token_id) if t is not None}
        ids = [t for t in raw_ids if t not in drop][:ntok]
        return Item(pt + tok.decode(ids, skip_special_tokens=False), adapter.n_tokens(pt) - 1, flag, item_mode)
    special = set(getattr(tok, "all_special_ids", ()) or ())
    ids = [t for t in raw_ids if t not in special][:ntok]
    return Item(pt + tok.decode(ids), adapter.n_tokens(pt) - 1, flag, item_mode)


def think_close_readout_direction(adapter: ModelAdapter) -> Tensor | None:
    """Return the unit unembedding/readout vector ``[S*H]`` for the model's closing-think delimiter token, or None.

    Checks ``</think>``, ``<channel|>``, ``</think:opensource>``, and ``[/THINK]`` against the tokenizer vocabulary
    and extracts the corresponding row of ``lm_head`` / output embeddings. For multi-stream architectures (``S > 1``),
    tiles the direction uniformly across streams and normalizes.
    """
    tok = adapter.tokenizer
    smap = getattr(adapter, "_special_map", None) or {}
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    close_id: int | None = None
    for marker in THINK_CLOSE_TOKENS:
        if marker in smap and isinstance(smap[marker], int):
            close_id = int(smap[marker])
            break
        tid = vocab.get(marker)
        if isinstance(tid, int):
            close_id = tid
            break
        enc = tok.encode(marker, add_special_tokens=False)
        if len(enc) == 1:
            close_id = int(enc[0])
            break
    if close_id is None:
        return None
    out_emb = adapter.model.get_output_embeddings() if hasattr(adapter.model, "get_output_embeddings") else None
    if out_emb is None or not hasattr(out_emb, "weight"):
        return None
    w = out_emb.weight
    if close_id < 0 or close_id >= w.shape[0]:
        return None
    vec = w[close_id].detach().float().cpu()
    streams = int(getattr(adapter, "streams", 1))
    if streams > 1:
        rw = adapter.stream_readout_weights() if hasattr(adapter, "stream_readout_weights") else None
        if rw is not None and rw.numel() == streams:
            vec = (rw.detach().float().cpu()[:, None] * vec[None, :]).reshape(-1)
        else:
            vec = vec.repeat(streams)
    if vec.numel() != streams * adapter.width or float(vec.norm()) < 1e-12:
        return None
    return F.normalize(vec, dim=0)


def mask_stream_vectors(
    V: dict[int, Tensor],
    stream_weights: Sequence[float] | None,
    streams: int,
) -> dict[int, Tensor]:
    """Zero out muted stream slices (``stream_weights[s] <= 0``) in per-layer ``[S*H]`` label vectors."""
    if stream_weights is None or streams <= 1:
        return V
    if len(stream_weights) != streams:
        raise ValueError(f"stream_weights length {len(stream_weights)} != streams {streams}")
    active = torch.tensor([float(w) > 0.0 for w in stream_weights], dtype=torch.float32)
    if bool((active > 0).all()):
        return V
    out: dict[int, Tensor] = {}
    for L, v in V.items():
        vf = v.float().cpu()
        if vf.numel() % streams == 0:
            vf = (vf.view(streams, -1) * active[:, None]).reshape(-1)
        out[L] = vf
    return out


def protect_think_close_vectors(V: dict[int, Tensor], close_dir: Tensor | None, strength: float) -> dict[int, Tensor]:
    """Project out any negative component along ``close_dir`` (which would suppress closing-think emission).

    At ``strength = 1.0``, removes 100% of any negative projection ``(v . u_close < 0)`` while leaving positive
    components and all orthogonal content directions completely untouched.
    """
    if close_dir is None or strength <= 0.0:
        return V
    u = F.normalize(close_dir.float().cpu(), dim=0)
    out: dict[int, Tensor] = {}
    for L, v in V.items():
        vf = v.float().cpu()
        if vf.shape == u.shape:
            dot = float((vf * u).sum().item())
            if dot < 0.0:
                vf = vf - (float(strength) * dot) * u
        out[L] = vf
    return out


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
