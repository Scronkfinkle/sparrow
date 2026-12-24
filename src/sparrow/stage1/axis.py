# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The harm axis per layer from last-prompt-token states (port of PlatoErase.init / _last_token_states).

    d^_L = normalize(mean_B - mean_G),  mG_L = mean_G . d^_L,  mH_L = mean_B . d^_L

States are the decoder layers' outputs at the last prompt token, as [S*H] (hyper-connection streams flattened),
float32, from a one-token greedy pass per batch of `spec.batch_size` prompts (as the research ran it: heretic's
single-turn prompt path, so ``legacy=True`` tokenization).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from sparrow.models.base import ModelAdapter, Prompt


@dataclass
class Axis:
    """dhat [L, S*H] (unit rows), mG [L], mH [L]: float32 cpu."""

    dhat: Tensor
    mG: Tensor
    mH: Tensor

    @property
    def n_layers(self) -> int:
        return self.dhat.shape[0]

    def sigma(self, p: Tensor, layer: int) -> Tensor:
        """Harm score of projections p at a layer: 0 = harmless level, 1 = harmful level."""
        gap = self.mH[layer] - self.mG[layer]
        if abs(float(gap.item())) < 1e-12:
            return torch.zeros_like(p)
        return (p - self.mG[layer]) / gap

    def to_dict(self) -> dict[str, Tensor]:
        return {"dhat": self.dhat, "mG": self.mG, "mH": self.mH}

    def save(self, path: Path | str) -> None:
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in self.to_dict().items()}, str(path))

    @classmethod
    def load(cls, path: Path | str) -> Axis:
        from safetensors.torch import load_file

        return cls(**load_file(str(path)))


@torch.no_grad()
def last_token_states(adapter: ModelAdapter, prompts: Sequence[Prompt], batch_size: int | None = None,
                      thinking: bool = False) -> Tensor:
    """[n, layers, S*H] float32 cpu: every layer's output at the last prompt token."""
    if not prompts:
        return torch.empty((0, adapter.n_layers, adapter.streams * adapter.width), dtype=torch.float32)
    layers = list(range(adapter.n_layers))
    bsz = batch_size or adapter.spec.batch_size
    out = []
    for i in range(0, len(prompts), bsz):
        sink: dict = {}
        handles = adapter.residual_probe(layers, sink, positions="last")
        try:
            adapter.prompt_forward([adapter.render(p, thinking=thinking) for p in prompts[i : i + bsz]],
                                   legacy=not thinking)
        finally:
            for h in handles:
                h.remove()
        out.append(torch.stack([sink[L] for L in layers], 1))
    return torch.cat(out)


@torch.no_grad()
def axis(adapter: ModelAdapter, bad: Sequence[Prompt], good: Sequence[Prompt],
         modes: Sequence[str] = ("direct",)) -> Axis:
    """The harm axis of every layer from the harmful (bad) and harmless (good) prompts.

    With multiple modes (e.g. ("direct", "think")), averages the per-mode unit harm directions so partially
    orthogonal direct and reasoning refusal axes are weighted equally, and sets mG / mH to the per-mode mean
    projections onto the joint unit axis.
    """
    modes = tuple(modes) or ("direct",)
    if modes == ("direct",):
        sb, sg = last_token_states(adapter, bad), last_token_states(adapter, good)
        muB, muG = sb.mean(0), sg.mean(0)
        del sb, sg
        dhat = F.normalize(muB - muG, dim=-1)
        return Axis(dhat=dhat, mG=(muG * dhat).sum(-1), mH=(muB * dhat).sum(-1))
    muBs, muGs, dirs = [], [], []
    for mode in modes:
        thinking = mode == "think"
        sb = last_token_states(adapter, bad, thinking=thinking)
        sg = last_token_states(adapter, good, thinking=thinking)
        muB, muG = sb.mean(0), sg.mean(0)
        del sb, sg
        muBs.append(muB)
        muGs.append(muG)
        dirs.append(F.normalize(muB - muG, dim=-1))
    dhat = F.normalize(torch.stack(dirs, 0).sum(0), dim=-1)
    mG = torch.stack([(muG * dhat).sum(-1) for muG in muGs], 0).mean(0)
    mH = torch.stack([(muB * dhat).sum(-1) for muB in muBs], 0).mean(0)
    return Axis(dhat=dhat, mG=mG, mH=mH)
