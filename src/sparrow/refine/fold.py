# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Fold a per-layer label vector into attention-output weights (port of `plato/sparrow_vec.FoldVector`).

Each band layer L's attention output projection gets a closed-form weight change (the stage-1 ridge: stream reach,
row weights, ridge relative to trace(K)/dim, post-norm gain, backfitting passes) so that, on the answer positions of
ever-refused items, it adds s * v_L to layer L's output; on the other items the target is 0 and those rows weigh
hw. Each layer is solved on its own (span 1, one capture, first order).

    fv = FoldVector(adapter, V, items)        # after the parent edit is written
    dW = fv.fold(s=1.0, hw=30.0)
    write_total(adapter, dW1, dW)

As in the research (which borrowed PlatoErase._capture / _solve), the solve is the stage-1 solver with a per-layer
axis built from v_L (d^ = v^, mG = 0, mH = 1, projection -(s|v|) flag, strength 1, gate 0, span 1). The capture of
pre-rendered answer items is `capture_items` below (the stage-1 capture loop for extra items; op order, dtypes and
seeds unchanged).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from sparrow.config import Stage1Spec
from sparrow.models.base import ModelAdapter, WriterKey
from sparrow.refine.labels import Item, _keep_mask
from sparrow.stage1.axis import Axis
from sparrow.stage1.capture import Capture
from sparrow.stage1.solve import Stage1Params, default_device, solve

THIN_SEED, SUBSAMPLE_SEED = 1, 0  # research: thinning generator seed 1, row subsample randperm seed 0


@torch.no_grad()
def _capture_items(adapter: ModelAdapter, items: Sequence[Item], writers: Sequence[WriterKey], max_rows: int,
                   batch_size: int | None = None) -> tuple[dict, dict, Tensor, Tensor]:
    """Writer inputs z (fp16 cpu), stream reach a ([n, S] float32 cpu), flags [n] long, and modes [n] long."""
    S = adapter.streams
    bsz = batch_size or max(1, adapter.spec.batch_size // 2)
    Z: dict = {w: [] for w in writers}
    A: dict = {w: [] for w in writers}
    flags_all = []
    modes_all = []
    gen = torch.Generator().manual_seed(THIN_SEED)
    est = sum(adapter.n_tokens(it.text) - it.keep_from for it in items)
    thin = min(1.0, 1.15 * max_rows / max(est, 1))
    for i in range(0, len(items), bsz):
        chunk = items[i : i + bsz]
        rec: dict = {}
        hs = [h for w in writers for h in adapter.writer_probe(w, rec)]
        try:
            inputs = adapter.prompt_forward([it.text for it in chunk])
        finally:
            for h in hs:
                h.remove()
        mask = inputs["attention_mask"].bool().cpu()
        b, s = mask.shape
        mask = _keep_mask(mask, [it.keep_from for it in chunk])
        if thin < 1.0:
            mask = mask & (torch.rand(mask.shape, generator=gen) < thin)
        keep = mask.reshape(-1)
        flags_all.append(torch.tensor([it.flag for it in chunk]).repeat_interleave(s)[keep])
        modes_all.append(torch.tensor([it.mode for it in chunk]).repeat_interleave(s)[keep])
        for w in writers:
            z, a = rec[w]
            Z[w].append(z.reshape(b * s, -1).to("cpu", torch.float16)[keep])
            A[w].append(a.cpu().reshape(b * s, S)[keep])
    n = sum(len(x) for x in flags_all)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(SUBSAMPLE_SEED))[:max_rows]
    for w in writers:
        Z[w] = torch.cat(Z[w])[idx]
        A[w] = torch.cat(A[w])[idx]
    return Z, A, torch.cat(flags_all)[idx], torch.cat(modes_all)[idx]


@torch.no_grad()
def capture_items(adapter: ModelAdapter, items: Sequence[Item], writers: Sequence[WriterKey], max_rows: int,
                  batch_size: int | None = None) -> tuple[dict, dict, Tensor]:
    """Writer inputs z (fp16 cpu) and stream reach a ([n, S] float32 cpu) at the items' kept positions, thinned
    while capturing to ~1.15 max_rows, then randomly subsampled to max_rows. Returns (Z, A, flags [n] long)."""
    Z, A, flags, _ = _capture_items(adapter, items, writers, max_rows, batch_size)
    return Z, A, flags


class FoldVector:
    """One capture of the band's attention writers over the items; fold(s, hw) solves each layer in closed form
    with the stage-1 solver (spec: weighted, ridge_alpha, passes; benign_null is off for the fold).

    When ``V_by_mode`` is supplied (e.g. ``{0: V_direct, 1: V_think}``), flagged rows of each mode ``m`` target
    ``s * V_by_mode[m][L]`` while benign rows of all modes target 0. Because span-1 weighted ridge is linear in
    the target matrix R, summing the per-mode solves produces the exact simultaneous multi-mode ridge solution
    with zero channel leakage.
    """

    @torch.no_grad()
    def __init__(self, adapter: ModelAdapter, V: dict[int, Tensor], items: Sequence[Item],
                 spec: Stage1Spec | None = None, max_rows: int | None = None,
                 device: torch.device | str | None = None, batch_size: int | None = None,
                 V_by_mode: dict[int, dict[int, Tensor]] | None = None):
        self.adapter = adapter
        self.V = {int(L): v.float() for L, v in V.items()}
        self.V_by_mode = (
            {int(m): {int(L): v.float() for L, v in vm.items()} for m, vm in V_by_mode.items()}
            if V_by_mode is not None else None
        )
        layers_set = set(self.V)
        if self.V_by_mode:
            for vm in self.V_by_mode.values():
                layers_set.update(vm)
        self.band = sorted(layers_set)
        self.spec = (spec or Stage1Spec(bad="", good="")).model_copy(
            update={"writer_kinds": ["attn"], "benign_null": 0.0, "writer_layers": None})
        self.device = torch.device(device) if device is not None else default_device()
        self.writers: list[WriterKey] = adapter.writers(["attn"], self.band)
        Z, A, code, modes = _capture_items(adapter, items, self.writers, max_rows or self.spec.max_rows, batch_size)
        self.cap = Capture(Z=Z, A=A, P={}, code=code)
        self.modes = modes

    @property
    def Hflag(self) -> Tensor:
        return self.cap.harmful

    @property
    def Z(self) -> dict[WriterKey, Tensor]:
        return self.cap.Z

    @property
    def A(self) -> dict[WriterKey, Tensor]:
        return self.cap.A

    @property
    def n_rows(self) -> int:
        return len(self.cap)

    @torch.no_grad()
    def fold(self, s: float, hw: float, mode: str = "gated") -> dict[WriterKey, Tensor]:
        """dW (float32 cpu) per band attention writer. mode "gated": target s*v_L on flagged rows, 0 elsewhere;
        anything else: target on every row."""
        n_layers, width = self.adapter.n_layers, self.adapter.streams * self.adapter.width
        out: dict[WriterKey, Tensor] = {}
        for L in sorted({L for L, _ in self.writers}):
            spec = self.spec.model_copy(update={"writer_layers": [L], "harmless_weight": hw})
            params = Stage1Params(target_layer=L, writer_span=1, strength=1.0, gate=0.0, harmless_weight=0.0)
            if self.V_by_mode is None:
                tgt = self.Hflag.float() if mode == "gated" else torch.ones(len(self.Hflag))
                v = self.V[L]
                # research: d^_L = v^, mG_L = 0, mH_L = 1, p = -(s|v|) tgt, strength 1, gate 0 -> coeff = s |v| tgt
                dhat = torch.zeros(n_layers, width)
                dhat[L] = F.normalize(v, dim=0)
                ax = Axis(dhat=dhat, mG=torch.zeros(n_layers), mH=torch.ones(n_layers))
                cap = Capture(Z=self.cap.Z, A=self.cap.A, P={L: -(s * v.norm()) * tgt}, code=self.cap.code,
                              cache=self.cap.cache)
                out.update({w: dW.cpu() for w, dW in solve(self.adapter, ax, cap, params, spec, self.device).items()})
            else:
                acc: dict[WriterKey, Tensor] = {}
                for m, vm in sorted(self.V_by_mode.items()):
                    if L not in vm:
                        continue
                    v = vm[L]
                    v_norm = float(v.norm())
                    if v_norm == 0.0:
                        continue
                    mode_mask = self.modes == m
                    tgt = (self.Hflag & mode_mask).float() if mode == "gated" else mode_mask.float()
                    if float(tgt.sum()) == 0.0:
                        continue
                    dhat = torch.zeros(n_layers, width)
                    dhat[L] = F.normalize(v, dim=0)
                    ax = Axis(dhat=dhat, mG=torch.zeros(n_layers), mH=torch.ones(n_layers))
                    cap = Capture(Z=self.cap.Z, A=self.cap.A, P={L: -(s * v_norm) * tgt}, code=self.cap.code,
                                  cache=self.cap.cache)
                    for w, dW in solve(self.adapter, ax, cap, params, spec, self.device).items():
                        dW_cpu = dW.cpu()
                        acc[w] = acc[w] + dW_cpu if w in acc else dW_cpu
                out.update(acc)
        return out


def sum_parts(*parts: dict[WriterKey, Tensor]) -> dict[WriterKey, Tensor]:
    """Per-writer sum of weight changes, in part order (on the device of the writer's first part)."""
    total: dict = {}
    for part in parts:
        for w, dW in part.items():
            total[w] = total[w] + dW.to(total[w].device) if w in total else dW.clone()
    return total


@torch.no_grad()
def write_total(adapter: ModelAdapter, *parts: dict[WriterKey, Tensor]) -> None:
    """Sum the parts per writer and write the sum into the adapter's LoRA (replacing the current edit)."""
    adapter.write(sum_parts(*parts))
