# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Closed-form Stage-1 weighted ridge solver for one parameter set.

Target at layer T, per stream: ``R = c d^_T`` with ``c = -lambda (p_T - mG_T) 1[sigma > tau]``. Writers in layers
``T-span+1..T`` (or explicit ``writer_layers <= T``), optionally filtered by per-layer SNR gating (``snr_gate``),
are fitted top-down by weighted ridge regression with backfitting (``passes``); ridge penalty is
``alpha * trace(K) / dim``; with a sandwich post-norm gain ``g``, per-output-dimension solves use ``eigh(K)``.
Solves run in float64 on ``device`` (CUDA when available).
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor

from sparrow.config import Stage1Spec
from sparrow.models.base import ModelAdapter, WriterKey
from sparrow.stage1.axis import Axis
from sparrow.stage1.capture import Capture

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Stage1Params:
    """One stage-1 parameter set. harmless_weight / multiturn_weight 0 = the spec's fixed value / 1x."""

    target_layer: int
    writer_span: int
    strength: float
    gate: float = 0.0
    harmless_weight: float = 0.0
    multiturn_weight: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Stage1Params:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def candidate_layers(n_layers: int, spec: Stage1Spec) -> tuple[list[int], list[int]]:
    """(target layers, writer layers) covered by the search ranges (the capture set)."""
    lo, hi = spec.target_layer_range or (n_layers // 2, (3 * n_layers) // 4)
    targets = list(range(lo, hi + 1))
    if spec.writer_layers:
        return targets, sorted(spec.writer_layers)
    first = max(0, lo - spec.writer_span_range[1] + 1)
    return targets, list(range(first, hi + 1))


def solve_writers(params: Stage1Params, spec: Stage1Spec) -> list[WriterKey]:
    """The writers carrying one parameter set's edit, in backfitting order (layer T first)."""
    T, span = params.target_layer, params.writer_span
    if spec.writer_layers:
        return [(L, k) for L in sorted(spec.writer_layers, reverse=True) if L <= T for k in spec.writer_kinds]
    return [(L, k) for L in range(T, max(T - span, -1), -1) for k in spec.writer_kinds]


def resolve_stream_weights(
    adapter: ModelAdapter,
    stream_weights: list[float] | tuple[float, ...] | None,
    dev: torch.device,
) -> Tensor | None:
    """Validate and move optional per-stream Lemma-1 weights ``q [S] >= 0`` onto ``dev``."""
    if stream_weights is None:
        return None
    streams = int(getattr(adapter, "streams", 1))
    if len(stream_weights) != streams:
        raise ValueError(f"stream_weights length {len(stream_weights)} != adapter.streams {streams}")
    q = torch.tensor([float(x) for x in stream_weights], dtype=torch.float32, device=dev)
    if bool((q < 0).any()) or float(q.sum().item()) <= 0.0:
        raise ValueError(f"stream_weights must be non-negative with positive sum, got {list(stream_weights)}")
    return q


def row_weight(cap: Capture, w: WriterKey, spec: Stage1Spec, dev: torch.device, hw: float | None = None,
               mtw: float | None = None, reach_wt: Tensor | None = None) -> Tensor:
    """[n, 1] least-squares row weight of writer w: 1 on harmful rows, hw (default spec.harmless_weight) on harmless
    rows, times mtw on harmless multi-turn rows, times the writer's (Q-weighted, gain-adjusted) squared stream reach."""
    rw = torch.where(cap.harmful, 1.0, spec.harmless_weight if hw is None else hw)
    if mtw:
        rw = rw * torch.where(cap.multiturn, mtw, 1.0)
    rw = rw.to(dev)[:, None]
    if spec.weighted:
        wt = (cap.A[w].to(dev) ** 2).sum(1, keepdim=True).clamp_min(1e-6) if reach_wt is None else reach_wt
        rw = rw * wt
    return rw


def _gram(cap: Capture, w: WriterKey, spec: Stage1Spec, dev: torch.device,
          reach_wt: Tensor | None = None, extra_key: Any = None) -> Tensor:
    """Gram matrix of writer w at the default row weight (float64 cpu), cached on the capture."""
    key = ("gram", w, spec.harmless_weight, spec.weighted) if extra_key is None else (
        "gram", w, spec.harmless_weight, spec.weighted, extra_key
    )
    if key not in cap.cache:
        z = cap.Z[w].to(dev, torch.float32) * row_weight(cap, w, spec, dev, reach_wt=reach_wt).sqrt()
        cap.cache[key] = (z.T @ z).double().cpu()
    return cap.cache[key]


def _null_space(cap: Capture, w: WriterKey, share: float, dev: torch.device) -> Tensor:
    """[in, k] fp16 cpu: principal directions holding `share` of the benign (harmless-row) input energy."""
    key = ("null", w, share)
    if key not in cap.cache:
        in_dim = cap.Z[w].shape[1]
        zg = cap.Z[w][~cap.harmful].to(dev, torch.float32)
        if zg.shape[0] == 0:
            cap.cache[key] = torch.empty((in_dim, 0), dtype=torch.float16)
        else:
            ev, V = torch.linalg.eigh(zg.T @ zg)
            ev = ev.flip(0).clamp_min(0.0)
            V = V.flip(1)
            total = float(ev.sum().item())
            if total <= 1e-12:
                cap.cache[key] = torch.empty((in_dim, 0), dtype=torch.float16)
            else:
                k = min(int((ev.cumsum(0) / total < share).sum().item()) + 1, V.shape[1])
                cap.cache[key] = V[:, :k].half().cpu()
    return cap.cache[key]


@torch.no_grad()
def solve(adapter: ModelAdapter, ax: Axis, cap: Capture, params: Stage1Params, spec: Stage1Spec,
          device: torch.device | str | None = None, *, clamp_decoupled_excess: bool = True) -> dict[WriterKey, Tensor]:
    """dW [out, in] (float32, on device) of every writer for one parameter set."""
    T, lam = params.target_layer, params.strength
    if T not in cap.P:
        raise ValueError(f"target layer {T} was not captured (targets {cap.targets})")
    existing = set(adapter.writers(spec.writer_kinds))
    writers = [w for w in solve_writers(params, spec) if w in existing]
    if not writers:
        raise ValueError(f"no writers available for {params} (kinds={spec.writer_kinds})")
    if spec.snr_gate > 0 and ax.snr is not None and len(writers) > 1:
        kept = [w for w in writers if float(ax.snr[w[0]].item()) >= spec.snr_gate]
        if not kept:
            best_layer = max({w[0] for w in writers}, key=lambda L: float(ax.snr[L].item()))
            kept = [w for w in writers if w[0] == best_layer]
        if len(kept) < len(writers):
            log.debug("SNR gate %.2f: kept %d/%d writers (%s)", spec.snr_gate, len(kept), len(writers), kept)
        writers = kept
    missing = [w for w in writers if w not in cap.Z]
    if missing:
        raise ValueError(f"writers {missing} were not captured")
    dev = torch.device(device) if device is not None else default_device()
    S = int(getattr(adapter, "streams", 1))
    q = resolve_stream_weights(adapter, spec.stream_weights, dev)
    mute_damp = float(getattr(spec, "muted_stream_damping", 0.0) or 0.0)
    q_denom = (
        torch.where(q > 0.0, q, torch.full_like(q, mute_damp))
        if (q is not None and mute_damp > 0.0)
        else q
    )
    gate_mask = (ax.sigma(cap.P[T], T) > params.gate).float().to(dev) if params.gate > 0 else None
    # target change of layer T's output, per stream: R [n, S, H]; gated tokens keep a zero target
    if ax.write_dhat is not None and ax.write_mG is not None and T in cap.P_write:
        dh = ax.write_dhat[T].to(dev).view(S, -1)
        pw = cap.P_write[T].to(dev)
        mg_w = ax.write_mG[T].to(dev)
        if mg_w.ndim == 1:  # per-stream independent affine shift: pw [n, S], mg_w [S]
            excess = pw - mg_w[None, :]
            if clamp_decoupled_excess:
                excess = excess.clamp_min(0.0)
            c_s = -lam * excess
            if gate_mask is not None:
                c_s = c_s * gate_mask[:, None]
            R = c_s[:, :, None] * dh[None, :, :]
        else:
            excess_1d = pw - mg_w
            if clamp_decoupled_excess:
                excess_1d = excess_1d.clamp_min(0.0)
            coeff = -lam * excess_1d
            if gate_mask is not None:
                coeff = coeff * gate_mask
            R = coeff[:, None, None] * dh[None]
    else:
        dh = ax.dhat[T].to(dev).view(S, -1)
        coeff = -lam * (cap.P[T].to(dev) - ax.mG[T].to(dev))
        if gate_mask is not None:
            coeff = coeff * gate_mask
        R = coeff[:, None, None] * dh[None]
    dWs: dict[WriterKey, Tensor] = {}
    gains = {w: adapter.gain(w, T, device=dev) for w in writers}
    stream_gains = {w: adapter.stream_gain(w, T, device=dev) for w in writers}
    q_key = (
        (tuple(spec.stream_weights), mute_damp)
        if (spec.stream_weights is not None and mute_damp > 0.0)
        else (tuple(spec.stream_weights) if spec.stream_weights is not None else None)
    )

    def contrib(w: WriterKey, z: Tensor, dW: Tensor) -> Tensor:  # [n, H] change of layer T's output per unit reach
        c = z @ dW.T
        return c if gains[w] is None else c * gains[w]

    hw = params.harmless_weight or None
    mtw = params.multiturn_weight or None
    for _ in range(spec.passes):
        for w in writers:
            a = cap.A[w].to(dev)
            if stream_gains[w] is not None:
                a = a * stream_gains[w][None, :]
            if q is None:
                wt_active = (a**2).sum(1, keepdim=True)
                wt_raw = wt_active
            else:
                wt_active = ((a * q[None, :]) * a).sum(1, keepdim=True)
                wt_raw = wt_active if q_denom is q else ((a * q_denom[None, :]) * a).sum(1, keepdim=True)
            if q is not None and float(wt_active.max().item()) <= 1e-12:
                # Writer reaches only muted scratchpad stream(s): exact ridge minimizer is identically zero.
                dWs[w] = torch.zeros((R.shape[2], cap.Z[w].shape[1]), dtype=torch.float32)
                del a, wt_active, wt_raw
                continue
            z = cap.Z[w].to(dev, torch.float32)
            if spec.benign_null > 0:  # solve on inputs without the benign principal directions
                U = _null_space(cap, w, spec.benign_null, dev)
                if U.shape[1] > 0:
                    Ud = U.to(dev, torch.float32)
                    z = z - (z @ Ud) @ Ud.T
                    del Ud
                del U
            if w in dWs:
                dW_prev = dWs[w].to(dev) if dWs[w].device != dev else dWs[w]
                R += a[:, :, None] * contrib(w, z, dW_prev)[:, None, :]
                del dW_prev
            wt = wt_raw.clamp_min(1e-12)
            if q is None:
                y = (a[:, :, None] * R).sum(1) / wt
            else:
                y = ((a * q[None, :])[:, :, None] * R).sum(1) / wt
            custom_reach = stream_gains[w] is not None or q is not None
            r_wt = wt_raw if custom_reach else None
            rw = (
                row_weight(cap, w, spec, dev, hw or spec.harmless_weight, mtw, reach_wt=r_wt)
                if mtw
                else row_weight(cap, w, spec, dev, hw, reach_wt=r_wt)
            )
            zw = z * rw
            if hw is None and mtw is None and not spec.benign_null > 0:
                extra = (T, q_key) if custom_reach else None
                K = _gram(cap, w, spec, dev, reach_wt=r_wt, extra_key=extra).to(dev, copy=True)
            else:
                K = (zw.T @ z).double()
            reg = spec.ridge_alpha * K.trace() / len(K)
            rhs = (zw.T @ y).double()
            del zw, rw, y, wt, wt_active, wt_raw
            g = gains[w]
            if g is None:
                K.diagonal().add_(reg)
                dW = torch.linalg.solve(K, rhs).T.float()
            else:
                # per output dimension j: min sum_t rw_t (g_j (dW z_t)_j - y_tj)^2 + reg |dW_j|^2
                #   => dW_j = g_j (g_j^2 K + reg I)^-1 rhs_j, all j at once through eigh(K)
                ev, V = torch.linalg.eigh(K.float())
                B = V.T @ rhs.float()
                B *= g[None, :] / (g[None, :] ** 2 * ev.clamp_min(0)[:, None] + float(reg))
                dW = (V @ B).T
                del ev, V, B
            del K, rhs
            R -= a[:, :, None] * contrib(w, z, dW)[:, None, :]
            dWs[w] = dW.cpu() if dev.type == "cuda" else dW
            del z, a, dW
    if not math.isfinite(float(R.norm())):
        log.warning("stage-1 solve: non-finite residual for %s", params)
    del R, dh
    gains.clear()
    stream_gains.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dWs


def fingerprint(dWs: dict[WriterKey, Tensor]) -> dict[str, float]:
    """Per-writer Frobenius norms {"L:kind": |dW|_F}, in writer order (the reproduction check)."""
    return {f"{L}:{k}": float(dWs[(L, k)].float().norm()) for L, k in sorted(dWs)}
