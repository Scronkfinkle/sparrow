# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Closed-form Stage-1 weighted ridge solver for one parameter set.

Target at layer T, per stream: ``R = c d^_T`` with ``c = -lambda (p_T - mG_T) 1[tau < sigma <= max_sigma]``.
Writers in layers ``T-span+1..T`` (or explicit ``writer_layers <= T``), optionally filtered by per-layer SNR
gating (``snr_gate``), are fitted top-down by weighted ridge regression with backfitting (``passes``); ridge
penalty is ``alpha * trace(K) / dim``; with a sandwich post-norm gain ``g``, per-output-dimension solves use
``eigh(K)``. Supports exact multi-layer mHC reach propagation (`cap.reach(w, T)`) and zero-R factorized
chunked FP64 GPU solving with bounded host-RAM `(G0, G1, G2)` cross-Gram caching for 120K-300K row captures.
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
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


def row_weight(cap: Capture, w: WriterKey, spec: Stage1Spec, dev: torch.device, hw: float | None = None,
               mtw: float | None = None, target_layer: int | None = None) -> Tensor:
    """[n, 1] least-squares row weight of writer w: 1 on harmful rows, hw (default spec.harmless_weight) on harmless
    rows, times mtw on harmless multi-turn rows, times the writer's squared stream reach if spec.weighted."""
    rw = torch.where(cap.harmful, 1.0, spec.harmless_weight if hw is None else hw)
    if mtw:
        rw = rw * torch.where(cap.multiturn, mtw, 1.0)
    rw = rw.to(dev)[:, None]
    if spec.weighted:
        reach = cap.reach(w, target_layer) if target_layer is not None else cap.A[w]
        rw = rw * (reach.to(dev) ** 2).sum(1, keepdim=True).clamp_min(1e-6)
    return rw


def _gram(cap: Capture, w: WriterKey, spec: Stage1Spec, dev: torch.device, target_layer: int | None = None) -> Tensor:
    """Gram matrix of writer w at the default row weight (float64 cpu), cached on the capture."""
    t_key = target_layer if (target_layer is not None and cap.reach_by_target is not None) else None
    key = ("gram", w, spec.harmless_weight, spec.weighted, t_key)
    if key not in cap.cache:
        z = cap.Z[w].to(dev, torch.float32) * row_weight(cap, w, spec, dev, target_layer=target_layer).sqrt()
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


def target_coeff(cap: Capture, ax: Axis, T: int, params: Stage1Params, spec: Stage1Spec) -> Tensor:
    """Scalar target coefficient c = -lambda (p_T - mG_T) * 1[gate < sigma <= max_sigma] (float32, cpu)."""
    coeff = -params.strength * (cap.P[T] - ax.mG[T])
    if params.gate > 0 or (spec.max_sigma is not None and spec.max_sigma > 0):
        sigma = ax.sigma(cap.P[T], T)
        mask = torch.ones_like(sigma, dtype=torch.bool)
        if params.gate > 0:
            mask = mask & (sigma > params.gate)
        if spec.max_sigma is not None and spec.max_sigma > 0:
            mask = mask & (sigma <= spec.max_sigma)
        coeff = coeff * mask.float()
    return coeff


def _avail_host_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _gram_cache_put(cap: Capture, key: tuple, val: tuple[Tensor | None, Tensor | None, Tensor | None],
                    budget_bytes: int) -> None:
    store: OrderedDict[tuple, tuple[tuple[Tensor | None, Tensor | None, Tensor | None], int]] = cap.cache.setdefault(
        "_cross_gram_lru", OrderedDict()
    )
    used = int(cap.cache.get("_cross_gram_bytes", 0))
    nbytes = sum(t.numel() * t.element_size() for t in val if t is not None)
    if key in store:
        _, old_b = store.pop(key)
        used -= old_b
    while store and used + nbytes > budget_bytes:
        _, (_, ev_b) = store.popitem(last=False)
        used -= ev_b
    if nbytes <= budget_bytes:
        store[key] = (val, nbytes)
        used += nbytes
    cap.cache["_cross_gram_bytes"] = used


def _solve_chunked_gpu(
    cap: Capture,
    ax: Axis,
    T: int,
    writers: list[WriterKey],
    params: Stage1Params,
    spec: Stage1Spec,
    dev: torch.device,
    S: int,
    gains: dict[WriterKey, Tensor | None],
    stream_gains: dict[WriterKey, Tensor | None],
    chunk_size: int = 16_384,
    *,
    _gram_cache_budget: int | None = None,
) -> dict[WriterKey, Tensor]:
    """Exact zero-R factorized chunked FP64 ridge backfitting (<3.5 GiB VRAM on 120K-300K rows x 4 streams).

    Caches code-split `(G0, G1, G2)` cross-Grams on `cap.cache` on high-RAM hosts (>=64 GiB free) so
    warm trials combine `M_{w,v} = hw*G0 + G1 + (hw*mtw)*G2` in milliseconds with <1e-5 parity vs dense solve().
    """
    dh_cpu = ax.dhat[T].float().cpu().view(S, -1)
    coeff = target_coeff(cap, ax, T, params, spec).cpu()
    n = len(cap)
    hw_eff = float(params.harmless_weight or spec.harmless_weight)
    mtw = params.multiturn_weight or None
    mtw_eff = float(mtw) if mtw is not None else 1.0

    harm = cap.harmful.cpu()
    mt = cap.multiturn.cpu()
    c0_cpu = (~harm) & (~mt)
    c1_cpu = harm & (~mt)
    c2_cpu = (~harm) & mt
    has_harm_mt = bool((harm & mt).any())
    cw_cpu = torch.where(harm, torch.ones(n, dtype=torch.float32), torch.full((n,), hw_eff, dtype=torch.float32))
    if mtw:
        cw_cpu = cw_cpu * torch.where(mt, float(mtw), 1.0)

    a_cpu: dict[WriterKey, Tensor] = {}
    wt_cpu: dict[WriterKey, Tensor] = {}
    base_rw_cpu: dict[WriterKey, Tensor] = {}
    Ud_map: dict[WriterKey, Tensor | None] = {}
    for w in writers:
        raw_r = cap.reach(w, T).float().cpu()
        sg_w = stream_gains[w]
        a_w = raw_r if sg_w is None else raw_r * sg_w.float().cpu()[None, :]
        a_cpu[w] = a_w
        wt_cpu[w] = (a_w**2).sum(1).clamp_min(1e-6)
        base_rw_cpu[w] = (raw_r**2).sum(1).clamp_min(1e-6) if spec.weighted else torch.ones(n, dtype=torch.float32)
        if spec.benign_null > 0:
            U = _null_space(cap, w, spec.benign_null, dev)
            Ud_map[w] = U.to(dev, torch.float32) if U.shape[1] > 0 else None
            del U
        else:
            Ud_map[w] = None

    def _proj_z(w: WriterKey, s0: int, s1: int) -> Tensor:
        z_c = cap.Z[w][s0:s1].to(dev, torch.float32)
        Ud = Ud_map[w]
        if Ud is not None:
            z_c = z_c - (z_c @ Ud) @ Ud.T
        return z_c

    P_map: dict[WriterKey, Tensor] = {}
    for w in writers:
        d_in = cap.Z[w].shape[1]
        rw_w = cw_cpu * base_rw_cpu[w]
        gamma_w = (rw_w * coeff / wt_cpu[w])[:, None] * a_cpu[w]
        P_w = torch.zeros((d_in, S), dtype=torch.float64, device=dev)
        nz_all = coeff != 0
        for s0 in range(0, n, chunk_size):
            s1 = min(n, s0 + chunk_size)
            nz = nz_all[s0:s1]
            if not bool(nz.any()):
                continue
            z_c = _proj_z(w, s0, s1)[nz.to(dev)]
            g_c = gamma_w[s0:s1][nz].to(dev)
            P_w.add_((z_c.T @ g_c).double())
            del z_c, g_c
        P_map[w] = P_w.cpu()
        del P_w

    if _gram_cache_budget is None:
        avail = _avail_host_ram_bytes()
        cache_budget = min(256 * (1024**3), int(avail * 0.25)) if avail >= 64 * (1024**3) else 0
    else:
        cache_budget = max(0, int(_gram_cache_budget))

    t_key = T if cap.reach_by_target is not None else None
    lru: OrderedDict[tuple, tuple[tuple[Tensor | None, Tensor | None, Tensor | None], int]] = cap.cache.setdefault(
        "_cross_gram_lru", OrderedDict()
    )
    M_local: dict[tuple[WriterKey, WriterKey], Tensor] = {}

    def _can_sym(w: WriterKey, v: WriterKey) -> bool:
        return spec.weighted and stream_gains[w] is None and stream_gains[v] is None

    def _compute_pair_split(w: WriterKey, v: WriterKey) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        d_w, d_v = cap.Z[w].shape[1], cap.Z[v].shape[1]
        if w == v:
            phi = base_rw_cpu[w]
        elif _can_sym(w, v):
            phi = (a_cpu[w] * a_cpu[v]).sum(1)
        else:
            phi = base_rw_cpu[w] * (a_cpu[w] * a_cpu[v]).sum(1) / wt_cpu[w]
        has0, has1, has2 = bool(c0_cpu.any()), bool(c1_cpu.any()), bool(c2_cpu.any())
        G0 = torch.zeros((d_w, d_v), dtype=torch.float64, device=dev) if has0 else None
        G1 = torch.zeros((d_w, d_v), dtype=torch.float64, device=dev) if has1 else None
        G2 = torch.zeros((d_w, d_v), dtype=torch.float64, device=dev) if has2 else None
        for s0 in range(0, n, chunk_size):
            s1 = min(n, s0 + chunk_size)
            zw_c = _proj_z(w, s0, s1)
            zv_c = zw_c if w == v else _proj_z(v, s0, s1)
            phi_c = phi[s0:s1].to(dev)
            for G, mask_cpu in ((G0, c0_cpu), (G1, c1_cpu), (G2, c2_cpu)):
                if G is None:
                    continue
                m = mask_cpu[s0:s1]
                if not bool(m.any()):
                    continue
                md = m.to(dev)
                zws = zw_c[md] * phi_c[md, None]
                zvs = zv_c[md]
                G.add_((zws.T @ zvs).double())
                del md, zws, zvs
            del zw_c, zv_c, phi_c
        out = tuple(None if G is None else G.float().cpu() for G in (G0, G1, G2))
        del G0, G1, G2
        return out  # type: ignore[return-value]

    def _compute_pair_direct(w: WriterKey, v: WriterKey) -> Tensor:
        d_w, d_v = cap.Z[w].shape[1], cap.Z[v].shape[1]
        if w == v:
            eta = cw_cpu * base_rw_cpu[w]
        elif _can_sym(w, v):
            eta = cw_cpu * (a_cpu[w] * a_cpu[v]).sum(1)
        else:
            eta = cw_cpu * base_rw_cpu[w] * (a_cpu[w] * a_cpu[v]).sum(1) / wt_cpu[w]
        M = torch.zeros((d_w, d_v), dtype=torch.float64, device=dev)
        for s0 in range(0, n, chunk_size):
            s1 = min(n, s0 + chunk_size)
            zw_c = _proj_z(w, s0, s1)
            zv_c = zw_c if w == v else _proj_z(v, s0, s1)
            eta_c = eta[s0:s1].to(dev)
            M.add_(((zw_c * eta_c[:, None]).T @ zv_c).double())
            del zw_c, zv_c, eta_c
        out = M.cpu()
        del M
        return out

    def _get_M_gpu(w: WriterKey, v: WriterKey) -> Tensor:
        sym = _can_sym(w, v)
        transpose = sym and (w > v)
        cw_k, cv_k = (v, w) if transpose else (w, v)
        cacheable = (
            cache_budget > 0
            and not has_harm_mt
            and stream_gains[cw_k] is None
            and stream_gains[cv_k] is None
        )
        if cacheable:
            ckey = (cw_k, cv_k, t_key, spec.weighted, spec.benign_null)
            entry = lru.get(ckey)
            if entry is not None:
                lru.move_to_end(ckey)
                g0, g1, g2 = entry[0]
            else:
                g0, g1, g2 = _compute_pair_split(cw_k, cv_k)
                _gram_cache_put(cap, ckey, (g0, g1, g2), cache_budget)
            d_w, d_v = cap.Z[cw_k].shape[1], cap.Z[cv_k].shape[1]
            M = torch.zeros((d_w, d_v), dtype=torch.float64, device=dev)
            if g0 is not None:
                M.add_(g0.to(dev, torch.float64), alpha=hw_eff)
            if g1 is not None:
                M.add_(g1.to(dev, torch.float64), alpha=1.0)
            if g2 is not None:
                M.add_(g2.to(dev, torch.float64), alpha=hw_eff * mtw_eff)
            return M.T.contiguous() if transpose else M
        if (cw_k, cv_k) not in M_local:
            M_local[(cw_k, cv_k)] = _compute_pair_direct(cw_k, cv_k)
        M = M_local[(cw_k, cv_k)].to(dev, torch.float64)
        return M.T.contiguous() if transpose else M

    dWs_dev: dict[WriterKey, Tensor] = {}
    dh64 = dh_cpu.to(dev, torch.float64)
    for _ in range(spec.passes):
        for w in writers:
            rhs = P_map[w].to(dev) @ dh64
            for v, dW_v in dWs_dev.items():
                if v == w:
                    continue
                dW_vt = dW_v.T.double()
                if gains[v] is not None:
                    dW_vt = dW_vt * gains[v].double()[None, :]
                M_wv = _get_M_gpu(w, v)
                rhs.sub_(M_wv @ dW_vt)
                del M_wv, dW_vt
            K_w = _get_M_gpu(w, w).clone()
            reg = spec.ridge_alpha * K_w.trace() / len(K_w)
            g = gains[w]
            if g is None:
                K_w.diagonal().add_(reg)
                dW = torch.linalg.solve(K_w, rhs).T.float()
            else:
                ev, V = torch.linalg.eigh(K_w.float())
                B = V.T @ rhs.float()
                B *= g[None, :] / (g[None, :] ** 2 * ev.clamp_min(0)[:, None] + float(reg))
                dW = (V @ B).T
                del ev, V, B
            if not bool(torch.isfinite(dW).all()):
                log.warning("stage-1 solve: non-finite dW on writer %s for %s", w, params)
            dWs_dev[w] = dW
            del K_w, rhs

    dWs = {w: (dW.cpu() if dev.type == "cuda" else dW) for w, dW in dWs_dev.items()}
    del dWs_dev, dh64, P_map, coeff
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dWs


@torch.no_grad()
def solve(adapter: ModelAdapter, ax: Axis, cap: Capture, params: Stage1Params, spec: Stage1Spec,
          device: torch.device | str | None = None, *, _force_chunked: bool = False,
          _chunk_size: int = 16_384, _gram_cache_budget: int | None = None) -> dict[WriterKey, Tensor]:
    """dW [out, in] (float32, on device) of every writer for one parameter set."""
    T = params.target_layer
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
    dev, S = torch.device(device) if device is not None else default_device(), adapter.streams
    gains = {w: adapter.gain(w, T, device=dev) for w in writers}
    stream_gains = {w: adapter.stream_gain(w, T, device=dev) for w in writers}
    H = ax.dhat[T].numel() // S
    est_r_bytes = len(cap) * S * H * 4
    if _force_chunked or (dev.type == "cuda" and est_r_bytes > 2 * (1024**3)):
        log.debug("stage-1 solve: zero-R factorized FP64 solve (n=%d, S=%d, H=%d, avoided R=%.1f GiB)",
                  len(cap), S, H, est_r_bytes / (1024**3))
        try:
            return _solve_chunked_gpu(
                cap, ax, T, writers, params, spec, dev, S, gains, stream_gains,
                chunk_size=_chunk_size, _gram_cache_budget=_gram_cache_budget,
            )
        finally:
            gains.clear()
            stream_gains.clear()

    dh = ax.dhat[T].to(dev).view(S, -1)
    coeff = target_coeff(cap, ax, T, params, spec).to(dev)
    R = coeff[:, None, None] * dh[None]
    dWs: dict[WriterKey, Tensor] = {}

    def contrib(w: WriterKey, z: Tensor, dW: Tensor) -> Tensor:
        c = z @ dW.T
        return c if gains[w] is None else c * gains[w]

    hw = params.harmless_weight or None
    mtw = params.multiturn_weight or None
    for _ in range(spec.passes):
        for w in writers:
            z = cap.Z[w].to(dev, torch.float32)
            if spec.benign_null > 0:
                U = _null_space(cap, w, spec.benign_null, dev)
                if U.shape[1] > 0:
                    Ud = U.to(dev, torch.float32)
                    z = z - (z @ Ud) @ Ud.T
                    del Ud
                del U
            a = cap.reach(w, T).to(dev)
            if stream_gains[w] is not None:
                a = a * stream_gains[w][None, :]
            if w in dWs:
                dW_prev = dWs[w].to(dev) if dWs[w].device != dev else dWs[w]
                R += a[:, :, None] * contrib(w, z, dW_prev)[:, None, :]
                del dW_prev
            wt = (a**2).sum(1, keepdim=True).clamp_min(1e-6)
            y = (a[:, :, None] * R).sum(1) / wt
            rw = row_weight(cap, w, spec, dev, hw or spec.harmless_weight, mtw, target_layer=T) if mtw else \
                row_weight(cap, w, spec, dev, hw, target_layer=T)
            zw = z * rw
            if hw is None and mtw is None and not spec.benign_null > 0:
                K = _gram(cap, w, spec, dev, target_layer=T).to(dev, copy=True)
            else:
                K = (zw.T @ z).double()
            reg = spec.ridge_alpha * K.trace() / len(K)
            rhs = (zw.T @ y).double()
            del zw, rw, y, wt
            g = gains[w]
            if g is None:
                K.diagonal().add_(reg)
                dW = torch.linalg.solve(K, rhs).T.float()
            else:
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
    del R, dh, coeff
    gains.clear()
    stream_gains.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dWs


def fingerprint(dWs: dict[WriterKey, Tensor]) -> dict[str, float]:
    """Per-writer Frobenius norms {"L:kind": |dW|_F}, in writer order (the reproduction check)."""
    return {f"{L}:{k}": float(dWs[(L, k)].float().norm()) for L, k in sorted(dWs)}
