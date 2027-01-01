# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Harm axis estimation per layer from last-prompt-token residual states.

Supports two canonical estimators:
  - ``meandiff`` (default): on-manifold mean difference ``normalize(mean_B - mean_G)``
  - ``fisher_lda``: covariance-whitened shrinkage Fisher-LDA ``normalize((Sigma + r*I)^-1 (mean_B - mean_G))``,
    computed exactly via the dual Woodbury identity in ``O(N^2 D + N^3)`` time so multi-stream architectures
    with large flattened width ``S*H`` solve in milliseconds.

Also computes per-layer separation SNR (Cohen's ``d'``) between harmful and harmless clouds along ``dhat``,
powering per-block SNR gating and automatic search-range calibration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from sparrow.models.base import ModelAdapter, Prompt

AxisMethod = Literal["meandiff", "fisher_lda"]
WriteAxisMethod = Literal["same", "meandiff", "per_stream_meandiff"]


@dataclass
class Axis:
    """Per-layer harm axis: ``dhat [L, S*H]`` (unit rows), ``mG [L]``, ``mH [L]``, optional ``snr [L]`` (float32 cpu).

    When readout gating is decoupled from weight writing (``write_method != "same"``), ``write_dhat [L, S*H]`` holds
    the on-manifold write direction (unit per layer for ``"meandiff"``, or unit per active stream ``[L, S, H]`` for
    ``"per_stream_meandiff"``) alongside ``write_mG`` / ``write_mH`` (``[L]`` or ``[L, S]``).
    """

    dhat: Tensor
    mG: Tensor
    mH: Tensor
    snr: Tensor | None = None
    write_dhat: Tensor | None = None
    write_mG: Tensor | None = None
    write_mH: Tensor | None = None

    @property
    def n_layers(self) -> int:
        return self.dhat.shape[0]

    def sigma(self, p: Tensor, layer: int) -> Tensor:
        """Harm score of projections ``p`` at ``layer``: 0 = harmless mean, 1 = harmful mean."""
        gap = self.mH[layer] - self.mG[layer]
        if abs(float(gap.item())) < 1e-12:
            return torch.zeros_like(p)
        return (p - self.mG[layer]) / gap

    def to_dict(self) -> dict[str, Tensor]:
        out = {"dhat": self.dhat, "mG": self.mG, "mH": self.mH}
        if self.snr is not None:
            out["snr"] = self.snr
        if self.write_dhat is not None:
            out["write_dhat"] = self.write_dhat
        if self.write_mG is not None:
            out["write_mG"] = self.write_mG
        if self.write_mH is not None:
            out["write_mH"] = self.write_mH
        return out

    def save(self, path: Path | str) -> None:
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in self.to_dict().items()}, str(path))

    @classmethod
    def load(cls, path: Path | str) -> Axis:
        from safetensors.torch import load_file

        tensors = load_file(str(path))
        return cls(
            dhat=tensors["dhat"],
            mG=tensors["mG"],
            mH=tensors["mH"],
            snr=tensors.get("snr"),
            write_dhat=tensors.get("write_dhat"),
            write_mG=tensors.get("write_mG"),
            write_mH=tensors.get("write_mH"),
        )


def _cohens_d(pb: Tensor, pg: Tensor) -> float:
    """Separation SNR (Cohen's d') between 1D harmful and harmless projections."""
    vb = float(pb.var(unbiased=False).item()) if pb.numel() > 1 else 0.0
    vg = float(pg.var(unbiased=False).item()) if pg.numel() > 1 else 0.0
    pooled = (0.5 * (vb + vg)) ** 0.5
    if pooled < 1e-8:
        return 0.0
    return float((pb.mean() - pg.mean()).item()) / pooled


def _fisher_lda_dir(sb_l: Tensor, sg_l: Tensor, shrinkage: float = 1.0) -> Tensor:
    """Covariance-whitened shrinkage Fisher-LDA unit direction for one layer ``[N_b, D], [N_g, D] -> [D]``."""
    mu_b = sb_l.mean(0)
    mu_g = sg_l.mean(0)
    delta = (mu_b - mu_g).double()
    if float(delta.norm()) < 1e-12:
        return F.normalize(delta.float(), dim=0)

    xb = (sb_l - mu_b).double()
    xg = (sg_l - mu_g).double()
    nb, ng = xb.shape[0], xg.shape[0]
    # Pooled within-class covariance: Sigma = 0.5 * (Xb^T Xb / nb + Xg^T Xg / ng) = X^T X
    X = torch.cat([xb / (2.0 * max(1, nb)) ** 0.5, xg / (2.0 * max(1, ng)) ** 0.5], dim=0)
    n, d = X.shape
    mean_var = float((X * X).sum().item()) / max(1, d)
    reg = float(shrinkage) * max(mean_var, 1e-8)

    if n < d:
        # Dual Woodbury identity: (X^T X + r I)^-1 delta = (1/r) (delta - X^T (r I_n + X X^T)^-1 (X delta))
        gram = X @ X.T
        gram.diagonal().add_(reg)
        rhs = X @ delta
        sol = torch.linalg.solve(gram, rhs)
        w = (delta - X.T @ sol) / reg
    else:
        cov = X.T @ X
        cov.diagonal().add_(reg)
        w = torch.linalg.solve(cov, delta)

    if float((w * delta).sum()) < 0:
        w = -w
    return F.normalize(w.float(), dim=0)


def auto_search_ranges(ax: Axis) -> dict[str, tuple[int, int]]:
    """Recommend ``target_layer_range``, ``writer_span_range``, and ``refine_band`` from per-layer separation SNR.

    Focuses on the middle ``[0.25L, 0.85L]`` band (avoiding early lexical and late unembedding layers) and
    selects layers whose SNR is at least 65% of the mid-network peak.
    """
    n_layers = ax.n_layers
    if n_layers <= 2:
        return {"target_layer_range": (0, n_layers - 1), "writer_span_range": (1, n_layers), "refine_band": (0, n_layers - 1)}
    mid_lo = max(1, int(0.25 * n_layers))
    mid_hi = min(n_layers - 2, max(mid_lo, int(0.85 * n_layers)))
    if ax.snr is None or float(ax.snr[mid_lo : mid_hi + 1].max()) <= 0.0:
        lo, hi = n_layers // 2, (3 * n_layers) // 4
        return {
            "target_layer_range": (lo, hi),
            "writer_span_range": (1, min(12, max(2, hi - lo + 1))),
            "refine_band": (lo, hi),
        }

    mid_snr = ax.snr[mid_lo : mid_hi + 1]
    peak_rel = int(mid_snr.argmax().item())
    peak_layer = mid_lo + peak_rel
    peak_val = float(mid_snr[peak_rel].item())
    thresh = 0.65 * peak_val
    good = [L for L in range(mid_lo, mid_hi + 1) if float(ax.snr[L].item()) >= thresh]
    lo, hi = (min(good), max(good)) if good else (peak_layer, peak_layer)
    # Ensure a reasonable minimum search window on deeper models so Optuna can explore.
    min_width = min(4, mid_hi - mid_lo + 1)
    while hi - lo + 1 < min_width:
        if lo > mid_lo:
            lo -= 1
        if hi - lo + 1 < min_width and hi < mid_hi:
            hi += 1
    max_span = min(12, max(2, hi - lo + 1))
    return {
        "target_layer_range": (lo, hi),
        "writer_span_range": (1, max_span),
        "refine_band": (lo, hi),
    }


@torch.no_grad()
def last_token_states(adapter: ModelAdapter, prompts: Sequence[Prompt], batch_size: int | None = None,
                      thinking: bool = False) -> Tensor:
    """[n, layers, S*H] float32 cpu: every layer's output at the last prompt token."""
    if not prompts:
        streams = int(getattr(adapter, "streams", 1))
        return torch.empty((0, adapter.n_layers, streams * adapter.width), dtype=torch.float32)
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


def _validate_stream_weights(stream_weights: Sequence[float] | None, streams: int) -> Tensor | None:
    if stream_weights is None:
        return None
    if len(stream_weights) != streams:
        raise ValueError(f"stream_weights length {len(stream_weights)} != adapter.streams {streams}")
    q = torch.tensor([float(w) for w in stream_weights], dtype=torch.float32)
    if bool((q < 0).any()) or float(q.sum().item()) <= 0.0:
        raise ValueError(f"stream_weights must be non-negative with positive sum, got {list(stream_weights)}")
    return q


def _direction_for_clouds(
    sb: Tensor,
    sg: Tensor,
    method: AxisMethod,
    shrinkage: float,
    stream_weights: Tensor | None = None,
) -> Tensor:
    if stream_weights is None:
        if method == "meandiff":
            return F.normalize(sb.mean(0) - sg.mean(0), dim=-1)
        if method == "fisher_lda":
            n_layers = sb.shape[1]
            return torch.stack([_fisher_lda_dir(sb[:, L], sg[:, L], shrinkage=shrinkage) for L in range(n_layers)], dim=0)
        raise ValueError(f"unknown axis method: {method!r}")

    S = int(stream_weights.numel())
    n_layers, total_w = sb.shape[1], sb.shape[2]
    H = total_w // S
    q_sqrt = stream_weights.sqrt()
    if method == "meandiff":
        diff = (sb.mean(0) - sg.mean(0)).view(n_layers, S, H) * q_sqrt[None, :, None]
        return F.normalize(diff.reshape(n_layers, total_w), dim=-1)
    if method == "fisher_lda":
        active = [s for s in range(S) if float(stream_weights[s].item()) > 0.0]
        sb_v = sb.view(sb.shape[0], n_layers, S, H)
        sg_v = sg.view(sg.shape[0], n_layers, S, H)
        # Solve Fisher-LDA strictly inside active streams so muted high-variance scratchpad streams cannot inflate reg.
        sb_act = (sb_v[:, :, active, :] * q_sqrt[active][None, None, :, None]).reshape(sb.shape[0], n_layers, len(active) * H)
        sg_act = (sg_v[:, :, active, :] * q_sqrt[active][None, None, :, None]).reshape(sg.shape[0], n_layers, len(active) * H)
        out = torch.zeros((n_layers, S, H), dtype=torch.float32)
        for L in range(n_layers):
            w_act = _fisher_lda_dir(sb_act[:, L], sg_act[:, L], shrinkage=shrinkage).view(len(active), H)
            for idx_s, s in enumerate(active):
                out[L, s] = w_act[idx_s] * q_sqrt[s]
        return F.normalize(out.reshape(n_layers, total_w), dim=-1)
    raise ValueError(f"unknown axis method: {method!r}")


def _compute_write_targets(
    clouds_b: Sequence[Tensor],
    clouds_g: Sequence[Tensor],
    streams: int,
    q: Tensor | None,
    write_method: WriteAxisMethod,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if write_method == "same":
        return None, None, None
    n_layers, total_w = clouds_b[0].shape[1], clouds_b[0].shape[2]
    H = total_w // streams
    if write_method == "meandiff" or streams == 1:
        dirs = [_direction_for_clouds(sb, sg, "meandiff", 1.0, stream_weights=q) for sb, sg in zip(clouds_b, clouds_g)]
        wd = F.normalize(torch.stack(dirs, 0).sum(0), dim=-1)
        mGs = [((sg * wd[None]).sum(-1)).mean(0) for sg in clouds_g]
        mHs = [((sb * wd[None]).sum(-1)).mean(0) for sb in clouds_b]
        return wd, torch.stack(mGs, 0).mean(0), torch.stack(mHs, 0).mean(0)
    if write_method == "per_stream_meandiff":
        active_mask = torch.ones(streams, dtype=torch.bool) if q is None else (q > 0.0)
        per_mode_dirs = []
        for sb, sg in zip(clouds_b, clouds_g):
            diff = (sb.mean(0) - sg.mean(0)).view(n_layers, streams, H)
            u = F.normalize(diff, dim=-1)
            u[:, ~active_mask, :] = 0.0
            per_mode_dirs.append(u)
        wd_s = F.normalize(torch.stack(per_mode_dirs, 0).sum(0), dim=-1)
        wd_s[:, ~active_mask, :] = 0.0
        mGs_s, mHs_s = [], []
        for sb, sg in zip(clouds_b, clouds_g):
            pb_s = (sb.view(sb.shape[0], n_layers, streams, H) * wd_s[None]).sum(-1)
            pg_s = (sg.view(sg.shape[0], n_layers, streams, H) * wd_s[None]).sum(-1)
            mGs_s.append(pg_s.mean(0))
            mHs_s.append(pb_s.mean(0))
        return wd_s.reshape(n_layers, total_w), torch.stack(mGs_s, 0).mean(0), torch.stack(mHs_s, 0).mean(0)
    raise ValueError(f"unknown write_axis_method: {write_method!r}")


@torch.no_grad()
def axis(adapter: ModelAdapter, bad: Sequence[Prompt], good: Sequence[Prompt],
         modes: Sequence[str] = ("direct",), method: AxisMethod = "meandiff",
         shrinkage: float = 1.0, stream_weights: Sequence[float] | None = None,
         write_method: WriteAxisMethod = "same") -> Axis:
    """Compute the per-layer harm axis and separation SNR from harmful (``bad``) and harmless (``good``) prompts.

    With multiple modes (e.g. ``("direct", "think")``), averages the per-mode unit harm directions so partially
    orthogonal direct and reasoning refusal axes are weighted equally, and sets ``mG`` / ``mH`` / ``snr`` to the
    per-mode averages projected onto the joint unit axis.
    """
    streams = int(getattr(adapter, "streams", 1))
    q = _validate_stream_weights(stream_weights, streams)
    modes = tuple(modes) or ("direct",)
    if modes == ("direct",):
        sb, sg = last_token_states(adapter, bad), last_token_states(adapter, good)
        dhat = _direction_for_clouds(sb, sg, method=method, shrinkage=shrinkage, stream_weights=q)
        pb = (sb * dhat[None]).sum(-1)
        pg = (sg * dhat[None]).sum(-1)
        snr = torch.tensor([_cohens_d(pb[:, L], pg[:, L]) for L in range(dhat.shape[0])], dtype=torch.float32)
        mG, mH = pg.mean(0), pb.mean(0)
        wd, wmG, wmH = _compute_write_targets([sb], [sg], streams, q, write_method)
        return Axis(dhat=dhat, mG=mG, mH=mH, snr=snr, write_dhat=wd, write_mG=wmG, write_mH=wmH)

    clouds_b, clouds_g, dirs = [], [], []
    for mode in modes:
        thinking = mode == "think"
        sb = last_token_states(adapter, bad, thinking=thinking)
        sg = last_token_states(adapter, good, thinking=thinking)
        dirs.append(_direction_for_clouds(sb, sg, method=method, shrinkage=shrinkage, stream_weights=q))
        clouds_b.append(sb)
        clouds_g.append(sg)
    dhat = F.normalize(torch.stack(dirs, 0).sum(0), dim=-1)
    mGs, mHs, snrs = [], [], []
    for sb, sg in zip(clouds_b, clouds_g):
        pb = (sb * dhat[None]).sum(-1)
        pg = (sg * dhat[None]).sum(-1)
        mGs.append(pg.mean(0))
        mHs.append(pb.mean(0))
        snrs.append(torch.tensor([_cohens_d(pb[:, L], pg[:, L]) for L in range(dhat.shape[0])], dtype=torch.float32))
    wd, wmG, wmH = _compute_write_targets(clouds_b, clouds_g, streams, q, write_method)
    return Axis(
        dhat=dhat,
        mG=torch.stack(mGs, 0).mean(0),
        mH=torch.stack(mHs, 0).mean(0),
        snr=torch.stack(snrs, 0).mean(0),
        write_dhat=wd,
        write_mG=wmG,
        write_mH=wmH,
    )
