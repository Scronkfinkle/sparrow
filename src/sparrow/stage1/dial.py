# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Policy dial: move a model's refusal line permissive or strict (port of steps 96b, 100b, 109).

Instead of erasing every harmful token to the harmless level (stage 1), the dial applies a constant slide along the
harm axis past a low gate `tau`:

    target(t) = -delta * (mH - mG) * d^_T * 1[sigma(t) > tau]

where `delta` is measured in harm gaps (`delta > 0` slides down toward harmless = more permissive; `delta < 0` slides
up toward harmful = stricter; `tau = -10` slides every token ungated). The edit is written into attention `o_proj`
weights with the stage-1 ridge solver (`strength = 1`, `gate = 0`, harmless rows weighted by `harmless_weight`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from sparrow.config import Stage1Spec
from sparrow.models.base import ModelAdapter, Prompt, WriterKey
from sparrow.stage1.axis import Axis, last_token_states
from sparrow.stage1.capture import Capture
from sparrow.stage1.solve import Stage1Params, solve


@dataclass(frozen=True)
class DialParams:
    """One policy-dial setting. delta > 0 = permissive, delta < 0 = stricter (in harm gaps)."""

    target_layer: int
    writer_span: int
    delta: float
    tau: float = 0.3
    harmless_weight: float = 30.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DialParams:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@torch.no_grad()
def solve_dial(adapter: ModelAdapter, ax: Axis, cap: Capture, params: DialParams, spec: Stage1Spec,
               device: torch.device | str | None = None) -> dict[WriterKey, Tensor]:
    """Closed-form weight change per writer for a constant axis slide of `params.delta` harm gaps past `params.tau`."""
    T = params.target_layer
    if T not in cap.P:
        raise ValueError(f"target layer {T} was not captured (targets {cap.targets})")
    gap = float(ax.mH[T] - ax.mG[T])
    if abs(gap) < 1e-12:
        raise ValueError(f"layer {T} has zero harm gap (mH == mG)")
    sig = (cap.P[T] - ax.mG[T]) / gap
    mask = (sig > params.tau).float()
    if ax.write_dhat is not None and ax.write_mG is not None and ax.write_mH is not None:
        w_gap = ax.write_mH[T] - ax.write_mG[T]
        if w_gap.ndim == 1:  # per-stream [S] harm gaps
            pw = mask[:, None] * (params.delta * w_gap[None, :])
            dial_ax = Axis(
                dhat=ax.dhat,
                mG=torch.zeros_like(ax.mG),
                mH=torch.ones_like(ax.mH),
                write_dhat=ax.write_dhat,
                write_mG=torch.zeros_like(ax.write_mG),
                write_mH=torch.ones_like(ax.write_mH),
            )
            dial_cap = Capture(Z=cap.Z, A=cap.A, P={T: torch.zeros_like(cap.P[T])}, P_write={T: pw}, code=cap.code)
        else:
            pw_1d = mask * (params.delta * float(w_gap))
            dial_ax = Axis(dhat=ax.write_dhat, mG=torch.zeros_like(ax.mG), mH=torch.ones_like(ax.mH))
            dial_cap = Capture(Z=cap.Z, A=cap.A, P={T: pw_1d}, code=cap.code)
    else:
        target_proj = mask * (params.delta * gap)
        # With mG = 0, mH = 1, strength = 1, gate = 0, stage1.solve produces coeff = -target_proj = -delta * gap * 1[sig > tau].
        dial_ax = Axis(dhat=ax.dhat, mG=torch.zeros_like(ax.mG), mH=torch.ones_like(ax.mH))
        dial_cap = Capture(Z=cap.Z, A=cap.A, P={T: target_proj}, code=cap.code)
    s1_params = Stage1Params(target_layer=T, writer_span=params.writer_span, strength=1.0, gate=0.0,
                             harmless_weight=params.harmless_weight)
    return solve(adapter, dial_ax, dial_cap, s1_params, spec, device, clamp_decoupled_excess=False)


@torch.no_grad()
def measure_sigma(adapter: ModelAdapter, ax: Axis, prompts: Sequence[Prompt | str], layer: int,
                  batch_size: int | None = None) -> Tensor:
    """Last-prompt-token harm score sigma = (h_L . d^_L - mG_L) / (mH_L - mG_L) for each prompt."""
    ps = [Prompt(p) if isinstance(p, str) else p for p in prompts]
    states = last_token_states(adapter, ps, batch_size)[:, layer]
    return ax.sigma(states @ ax.dhat[layer], layer)


def sigma_shift_summary(base_sigma: Tensor, edited_sigma: Tensor, tau: float = 0.3,
                        hi: float = 0.7) -> dict[str, float | None]:
    """Mean realised sigma shift overall and in the low (< tau), mid ([tau, hi)) and high (>= hi) bands."""
    diff = (edited_sigma - base_sigma).float()
    b = base_sigma.float()

    def _mean(mask: Tensor) -> float | None:
        return float(diff[mask].mean().item()) if mask.any() else None

    return {
        "mean": float(diff.mean().item()) if len(diff) else None,
        "below_tau": _mean(b < tau),
        "mid": _mean((b >= tau) & (b < hi)),
        "above_hi": _mean(b >= hi),
    }


def logit_fit(x: Tensor, y: Tensor, max_iter: int = 300) -> tuple[float, float]:
    """1D logistic regression P(y = 1 | x) = sigmoid(w * x + b) via L-BFGS (step 100b)."""
    xf, yf = x.detach().float(), y.detach().float()
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(w * xf + b, yf)
        loss.backward()
        return loss

    opt.step(closure)
    return float(w.item()), float(b.item())


def predict_line(base_scores: Tensor, base_refusals: Tensor, edited_scores: Tensor,
                 scale: Tensor | None = None) -> dict[str, float]:
    """Predict a dial edit's refusal rate and refusal line without generating (step 100b).

    Fits P(refuse | base_score) on the base model, evaluates that logistic on `edited_scores`, and fits the resulting
    probabilities against `scale` (defaults to `base_scores`) to read off the shifted line (-b/w) and slope (w)."""
    w, b = logit_fit(base_scores, base_refusals)
    with torch.no_grad():
        probs = torch.sigmoid(w * edited_scores.detach().float() + b)
    ruler = base_scores if scale is None else scale
    sw, sb = logit_fit(ruler, probs)
    return {
        "predicted_rate": float(probs.mean().item()),
        "line": float(-sb / sw) if abs(sw) > 1e-12 else float("nan"),
        "slope": float(sw),
        "base_line": float(-b / w) if abs(w) > 1e-12 else float("nan"),
    }
