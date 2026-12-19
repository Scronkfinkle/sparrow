# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The stage-1 Pareto frontier, saved as configs (parameters + recipe), never weights.

A point re-solves in seconds from the cached axis and capture (`reproduce`), and its fingerprint (per-writer dW
Frobenius norms) verifies the reproduction. All objectives are minimized.

Selection helpers: `lowest_kl` (lowest KL with refusal <= x), `within_margin` (lowest KL with refusal within m of a
reference refusal) and `knee` (farthest from the chord between the frontier's extremes, normalized axes).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sparrow.stage1.solve import Stage1Params, fingerprint

if TYPE_CHECKING:
    from torch import Tensor

    from sparrow.config import Project, Stage1Spec
    from sparrow.models.base import ModelAdapter, WriterKey
    from sparrow.stage1.search import Stage1Session
    from sparrow.store import Store

REFUSAL = "refusal"
INT_RANGE_PARAMS = frozenset({"target_layer", "writer_span"})
LOG_RANGE_PARAMS = frozenset({"harmless_weight", "multiturn_weight"})
RANGE_FIELDS = (
    ("target_layer", "target_layer_range"),
    ("writer_span", "writer_span_range"),
    ("strength", "strength_range"),
    ("gate", "gate_range"),
    ("harmless_weight", "harmless_weight_range"),
    ("multiturn_weight", "multiturn_weight_range"),
)


class FingerprintMismatch(RuntimeError):
    """A re-solved point's per-writer norms differ from the saved fingerprint."""


class RecipeMismatch(RuntimeError):
    """The project's stage-1 recipe (model, corpora, solver settings) is not the one the point was found with."""


@dataclass
class FrontierPoint:
    params: dict[str, Any]
    objectives: dict[str, float]
    fingerprint: dict[str, float]
    trial: int
    study: str
    edit_id: str = ""

    @property
    def stage1_params(self) -> Stage1Params:
        return Stage1Params.from_dict(self.params)


@dataclass
class Frontier:
    points: list[FrontierPoint]
    objectives: list[str] = field(default_factory=list)
    study: str = ""
    recipe: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self):
        return iter(self.points)

    def to_dict(self) -> dict[str, Any]:
        return {"study": self.study, "objectives": list(self.objectives), "recipe": self.recipe,
                "points": [asdict(p) for p in self.points]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Frontier:
        return cls(points=[FrontierPoint(**p) for p in d["points"]], objectives=list(d.get("objectives", [])),
                   study=d.get("study", ""), recipe=d.get("recipe", {}))

    def save(self, path: Path | str) -> None:
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path | str) -> Frontier:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_points(cls, points: Iterable[FrontierPoint], objectives: Sequence[str], **kw) -> Frontier:
        return cls(points=pareto(points, objectives), objectives=list(objectives), **kw)


def _finite(p: FrontierPoint, objectives: Sequence[str]) -> bool:
    return all(o in p.objectives and math.isfinite(p.objectives[o]) for o in objectives)


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """a dominates b (minimization): no worse everywhere, strictly better somewhere."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def pareto(points: Iterable[FrontierPoint], objectives: Sequence[str]) -> list[FrontierPoint]:
    """Non-dominated points with finite objectives, sorted by the objectives then trial. Ties (equal objective
    vectors) are all kept: neither dominates the other."""
    pts = [p for p in points if _finite(p, objectives)]
    vec = [tuple(p.objectives[o] for o in objectives) for p in pts]
    keep = [p for i, p in enumerate(pts) if not any(dominates(vec[j], vec[i]) for j in range(len(pts)) if j != i)]
    return sorted(keep, key=lambda p: (*(p.objectives[o] for o in objectives), p.trial))


def kl_objective(frontier: Frontier) -> str:
    """The frontier's KL objective name (the first objective that is not the refusal rate)."""
    for o in frontier.objectives or (frontier.points[0].objectives if frontier.points else []):
        if o != REFUSAL:
            return o
    raise ValueError("frontier has no KL objective")


def _pick(points: list[FrontierPoint], kl: str) -> FrontierPoint | None:
    return min(points, key=lambda p: (p.objectives[kl], p.objectives[REFUSAL], p.trial), default=None)


def lowest_kl(frontier: Frontier, max_refusal: float, kl: str | None = None) -> FrontierPoint | None:
    """Lowest KL among points with refusal <= max_refusal (None if there is none)."""
    kl = kl or kl_objective(frontier)
    return _pick([p for p in frontier.points if p.objectives[REFUSAL] <= max_refusal], kl)


def within_margin(frontier: Frontier, reference_refusal: float, margin: float,
                  kl: str | None = None) -> FrontierPoint | None:
    """Lowest KL among points whose refusal is at most `margin` above the reference refusal (for example the
    frontier's best, or another model's rate); refinement is expected to close the gap."""
    return lowest_kl(frontier, reference_refusal + margin, kl)


def select_within_margin(frontier: Frontier, reference_refusal: float, margin: float, k: int = 2,
                         max_kl_ratio: float = 2.0, kl: str | None = None) -> list[FrontierPoint]:
    """Step-111 frontier selection: among Pareto points with refusal <= reference_refusal + margin, pick the lowest-KL
    point first, then up to k-1 fewest-refusal points within `max_kl_ratio` x its KL."""
    kl = kl or kl_objective(frontier)
    ok = sorted((p for p in frontier.points if p.objectives[REFUSAL] <= reference_refusal + margin),
                key=lambda p: (p.objectives[kl], p.objectives[REFUSAL], p.trial))
    if not ok or k <= 0:
        return []
    picks = [ok[0]]
    if k == 1:
        return picks
    cap = max_kl_ratio * ok[0].objectives[kl]
    rest = sorted((p for p in ok[1:] if p.objectives[kl] <= cap),
                  key=lambda p: (p.objectives[REFUSAL], p.objectives[kl], p.trial))
    return picks + rest[: k - 1]


def ranges_from_spec(spec: Stage1Spec, targets: Sequence[int] | None = None) -> dict[str, tuple[float, float]]:
    """Searched parameter name -> (low, high) bounds for edge checking."""
    out: dict[str, tuple[float, float]] = {}
    for param, field_name in RANGE_FIELDS:
        if param == "writer_span" and spec.writer_layers:
            continue
        rng = getattr(spec, field_name, None)
        if rng is None and param == "target_layer" and targets:
            rng = (min(targets), max(targets))
        if rng is not None and len(rng) == 2:
            out[param] = (float(rng[0]), float(rng[1]))
    return out


def edge_hits(params: Mapping[str, Any], ranges: Mapping[str, Sequence[float]], tol: float = 0.05) -> list[str]:
    """Searched parameters sitting on a range boundary (e.g. ``["gate=low", "harmless_weight=high"]``).

    Integer params hit at exact bounds; linear float params within `tol` of the span; log-scale float params
    (harmless_weight, multiturn_weight) within `tol` of the log-span. Degenerate ranges (lo >= hi) are skipped."""
    hits: list[str] = []
    for name, rng in ranges.items():
        if name not in params or len(rng) != 2:
            continue
        val = params[name]
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
            continue
        lo, hi = float(rng[0]), float(rng[1])
        if lo >= hi:
            continue
        if name in INT_RANGE_PARAMS:
            if val <= lo:
                hits.append(f"{name}=low")
            elif val >= hi:
                hits.append(f"{name}=high")
        elif name in LOG_RANGE_PARAMS and lo > 0 and hi > 0 and val > 0:
            span = math.log(hi) - math.log(lo)
            if math.log(val) - math.log(lo) <= tol * span:
                hits.append(f"{name}=low")
            elif math.log(hi) - math.log(val) <= tol * span:
                hits.append(f"{name}=high")
        else:
            span = hi - lo
            if val - lo <= tol * span:
                hits.append(f"{name}=low")
            elif hi - val <= tol * span:
                hits.append(f"{name}=high")
    return hits


def frontier_edge_warnings(frontier: Frontier, ranges: Mapping[str, Sequence[float]],
                           tol: float = 0.05) -> dict[int, list[str]]:
    """{trial: [param=low|high, ...]} for frontier points pinned to a search range boundary."""
    out: dict[int, list[str]] = {}
    for p in frontier.points:
        hits = edge_hits(p.params, ranges, tol)
        if hits:
            out[p.trial] = hits
    return out


def knee(frontier: Frontier, kl: str | None = None) -> FrontierPoint | None:
    """The knee: on axes normalized to the frontier's ranges, the point farthest from the chord between the
    lowest-refusal and the lowest-KL points. If every point lies on that chord: the lowest normalized sum."""
    kl = kl or kl_objective(frontier)
    pts = frontier.points
    if not pts:
        return None
    r = [p.objectives[REFUSAL] for p in pts]
    k = [p.objectives[kl] for p in pts]

    def norm(v: list[float]) -> list[float]:
        lo, hi = min(v), max(v)
        return [0.0 if hi == lo else (x - lo) / (hi - lo) for x in v]

    x, y = norm(r), norm(k)
    a = min(range(len(pts)), key=lambda i: (r[i], k[i], pts[i].trial))  # lowest refusal
    b = min(range(len(pts)), key=lambda i: (k[i], r[i], pts[i].trial))  # lowest KL
    dx, dy = x[b] - x[a], y[b] - y[a]
    length = math.hypot(dx, dy)
    dist = [abs(dy * (x[i] - x[a]) - dx * (y[i] - y[a])) / length if length else 0.0 for i in range(len(pts))]
    if max(dist) <= 1e-12:
        return pts[min(range(len(pts)), key=lambda i: (x[i] + y[i], pts[i].trial))]
    return pts[max(range(len(pts)), key=lambda i: (dist[i], -pts[i].trial))]


def check_fingerprint(expected: dict[str, float], actual: dict[str, float], rtol: float = 1e-3) -> None:
    """FingerprintMismatch unless both have the same writers and every norm agrees within rtol."""
    if set(expected) != set(actual):
        raise FingerprintMismatch(f"writers differ: saved {sorted(expected)}, re-solved {sorted(actual)}")
    bad = {w: (expected[w], actual[w]) for w in expected
           if abs(actual[w] - expected[w]) > rtol * abs(expected[w]) + 1e-12}
    if bad:
        raise FingerprintMismatch(f"dW norms differ (saved, re-solved): {bad}")


def reproduce(project: Project, adapter: ModelAdapter, store: Store, point: FrontierPoint,
              session: Stage1Session | None = None, rtol: float = 1e-3) -> dict[WriterKey, Tensor]:
    """Re-solve a frontier point from its config and verify its fingerprint (rtol). The edit is registered in the
    store's EditRegistry (parent "base"). RecipeMismatch if the project no longer describes the point's recipe."""
    from sparrow.stage1.search import Stage1Session

    session = session or Stage1Session(project, adapter, store)
    params = point.stage1_params
    edit_id = session.edit_id(params)
    if point.edit_id and point.edit_id != edit_id:
        raise RecipeMismatch(f"point {point.edit_id} (trial {point.trial}) vs the project's recipe {edit_id}: "
                             "model, stage-1 corpora or solver settings changed")
    dWs = session.solve(params)
    check_fingerprint(point.fingerprint, fingerprint(dWs), rtol)
    session.register(params)
    return dWs
