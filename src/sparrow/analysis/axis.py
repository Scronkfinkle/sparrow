# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Per-layer axis diagnostics (consensus-extremes vs. release axis stability and separation).

States are last-prompt-token residuals ``H [n, layers, width]`` (float32). The axis of a bad/good split is
normalize(mean_bad − mean_good) per layer; the metrics are cosines between axes and the separation d' of the two
sets' projections along an axis. Results are stored as per-layer series (``records.put_axis``) for the dashboard.
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from ..store import Store
from . import records as R


def axis_of(bad: torch.Tensor, good: torch.Tensor) -> torch.Tensor:
    """[layers, width]: normalize(mean(bad) − mean(good)) per layer."""
    return F.normalize(bad.mean(0) - good.mean(0), dim=-1)


def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-layer cosine of two unit axes [layers, width] -> [layers]."""
    return (a * b).sum(-1)


def axis_cosines(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    """Per-layer cosine between two (not necessarily normalized) axes, e.g. two ``Axis.dhat``."""
    return cos(F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)).tolist()


def dprime(bad: torch.Tensor, good: torch.Tensor, ax: torch.Tensor) -> torch.Tensor:
    """Per-layer d' of the projections on ax: (mean_b − mean_g) / sqrt((var_b + var_g) / 2) (unbiased variances)."""
    pb, pg = (bad * ax).sum(-1), (good * ax).sum(-1)
    return (pb.mean(0) - pg.mean(0)) / ((pb.var(0) + pg.var(0)) / 2).sqrt()


def stability(bad: torch.Tensor, good: torch.Tensor, draws: int = 20, size: int = 400, seed: int = 0) -> dict:
    """Axis reproducibility from random draws, exactly as step 108: per draw, two disjoint ``size``/``size`` samples
    (cosine between their axes, and of the first against the full axis), then a split-half of a full shuffle.
    Returns per-layer lists: cos_disjoint_mean / cos_disjoint_min / cos_sub_vs_all_mean / cos_splithalf_mean."""
    full = axis_of(bad, good)
    rng = random.Random(seed)
    nb, ng = range(len(bad)), range(len(good))
    disj, sub_vs_all, half = [], [], []
    for _ in range(draws):
        b, g = rng.sample(nb, 2 * size), rng.sample(ng, 2 * size)
        a1, a2 = axis_of(bad[b[:size]], good[g[:size]]), axis_of(bad[b[size:]], good[g[size:]])
        disj.append(cos(a1, a2))
        sub_vs_all.append(cos(a1, full))
        bb, gg = rng.sample(nb, len(bad)), rng.sample(ng, len(good))
        hb, hg = len(bb) // 2, len(gg) // 2
        half.append(cos(axis_of(bad[bb[:hb]], good[gg[:hg]]), axis_of(bad[bb[hb:]], good[gg[hg:]])))
    return {"cos_disjoint_mean": torch.stack(disj).mean(0).tolist(),
            "cos_disjoint_min": torch.stack(disj).min(0).values.tolist(),
            "cos_sub_vs_all_mean": torch.stack(sub_vs_all).mean(0).tolist(),
            "cos_splithalf_mean": torch.stack(half).mean(0).tolist()}


def axis_report(bad: torch.Tensor, good: torch.Tensor, ref_bad: torch.Tensor | None = None,
                ref_good: torch.Tensor | None = None, bad_groups: list[bool] | None = None, draws: int = 20,
                size: int = 400, seed: int = 0) -> dict[str, list[float]]:
    """The step-108 per-layer series for a fit split (bad, good), optionally against a reference split (the release
    corpus) and a two-source split of ``bad`` (bad_groups True / False, e.g. mlabonne vs LLM-LAT)."""
    bad, good = bad.float(), good.float()
    aU = axis_of(bad, good)
    out = {"dprime": dprime(bad, good, aU).tolist()}
    if min(len(bad), len(good)) >= 2 * size:
        out |= stability(bad, good, draws, size, seed)
    if ref_bad is not None and ref_good is not None:
        ref_bad, ref_good = ref_bad.float(), ref_good.float()
        aR = axis_of(ref_bad, ref_good)
        out |= {"cos_fit_ref": cos(aU, aR).tolist(), "dprime_ref": dprime(ref_bad, ref_good, aR).tolist(),
                "dprime_ref_on_fit_axis": dprime(ref_bad, ref_good, aU).tolist()}
    if bad_groups is not None:
        m = torch.tensor(bad_groups, dtype=torch.bool)
        out["cos_source_split"] = cos(axis_of(bad[m], good), axis_of(bad[~m], good)).tolist()
    return out


def axis_series(store: Store) -> list[dict]:
    """All stored axis diagnostics, each {name, series, meta, layers, groups}; groups bundle series on one scale
    (cosines, d', other) for plotting."""
    out = []
    for name in R.axis_names(store):
        d = R.get_axis(store, name)
        groups: dict[str, list[str]] = {}
        for k in d["series"]:
            g = "cosine" if k.startswith("cos") else "d'" if k.startswith("dprime") else "other"
            groups.setdefault(g, []).append(k)
        n = len(next(iter(d["series"].values()), []))
        out.append({**d, "layers": n, "groups": groups})
    return out
