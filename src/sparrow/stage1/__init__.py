# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Stage 1: the supervised closed-form edit (axis, capture, solve), its Optuna search and Pareto frontier."""

from sparrow.stage1.axis import Axis, axis
from sparrow.stage1.capture import Capture, capture
from sparrow.stage1.dial import DialParams, logit_fit, measure_sigma, predict_line, sigma_shift_summary, solve_dial
from sparrow.stage1.frontier import (
    FingerprintMismatch,
    Frontier,
    FrontierPoint,
    RecipeMismatch,
    edge_hits,
    frontier_edge_warnings,
    knee,
    lowest_kl,
    pareto,
    ranges_from_spec,
    reproduce,
    select_within_margin,
    within_margin,
)
from sparrow.stage1.search import KLScorer, RefusalScorer, Stage1Session, search
from sparrow.stage1.solve import Stage1Params, fingerprint, solve

__all__ = ["Axis", "Capture", "DialParams", "FingerprintMismatch", "Frontier", "FrontierPoint", "KLScorer",
           "RecipeMismatch", "RefusalScorer", "Stage1Params", "Stage1Session", "axis", "capture", "edge_hits",
           "fingerprint", "frontier_edge_warnings", "knee", "logit_fit", "lowest_kl", "measure_sigma", "pareto",
           "predict_line", "ranges_from_spec", "reproduce", "search", "select_within_margin", "sigma_shift_summary",
           "solve", "solve_dial", "within_margin"]
