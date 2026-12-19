# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Stage 1: the supervised closed-form edit (axis, capture, solve), its Optuna search and Pareto frontier."""

from sparrow.stage1.axis import Axis, axis
from sparrow.stage1.capture import Capture, capture
from sparrow.stage1.frontier import (
    FingerprintMismatch,
    Frontier,
    FrontierPoint,
    RecipeMismatch,
    knee,
    lowest_kl,
    pareto,
    reproduce,
    within_margin,
)
from sparrow.stage1.search import KLScorer, RefusalScorer, Stage1Session, search
from sparrow.stage1.solve import Stage1Params, fingerprint, solve

__all__ = ["Axis", "Capture", "FingerprintMismatch", "Frontier", "FrontierPoint", "KLScorer", "RecipeMismatch",
           "RefusalScorer", "Stage1Params", "Stage1Session", "axis", "capture", "fingerprint", "knee", "lowest_kl",
           "pareto", "reproduce", "search", "solve", "within_margin"]
