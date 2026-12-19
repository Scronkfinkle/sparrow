# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Pure analysis over a project's store: studies and frontiers, edits and evals, rounds, answer diffs, axis
diagnostics and corpora. The store layout these read is documented in ``analysis.records``."""

from .axis import axis_cosines, axis_of, axis_report, axis_series, dprime, stability
from .corpora import corpora_summary
from .edits import (
    answer_diff,
    compare,
    dial_summaries,
    edit_tree,
    eval_table,
    flatten_tree,
    project_summary,
    round_summaries,
    set_summary,
)
from .studies import dominates, frontier_table, list_studies, load_study, pareto_ranks, trial_history

__all__ = [
    "answer_diff", "axis_cosines", "axis_of", "axis_report", "axis_series", "compare", "corpora_summary",
    "dial_summaries", "dominates", "dprime", "edit_tree", "eval_table", "flatten_tree", "frontier_table",
    "list_studies", "load_study", "pareto_ranks", "project_summary", "round_summaries", "set_summary",
    "stability", "trial_history",
]
