# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Evaluations: KL (first-token, response, multi-turn), refusal suites, benchmarks, and the per-edit suite.

The multi-turn check lives in ``sparrow.evals.multiturn`` (``multiturn``, ``multiturn_kl``); it is not re-exported, so
the submodule name stays the module."""

from sparrow.evals.kl import (
    ResponseReference,
    as_prompts,
    build_first_reference,
    build_response_reference,
    first_reference,
    first_token_kl,
    kl_first,
    kl_response,
    load_research_reference,
    per_prompt_kl,
    response_reference,
)
from sparrow.evals.refusal import cached_generate, refusal_set, refusal_suite

__all__ = ["ResponseReference", "as_prompts", "build_first_reference", "build_response_reference", "cached_generate",
           "first_reference", "first_token_kl", "kl_first", "kl_response", "load_research_reference", "per_prompt_kl",
           "refusal_set", "refusal_suite", "response_reference"]
