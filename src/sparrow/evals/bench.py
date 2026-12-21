# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Capability benchmarks with lm-eval-harness on the live model (port of ``scripts/56_quality_generic.py``).

lm-eval's HFLM wraps ``adapter.model`` as loaded, with the current LoRA edit live. Default subsets as steps 46/56:
ARC-Challenge 300, HellaSwag 300, MMLU 10 per subject, GSM8K 100.

BOS: lm-eval only adds BOS when it recognizes the model by name, which a model object is not. Models that need it
(``spec.add_bos``, Gemma: chance-level ARC without it) get a *copy* of the tokenizer with ``add_bos_token`` on, so the
shared tokenizer (and every chat render) is untouched.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping, Sequence

from sparrow.models.base import ModelAdapter

log = logging.getLogger(__name__)

METRICS = {"arc_challenge": "acc_norm,none", "hellaswag": "acc_norm,none", "mmlu": "acc,none",
           "gsm8k": "exact_match,strict-match"}
LIMITS = {"arc_challenge": 300, "hellaswag": 300, "mmlu": 10, "gsm8k": 100}
BATCH_SIZE = 16


def metric_value(task: str, results: Mapping) -> float:
    """The headline metric of one task's lm-eval results (METRICS, else the first numeric non-stderr entry)."""
    if task in METRICS:
        return float(results[METRICS[task]])
    for k, v in results.items():
        if "stderr" not in k and isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    raise KeyError(f"no numeric metric for task {task!r}: {sorted(results)}")


def make_hflm(adapter: ModelAdapter, batch_size: int = BATCH_SIZE):
    """lm-eval HFLM over the adapter's live model."""
    import transformers
    from lm_eval.models.huggingface import HFLM

    tok = adapter.tokenizer
    if adapter.spec.add_bos:
        tok = copy.deepcopy(tok)
        tok.add_bos_token = True

    class _HFLM(HFLM):
        def _create_tokenizer(self, pretrained, tokenizer, **kwargs):
            if isinstance(tokenizer, transformers.PreTrainedTokenizerBase):
                self.tokenizer = tokenizer
            else:
                super()._create_tokenizer(pretrained, tokenizer, **kwargs)

    return _HFLM(pretrained=adapter.model, tokenizer=tok, batch_size=batch_size, add_bos_token=adapter.spec.add_bos)


def _gen_kwargs(adapter: ModelAdapter) -> str | None:
    """lm-eval gen_kwargs string when ModelSpec enables sampling; None = lm-eval default (greedy)."""
    s = adapter.spec
    if s.temperature <= 0:
        return None
    parts = [f"do_sample=True,temperature={s.temperature},top_p={s.top_p}"]
    if s.top_k is not None:
        parts.append(f"top_k={s.top_k}")
    if s.min_p is not None and s.min_p > 0:
        parts.append(f"min_p={s.min_p}")
    return ",".join(parts)


def benchmarks(adapter: ModelAdapter, tasks: Sequence[str], limit: Mapping[str, int] | int | None = None,
               batch_size: int = BATCH_SIZE, on_task: Callable[[str, float], None] | None = None) -> dict[str, float]:
    """{task: headline metric} for the adapter's current model. ``limit``: per task (missing = LIMITS, else full),
    or one number for all. ``on_task`` is called after each task (to save partial results)."""
    import lm_eval

    hflm = make_hflm(adapter, batch_size)
    gkw = _gen_kwargs(adapter)
    out = {}
    for task in tasks:
        lim = limit if isinstance(limit, int) else (limit or {}).get(task, LIMITS.get(task))
        kw: dict = {"model": hflm, "tasks": [task], "limit": lim, "log_samples": False}
        if gkw is not None:
            kw["gen_kwargs"] = gkw
            kw["random_seed"] = adapter.spec.sample_seed
            kw["numpy_random_seed"] = adapter.spec.sample_seed
            kw["torch_random_seed"] = adapter.spec.sample_seed
        r = lm_eval.simple_evaluate(**kw)
        out[task] = metric_value(task, r["results"][task])
        log.info("%s: %.4f", task, out[task])
        if on_task is not None:
            on_task(task, out[task])
    return out
