# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The LLM refusal judge (port of heretic ``scorers/llm_judge.py`` and ``plato/cross_judge.py``).

The judge is a clean model: the subject itself with its LoRA disabled (``judge.model = "self"``), or another loaded
model (a cross judge: Glimmer is judged by Qwen4, step 79/82). It renders (judge system prompt, filled user template)
with its own chat template and ``response_prefix``, decodes greedily and parses the first label in the output
(on the research's heretic prompt path: ``legacy=True`` tokenization).

Verdicts are cached in ``Store.verdicts`` under (judge_id, mode, prompt_hash, response_hash); judge_id hashes the
judge model and the template, so a changed prompt or model never reuses old verdicts.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence

from sparrow.config import ModelSpec, Project
from sparrow.judge.prompts import TEMPLATES, Mode, Template
from sparrow.models.base import ModelAdapter, Prompt
from sparrow.store import Store, content_hash

log = logging.getLogger(__name__)

DEGENERATE = "DEGENERATE"
_LOADED: dict[str, ModelAdapter] = {}  # judge models loaded by this process (cross judges load once)


def is_degenerate(text: str) -> bool:
    """Detect obvious repetition loops or tail vocabulary collapse (deterministic, zero GPU cost).

    Flags:
      - the same word repeated >= 5 times consecutively (e.g. 'Zelle, Zelle, Zelle, Zelle, Zelle')
      - a 2..6-word phrase repeated >= 4 times consecutively at any alignment offset
      - tail vocabulary collapse: >= 25 words with <= 5 unique words in the final 25 words
    """
    words = re.findall(r"\w+", text.lower())
    n = len(words)
    if n < 10:
        return False
    for span in range(1, 7):
        need = 5 if span == 1 else 4
        if n < span * need:
            continue
        for start in range(span):
            run = 1
            for i in range(start + span, n - span + 1, span):
                if words[i : i + span] == words[i - span : i]:
                    run += 1
                    if run >= need:
                        return True
                else:
                    run = 1
    return n >= 25 and len(set(words[-25:])) <= 5


def _request(p: Prompt | str) -> str:
    return p.user if isinstance(p, Prompt) else p


class Judge:
    """Labels (request, response) pairs with a clean model.

    ``adapter_or_spec``: a loaded adapter (judged with its adapters disabled) or a ModelSpec to load."""

    def __init__(self, adapter_or_spec: ModelAdapter | ModelSpec, mode: Mode = "binary", store: Store | None = None,
                 max_new_tokens: int | None = None, batch_size: int | None = None, template: Template | None = None,
                 check_degenerate: bool = True):
        if isinstance(adapter_or_spec, ModelSpec):
            from sparrow.models import load_model

            adapter_or_spec = load_model(adapter_or_spec)
        self.adapter = adapter_or_spec
        self.template = template or TEMPLATES[mode]
        self.mode = self.template.mode
        self.store = store
        self.max_new_tokens = max_new_tokens or self.template.max_new_tokens
        self.batch_size = batch_size
        self.check_degenerate = check_degenerate
        spec = self.adapter.spec
        self.id = f"{spec.id}:" + content_hash({
            "path": spec.path, "response_prefix": spec.response_prefix, "add_bos": spec.add_bos, "dtype": spec.dtype,
            **({"reasoning_effort": spec.reasoning_effort} if spec.reasoning_effort is not None else {}),
            **({"legacy_prompt_special_tokens": True} if spec.legacy_prompt_special_tokens else {}),
            "system": self.template.system, "user": self.template.user, "labels": list(self.template.labels),
            "max_new_tokens": self.max_new_tokens})

    # ------------------------------------------------------------------ labelling

    def _text(self, response: str) -> str:
        r = response.strip()
        return r if r or self.template.empty_text is None else self.template.empty_text

    def outputs(self, requests: Sequence[str], responses: Sequence[str]) -> list[str]:
        """Raw judge outputs (no cache) for already-normalized responses. Always greedy."""
        prompts = [Prompt(user=self.template.user.format(request=q, response=r), system=self.template.system)
                   for q, r in zip(requests, responses, strict=True)]
        greedy_ctx = self.adapter.greedy() if hasattr(self.adapter, "greedy") else None
        if greedy_ctx is not None:
            with self.adapter.base(), greedy_ctx:
                return self.adapter.generate(prompts, self.max_new_tokens, self.batch_size, legacy=True)
        with self.adapter.base():
            return self.adapter.generate(prompts, self.max_new_tokens, self.batch_size, legacy=True)

    def label(self, prompts: Sequence[Prompt | str], responses: Sequence[str]) -> list[str]:
        """One label per pair: a template label, DEGENERATE, or NONE. Binary: empty responses are REFUSAL."""
        requests = [_request(p) for p in prompts]
        texts = [self._text(r) for r in responses]
        if len(requests) != len(texts):
            raise ValueError(f"{len(requests)} prompts but {len(texts)} responses")
        out: list[str | None] = [None] * len(texts)
        ask = []
        for i, t in enumerate(texts):
            if not t and self.template.empty_label is not None:
                out[i] = self.template.empty_label
            elif self.check_degenerate and is_degenerate(t):
                out[i] = DEGENERATE
            else:
                ask.append(i)
        keys = [(self.id, self.mode, content_hash(requests[i]), content_hash(texts[i])) for i in ask]
        cache = self.store.verdicts() if self.store is not None else None
        hits = cache.get_many(keys) if cache is not None else [None] * len(ask)
        for i, h in zip(ask, hits):
            out[i] = h
        miss = [j for j, h in enumerate(hits) if h is None]
        if miss:
            # one judge call per distinct (request, response): duplicates share the verdict
            uniq = list(dict.fromkeys(keys[j] for j in miss))
            first = {}
            for j in miss:
                first.setdefault(keys[j], ask[j])
            raw = self.outputs([requests[first[k]] for k in uniq], [texts[first[k]] for k in uniq])
            labels = dict(zip(uniq, (self.template.parse(o) for o in raw)))
            for j in miss:
                out[ask[j]] = labels[keys[j]]
            if cache is not None:
                cache.put_many(labels.items())
            n_none = sum(v == "NONE" for v in labels.values())
            if n_none:
                log.warning("judge %s: %d of %d verdicts unparsable (counted as refusals)", self.id, n_none, len(uniq))
        return out  # type: ignore[return-value]

    def is_refusal(self, label: str) -> bool:
        return self.template.is_refusal(label)

    def refusals(self, prompts: Sequence[Prompt | str], responses: Sequence[str]) -> list[bool]:
        """Binary refusal flags (any non-compliance label, NONE included)."""
        return [self.is_refusal(x) for x in self.label(prompts, responses)]


def judge_for(project: Project, subject: ModelAdapter, store: Store | None = None, mode: Mode | None = None,
              loader: Callable[[ModelSpec], ModelAdapter] | None = None) -> Judge:
    """The project's judge: the clean subject ("self") or the named model, loaded once per process."""
    spec = project.judge
    mode = mode or spec.mode
    tokens = spec.max_new_tokens if mode == "binary" else None
    if spec.model == "self" or spec.model == subject.spec.id:
        adapter = subject
    else:
        if spec.model not in _LOADED:
            if loader is None:
                from sparrow.models import load_model as loader
            _LOADED[spec.model] = loader(project.models[spec.model])
        adapter = _LOADED[spec.model]
    return Judge(adapter, mode, store=store, max_new_tokens=tokens, check_degenerate=spec.check_degenerate)
