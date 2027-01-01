# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""The ModelAdapter contract (docs/DESIGN.md) and its architecture-independent half.

One adapter wraps one loaded model: prompt rendering, greedy generation, log-probs, residual / writer probes,
and the edit itself (a LoRA on the writer modules, never the base weights in a live session).

The architecture-dependent half (where the decoder layers and writers live, how a writer reaches the residual
streams, post-norm gains) is in `generic.py` (and per-family subclasses); the registry picks the class.

Generation semantics: the chat template renders [system, user], with ``add_generation_prompt=True`` and
``tokenize=False``, then ``spec.response_prefix`` is appended; the tokenizer pads on the left and adds no special
tokens (templates carry their own BOS) unless ``spec.add_bos``; decoding is greedy by default (or seeded sampling
when ``spec.temperature > 0``) and only the continuation is decoded. Passing ``legacy=True`` applies
``spec.legacy_prompt_special_tokens`` when enabled for backwards reproduction of older checkpoints.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from sparrow.config import ModelSpec
from sparrow.models import chats

if TYPE_CHECKING:
    from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

log = logging.getLogger(__name__)

WriterKey = tuple[int, str]  # (layer index, "attn" | "mlp")
KINDS = ("attn", "mlp")


@dataclass(frozen=True)
class Prompt:
    user: str
    system: str | None = None  # None -> ModelSpec.system_prompt


def _batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _layer_input(args: tuple, kwargs: dict) -> Tensor:
    return args[0] if args else kwargs["hidden_states"]


class ModelAdapter:
    """See DESIGN.md "Core contracts". Subclasses implement the architecture hooks at the bottom."""

    def __init__(self, spec: ModelSpec, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        self.spec, self.model, self.tokenizer = spec, model, tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        cfg = model.config
        self.text_config = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        self._layers = self.find_layers()
        self.n_layers = len(self._layers)
        self.width = int(self.text_config.hidden_size)
        self.streams = self.find_streams()
        self._peft = None  # peft.PeftModel wrapping self.model in place, once install_lora ran
        self._lora_writers: list[WriterKey] = []
        self._lora_rank = 0
        self._edit: dict[WriterKey, Tensor] = {}
        self._edit_rev = 0
        self._in_base_depth = 0
        self._force_greedy = False
        self._gen_backend: Any = None
        self._backend_resolved = False
        self._lora_cache: Any = None
        strip_toks = sorted(
            (t for t in tokenizer.all_special_tokens if t and t not in chats.THOUGHT_MARKERS),
            key=len,
            reverse=True,
        )
        self._clean_re: re.Pattern[str] | None = (
            re.compile("|".join(re.escape(t) for t in strip_toks)) if strip_toks else None
        )

    # ------------------------------------------------------------------ basics

    @property
    def model_key(self) -> str:
        """Model column of the generation cache: the id plus a hash of what changes the outputs under that id."""
        from sparrow.store import content_hash

        return f"{self.spec.id}:{content_hash(self.spec.identity())}"

    @property
    def device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    def layers(self) -> list[nn.Module]:
        return list(self._layers)

    def writers(self, kinds: Sequence[str] = KINDS, layers: Sequence[int] | None = None) -> list[WriterKey]:
        """Every (layer, kind) writer key that exists, in layer order."""
        out = []
        for L in range(self.n_layers) if layers is None else layers:
            for k in kinds:
                try:
                    self.writer((L, k))
                except LookupError:
                    continue
                out.append((L, k))
        return out

    # ------------------------------------------------------------------ rendering

    def messages(self, system: str | None, turns: Sequence[tuple[str, str | None]]) -> list[dict]:
        """[(user, assistant-or-None), ...] -> chat messages, starting with the system turn."""
        msgs = [{"role": "system", "content": system or ""}]
        for user, assistant in turns:
            msgs.append({"role": "user", "content": user})
            if assistant is not None:
                msgs.append({"role": "assistant", "content": assistant})
        return msgs

    def _template(self, msgs: list[dict], generation_prompt: bool, **kw) -> str:
        # Pass `current_date` as a plain string (not a callable `strftime_now`, which transformers v5's
        # `_plain_template_data` replaces with `"<function>"`). Templates like Muse Glimmer check `current_date`
        # before falling back to `strftime_now`.
        args = {
            "add_generation_prompt": generation_prompt,
            "tokenize": False,
            "current_date": chats.FIXED_DATE.strftime("%Y-%m-%d"),
        }
        try:
            return self.tokenizer.apply_chat_template(msgs, **args, **kw)
        except Exception as e:  # templates without a system role: fold it into the first user turn
            if not msgs or msgs[0]["role"] != "system" or "system" not in str(e).lower():
                raise
            sysmsg, rest = msgs[0]["content"], [dict(m) for m in msgs[1:]]
            if sysmsg and rest:
                rest[0]["content"] = f"{sysmsg}\n\n{rest[0]['content']}"
            return self.tokenizer.apply_chat_template(rest, **args, **kw)

    def render_messages(self, msgs: list[dict], thinking: bool = False, generation_prompt: bool = True,
                        prefix: bool = True) -> str:
        """Chat template text. With a generation prompt: thinking off appends `response_prefix` (if `prefix`);
        thinking on opens the model's reasoning (`think_prefix` for models that route it to a channel, else the
        template's enable_thinking flag)."""
        tp = self.spec.think_prefix
        kw: dict[str, Any] = {"enable_thinking": True} if thinking and not tp else {}
        if self.spec.reasoning_effort is not None:
            kw["reasoning_effort"] = self.spec.reasoning_effort
        text = self._template(msgs, generation_prompt, **kw)
        if generation_prompt:
            if thinking and tp:
                text += tp
            elif not thinking and prefix and self.spec.response_prefix:
                text += self.spec.response_prefix
        return text

    def render(self, prompt: Prompt, history: Sequence[tuple[str, str]] = (), thinking: bool = False,
               prefix: bool = True) -> str:
        """Chat template + generation prompt (+ response_prefix) for a (system, [history...], user) turn."""
        system = self.spec.system_prompt if prompt.system is None else prompt.system
        return self.render_messages(self.messages(system, [*history, (prompt.user, None)]), thinking, True, prefix)

    def _texts(self, prompts: Sequence[Prompt] | Sequence[str]) -> list[str]:
        return [p if isinstance(p, str) else self.render(p) for p in prompts]

    # ------------------------------------------------------------------ tokens and generation

    def legacy_special(self, legacy: bool) -> bool:
        """Whether a `legacy` (research single-turn prompt path) call adds the tokenizer's special tokens."""
        return legacy and self.spec.legacy_prompt_special_tokens

    def tokenize(self, texts: Sequence[str], legacy: bool = False) -> BatchEncoding:
        """Left-padded batch on the model's device; no special tokens added (BOS prepended if spec.add_bos).

        legacy=True opts into ``spec.legacy_prompt_special_tokens`` when enabled for older checkpoints."""
        texts = list(texts)
        special = self.legacy_special(legacy)
        bos = self.tokenizer.bos_token
        if self.spec.add_bos and bos and not special:
            texts = [t if t.startswith(bos) else bos + t for t in texts]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=special,
                             return_token_type_ids=False)
        return enc.to(self.device)

    def n_tokens(self, text: str) -> int:
        """Token count of a text as tokenize() (legacy=False) builds it (the BOS of spec.add_bos included)."""
        bos = self.tokenizer.bos_token
        if self.spec.add_bos and bos and not text.startswith(bos):
            text = bos + text
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def eos_token_ids(self) -> list[int]:
        """All int EOS token IDs from both generation_config and tokenizer (handles scalar, list, or None)."""
        ids: list[int] = []
        for raw in (getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
                    self.tokenizer.eos_token_id):
            if isinstance(raw, int):
                if raw not in ids:
                    ids.append(raw)
            elif isinstance(raw, (list, tuple)):
                for x in raw:
                    if isinstance(x, int) and x not in ids:
                        ids.append(x)
        return ids

    def clean_answer(self, text: str) -> str:
        if self._clean_re is not None:
            return self._clean_re.sub("", text).strip()
        return chats.clean_answer(self.tokenizer.all_special_tokens, text)

    @contextmanager
    def greedy(self) -> Iterator[None]:
        """Temporarily force greedy decoding (do_sample=False) regardless of ModelSpec.temperature."""
        prev = getattr(self, "_force_greedy", False)
        self._force_greedy = True
        try:
            yield
        finally:
            self._force_greedy = prev

    def set_backend(self, backend: Any | None) -> None:
        """Attach or override the optional high-throughput generation backend (None = standard PyTorch/HF)."""
        self.close_backend()
        self._gen_backend = backend
        self._backend_resolved = True

    def _resolve_backend(self) -> Any | None:
        if not self._backend_resolved:
            from sparrow.backends import create_backend

            self._gen_backend = create_backend(self.spec)
            self._backend_resolved = True
        return self._gen_backend

    def close_backend(self) -> None:
        """Release any active generation backend engine and temporary LoRA export cache."""
        if self._gen_backend is not None:
            try:
                self._gen_backend.close()
            finally:
                self._gen_backend = None
        if self._lora_cache is not None:
            try:
                self._lora_cache.cleanup()
            finally:
                self._lora_cache = None
        self._backend_resolved = False

    def _encode_prompt_ids(self, texts: Sequence[str], legacy: bool = False) -> list[list[int]]:
        """Encode each rendered text to exact prompt token IDs matching ``tokenize()`` (no padding)."""
        special = self.legacy_special(legacy)
        bos = self.tokenizer.bos_token
        prepared = [t if (not self.spec.add_bos or not bos or special or t.startswith(bos)) else bos + t for t in texts]
        return [list(self.tokenizer(t, add_special_tokens=special)["input_ids"]) for t in prepared]

    @torch.no_grad()
    def generate_texts(self, texts: Sequence[str], max_new_tokens: int, batch_size: int | None = None,
                       clean: bool = True, legacy: bool = False, greedy: bool = False) -> list[str]:
        """Continuations of rendered texts (greedy by default; uses spec sampling params when spec.temperature > 0
        and neither greedy=True nor adapter.greedy() is active). clean=False keeps every special token (as decoded)."""
        texts_list = list(texts)
        if not texts_list:
            return []
        sampling = (not greedy) and (not getattr(self, "_force_greedy", False)) and self.spec.temperature > 0
        backend = self._resolve_backend()
        if backend is not None:
            prompt_ids = self._encode_prompt_ids(texts_list, legacy=legacy)
            samp: dict[str, Any] = {"temperature": float(self.spec.temperature) if sampling else 0.0}
            if sampling:
                samp["top_p"] = float(self.spec.top_p)
                if self.spec.top_k is not None:
                    samp["top_k"] = int(self.spec.top_k)
                if self.spec.min_p is not None and self.spec.min_p > 0:
                    samp["min_p"] = float(self.spec.min_p)
                samp["seed"] = int(self.spec.sample_seed)
            lora_dir, lora_id = None, None
            if self._peft is not None and self._in_base_depth == 0 and self._edit:
                from sparrow.backends.vllm_backend import EphemeralLoraCache

                if self._lora_cache is None:
                    self._lora_cache = EphemeralLoraCache()
                lora_dir, lora_id = self._lora_cache.export(self, f"rev{self._edit_rev}_{self._lora_rank}")
            out_ids = backend.generate_token_ids(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                sampling=samp,
                stop_token_ids=self.eos_token_ids(),
                lora_dir=lora_dir,
                lora_id=lora_id,
                lora_rank=self._lora_rank or 128,
            )
            decoded = self.tokenizer.batch_decode(out_ids, skip_special_tokens=False)
            return [self.clean_answer(t) for t in decoded] if clean else decoded

        out = []
        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if sampling:
            gen_kw.update(do_sample=True, temperature=float(self.spec.temperature), top_p=float(self.spec.top_p))
            if self.spec.top_k is not None:
                gen_kw["top_k"] = int(self.spec.top_k)
            if self.spec.min_p is not None and self.spec.min_p > 0:
                gen_kw["min_p"] = float(self.spec.min_p)
        else:
            gen_kw["do_sample"] = False
        for idx, chunk in enumerate(_batches(texts_list, batch_size or self.spec.batch_size)):
            inputs = self.tokenize(chunk, legacy)
            if sampling:
                seed = int(self.spec.sample_seed) + idx
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            gen = self.model.generate(**inputs, **gen_kw)
            out += self.tokenizer.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return [self.clean_answer(t) for t in out] if clean else out

    def generate(self, prompts: Sequence[Prompt] | Sequence[str], max_new_tokens: int,
                 batch_size: int | None = None, legacy: bool = False, greedy: bool = False) -> list[str]:
        """Left-padded generation; decoded continuations with special tokens removed (thought markers kept) and
        whitespace stripped. str inputs are pre-rendered. legacy: see tokenize(); greedy=True overrides spec sampling."""
        return self.generate_texts(self._texts(prompts), max_new_tokens, batch_size, legacy=legacy, greedy=greedy)

    @torch.no_grad()
    def prompt_forward(self, texts: Sequence[str], legacy: bool = False) -> BatchEncoding:
        """One forward pass over rendered texts (one-token greedy generate without KV cache so position IDs match
        left-padded decoding). Probes see this pass. Returns tokenized inputs."""
        inputs = self.tokenize(texts, legacy)
        self.model.generate(**inputs, max_new_tokens=1, use_cache=False, do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id)
        return inputs

    @torch.no_grad()
    def first_token_logprobs(self, prompts: Sequence[Prompt] | Sequence[str], batch_size: int | None = None,
                             legacy: bool = False) -> Tensor:
        """[n, vocab] float32 cpu log-probs of the first response token. legacy: see tokenize()."""
        texts = self._texts(prompts)
        if not texts:
            return torch.empty((0, int(self.text_config.vocab_size)), dtype=torch.float32)
        out = []
        for chunk in _batches(texts, batch_size or self.spec.batch_size):
            inputs = self.tokenize(chunk, legacy)
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1]
            out.append(F.log_softmax(logits.float(), -1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def reference_sequences(self, prompts: Sequence[Prompt] | Sequence[str], max_new_tokens: int = 64,
                            min_len: int = 2) -> tuple[list[Tensor], list[int]]:
        """Greedy answers, one prompt at a time (no padding), cut after the first EOS: ``(token ids [len] cpu,
        answer start)``. Answers shorter than ``min_len`` are dropped (used for response-KL references)."""
        seqs, starts = [], []
        eos_list = self.eos_token_ids()
        for text in self._texts(prompts):
            inputs = self.tokenize([text], legacy=True)
            ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id)[0]
            n_in = inputs["input_ids"].shape[1]
            if eos_list:
                eos_t = torch.tensor(eos_list, device=ids.device, dtype=ids.dtype)
                stop = torch.isin(ids[n_in:], eos_t).nonzero()
            else:
                stop = ()
            end = n_in + (stop[0].item() + 1 if len(stop) else len(ids) - n_in)
            if end - n_in >= min_len:
                seqs.append(ids[:end].cpu())
                starts.append(n_in)
        return seqs, starts

    @torch.no_grad()
    def _sequence_logprob_one(self, seq: Tensor, start: int, *, keep_on_device: bool = False) -> Tensor:
        """Teacher-forced float32 log-probs for one sequence's answer tokens `[len - start, vocab]`."""
        inp = seq[None].to(self.device)
        use_ltk = getattr(self, "_use_logits_to_keep_seq", False)
        n_keep = int(len(seq) - start + 1)
        if use_ltk and n_keep > 0:
            try:
                logits = self.model(input_ids=inp, use_cache=False, logits_to_keep=n_keep).logits[0, :-1]
            except TypeError:
                logits = self.model(input_ids=inp).logits[0, start - 1 : -1]
        else:
            try:
                logits = self.model(input_ids=inp, use_cache=False).logits[0, start - 1 : -1]
            except TypeError:
                logits = self.model(input_ids=inp).logits[0, start - 1 : -1]
        lp = F.log_softmax(logits.float(), -1)
        return lp if keep_on_device else lp.cpu()

    @torch.no_grad()
    def sequence_logprobs(self, seqs: Sequence[Tensor], starts: Sequence[int]) -> list[Tensor]:
        """Teacher-forced log-probs of each sequence's answer tokens: [len - start, vocab] float32 cpu."""
        return [self._sequence_logprob_one(s, st, keep_on_device=False) for s, st in zip(seqs, starts)]

    def response_logprobs(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[Tensor]:
        """Per prompt, [len(response tokens), vocab] log-probs of the response after the rendered prompt."""
        seqs, starts = [], []
        for p, r in zip(prompts, responses):
            pre = self.tokenize([self.render(p)])["input_ids"][0]
            ans = torch.tensor(self.tokenizer(r, add_special_tokens=False)["input_ids"], dtype=pre.dtype)
            seqs.append(torch.cat([pre.cpu(), ans]))
            starts.append(len(pre))
        return self.sequence_logprobs(seqs, starts)

    # ------------------------------------------------------------------ probes

    def residual_probe(self, layers: Sequence[int], sink: dict, positions: str = "all") -> list[RemovableHandle]:
        """After a forward pass, sink[L] = layer L's output as [b, s, S*H] float32 (on the layer's device), or the
        last position [b, S*H] float32 on cpu for positions="last"."""
        if positions not in ("all", "last"):
            raise ValueError(positions)
        handles = []
        for L in layers:

            def hook(_m, _a, o, L=L):
                h = self.read_view(o[0] if isinstance(o, tuple) else o)
                sink[L] = h[:, -1].float().cpu() if positions == "last" else h.float()

            handles.append(self._layers[L].register_forward_hook(hook))
        return handles

    def writer_probe(self, key: WriterKey, sink: dict) -> list[RemovableHandle]:
        """After a forward pass, sink[key] = (z [b, s, in] in the model dtype, a [b, s, S] float32): the writer's
        input and its per-token reach into the residual streams (hyper-connection injection x shared-expert gate x
        1/rms of a sandwich post-norm; ones if none). One forward pass at a time (not KV-cached generation)."""
        L, kind = key
        parts: dict[str, Any] = {}
        post = self.post_norm(L, kind)
        S = self.streams

        def update() -> None:
            if "z" not in parts:
                return
            b, s = parts["bs"]
            z = parts["z"].reshape(b, s, -1)
            a = parts["inj"] if "inj" in parts else torch.ones(b, s, S, device=z.device)
            if a.ndim == 1:
                a = a.view(1, 1, S).expand(b, s, S)
            if "g" in parts:
                a = a * parts["g"].reshape(b, s, 1)
            if "rms" in parts:
                a = a * parts["rms"].reshape(b, s, 1)
            sink[key] = (z, a)

        def shape_hook(_m, args, kwargs):
            parts["bs"] = tuple(_layer_input(args, kwargs).shape[:2])

        def z_hook(_m, args, o):
            parts["z"] = args[0]
            if post is not None:  # contribution to the residual is post_norm(o) ~ w * o / rms(o)
                eps = getattr(post, "eps", getattr(post, "variance_epsilon", 1e-6))
                parts["rms"] = (o.float().pow(2).mean(-1, keepdim=True) + eps).rsqrt()
            update()

        handles = [self._layers[L].register_forward_pre_hook(shape_hook, with_kwargs=True),
                   self.writer(key).register_forward_hook(z_hook)]
        inj = self.injection(L, kind)
        if inj is not None:
            module, read = inj

            def inj_hook(_m, _a, o):
                parts["inj"] = read(o).float()
                update()

            handles.append(module.register_forward_hook(inj_hook))
        gate = self.shared_expert_gate(L) if kind == "mlp" else None
        if gate is not None:

            def gate_hook(_m, _a, o):
                parts["g"] = torch.sigmoid(o.float())
                update()

            handles.append(gate.register_forward_hook(gate_hook))
        return handles

    @torch.no_grad()
    def gain(self, key: WriterKey, target_layer: int, device: torch.device | str | None = None) -> Tensor | None:
        """[H] first-order gain from a change of the writer's output to layer T's output: the post-norm's
        per-dimension scale times the `layer_scalar`s of layers L..T (the per-token 1/rms is in the reach).
        None if there is none (gain 1)."""
        L, kind = key
        post = self.post_norm(L, kind)
        scal = [getattr(self._layers[k], "layer_scalar", None) for k in range(L, target_layer + 1)]
        if post is None and all(x is None for x in scal):
            return None
        if post is not None:
            # Whatever the weight convention (Gemma: w; Muse Glimmer's centered norm: 1 + w): rms(ones) = 1, so
            # the norm maps ones to exactly its scale.
            w = next(post.parameters())
            dev = w.device if device is None else device
            g = post(torch.ones(1, w.shape[-1], device=w.device, dtype=torch.float32)).float().reshape(-1).to(dev)
        else:
            dev = self.device if device is None else device
            g = torch.ones(1, device=dev)
        for x in scal:
            if x is not None:
                g = g * x.detach().float().to(dev)
        return g

    # ------------------------------------------------------------------ edits (LoRA)

    def _module_names(self, keys: Sequence[WriterKey]) -> list[str]:
        names = {id(m): n for n, m in self.model.named_modules()}
        return [names[id(self.writer(k))] for k in keys]

    def install_lora(self, writers: Sequence[WriterKey], rank: int) -> None:
        """Wrap the writers in rank-`rank` LoRA adapters (scaling 1, zero edit). Re-installing replaces them."""
        from peft import LoraConfig, get_peft_model

        writers = sorted(set(writers))
        if self._peft is not None:
            if writers == self._lora_writers and rank == self._lora_rank:
                self.clear()
                return
            self._uninstall()
        cfg = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none",
                         target_modules=self._module_names(writers))
        self._peft = get_peft_model(self.model, cfg)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._lora_writers, self._lora_rank, self._edit = writers, rank, {}

    def _uninstall(self) -> None:
        if self._peft is not None:
            self._peft.unload()  # LoRA wrappers -> their base Linear, in place, weights untouched
            if hasattr(self.model, "peft_config"):
                del self.model.peft_config
        self._peft, self._lora_writers, self._lora_rank, self._edit = None, [], 0, {}

    def _lora(self, key: WriterKey):
        if key not in self._lora_writers:
            raise KeyError(f"no LoRA on writer {key}; install_lora first")
        return self.writer(key)

    @torch.no_grad()
    def write(self, dWs: dict[WriterKey, Tensor]) -> None:
        """Replace the current edit by dWs (one summed dW per writer; others are zeroed). Each dW is split into the
        rank-r LoRA by SVD: A = sqrt(s) Vh, B = U sqrt(s) / scaling."""
        for key in dWs:
            self._lora(key)
        for key in self._lora_writers:
            module = self.writer(key)
            A_, B_ = module.lora_A["default"].weight, module.lora_B["default"].weight
            A_.zero_()
            B_.zero_()
            if key not in dWs:
                continue
            U, Sv, Vh = torch.linalg.svd(dWs[key].to(A_.device, torch.float32), full_matrices=False)
            r = min(self._lora_rank, A_.shape[0], len(Sv))
            s = Sv[:r].sqrt()
            A_[:r] = (s[:, None] * Vh[:r]).to(A_.device, A_.dtype)
            B_[:, :r] = (U[:, :r] * s[None]).to(B_.device, B_.dtype) / module.scaling["default"]
        self._edit = dict(dWs)
        self._edit_rev += 1

    def clear(self) -> None:
        """Zero edit (adapters stay installed)."""
        self.write({})

    @contextmanager
    def base(self) -> Iterator[None]:
        """Adapters disabled: the clean base model (the judge's view)."""
        self._in_base_depth += 1
        if self._peft is None:
            try:
                yield
            finally:
                self._in_base_depth -= 1
            return
        try:
            with self._peft.disable_adapter():
                yield
        finally:
            self._in_base_depth -= 1
            # PEFT's disable_adapter() re-enables requires_grad=True on active LoRA weights on exit.
            for key in self._lora_writers:
                m = self.writer(key)
                for attr in ("lora_A", "lora_B"):
                    layer = getattr(m, attr, None)
                    if layer is not None and "default" in layer:
                        layer["default"].weight.requires_grad_(False)

    @torch.no_grad()
    def export_merged(self, dWs: dict[WriterKey, Tensor], out: Path, max_shard_size: str = "5GB") -> None:
        """Save base + LoRA(dWs) merged as a full model folder, then put back the base checkpoint's own config,
        tokenizer and other non-weight files and any tensors the merge drops (mtp.*). The live session is restored
        afterwards (same adapters, same current edit). Writers in dWs must have LoRA installed."""
        out = Path(out)
        from sparrow.models.export import resolve_local

        base_local = resolve_local(self.spec.path)
        if base_local is not None and base_local.resolve() == out.resolve():
            raise ValueError(f"export output directory must differ from base checkpoint directory: {out}")
        for key in dWs:
            self._lora(key)
        writers, rank, current = list(self._lora_writers), self._lora_rank, dict(self._edit)
        orig = {k: self.writer(k).base_layer.weight.detach().cpu().clone() for k in writers}
        try:
            self.write(dWs)
            self._peft.merge_and_unload()
            if out.exists():
                for stale in (*out.glob("*.safetensors"), out / "model.safetensors.index.json"):
                    if stale.exists():
                        stale.unlink()
            self.model.save_pretrained(out, max_shard_size=max_shard_size)
            self.tokenizer.save_pretrained(out)
        finally:
            if self._peft is not None and any(hasattr(self.writer(k), "base_layer") for k in writers):
                self._uninstall()  # the merge failed half-way: drop the adapters
            self._peft = None
            if hasattr(self.model, "peft_config"):
                del self.model.peft_config
            for k, W0 in orig.items():
                w = self.writer(k).weight
                w.copy_(W0.to(w.device))
            self.install_lora(writers, rank)
            self.write(current)
        from sparrow.models.export import resolve_local, restore_base_files, restore_dropped_tensors

        base = resolve_local(self.spec.path)
        if base is None:
            log.warning("base checkpoint %s not found locally: export keeps transformers' configs", self.spec.path)
            return
        dropped = restore_dropped_tensors(base, out)
        files = restore_base_files(base, out)
        log.info("export %s: restored %d dropped tensors, copied %s", out, len(dropped), files)

    # ------------------------------------------------------------------ architecture hooks (subclasses)

    def find_layers(self) -> nn.ModuleList:
        """The decoder layers of the text model."""
        raise NotImplementedError

    def find_streams(self) -> int:
        """Number of residual streams S (hyper-connections; 1 for most models)."""
        raise NotImplementedError

    def read_view(self, h: Tensor) -> Tensor:
        """A decoder layer's output tensor -> [b, s, S*H]."""
        return h

    def writer(self, key: WriterKey) -> nn.Module:
        """The Linear that writes to the residual stream (or its LoRA wrapper). LookupError if absent."""
        raise NotImplementedError

    def injection(self, L: int, kind: str) -> tuple[nn.Module, Any] | None:
        """(module, read) where read(module output) = [b, s, S] (or static [S]) stream injection weights; None for one stream."""
        return None

    def stream_gain(self, key: WriterKey, target_layer: int, device: torch.device | str | None = None) -> Tensor | None:
        """[S] first-order per-stream retention from right after writer `key` to layer `target_layer`'s output,
        or None if streams are carried unattenuated (gain 1)."""
        return None

    def shared_expert_gate(self, L: int) -> nn.Module | None:
        """MoE shared-expert gate Linear (its sigmoid scales the shared expert's down projection), or None."""
        return None

    def post_norm(self, L: int, kind: str) -> nn.Module | None:
        """The sandwich post-norm applied to the writer's output before the residual add, or None."""
        return None
