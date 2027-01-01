# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Adapter for DeepSeek-V4.1-Flash (`deepseek_v41`, huggingface/transformers#50919).

Architecture summary (verified against `deepseek-ai/DeepSeek-V4.1-Flash-1214` and PR #50919):
- 40 decoder layers (`model.language_model.layers`): CSA2 / sliding-window attention with low-rank grouped output
  projection (`self_attn.o_a_proj` -> `self_attn.o_b_proj`, FP8 E4M3 with 32x32 UE8M0 block scales) and MoE blocks
  (384 MXFP4 routed experts + 1 FP8 shared expert `mlp.shared_experts.down_proj`) plus Engram n-gram tables at
  layers 1 and 14 (`ple`).
- Dynamic 4-stream Manifold-Constrained Hyper-Connections (mHC, Sinkhorn-Knopp doubly stochastic `comb`):
  - Each layer outputs `(hidden_states, mlp_pre, selected_entries, candidate_entries)` where `hidden_states` has
    shape `[B, S, hc_mult=4, H]`.
  - `attn_hc` and `ffn_hc` return `(pre, post, comb)` where `post` is `[B, S, 4]` (`o[1]`, dynamic per-token in
    `(0, 2)`) and `comb` is `[B, S, 4, 4]` (`o[2]`, doubly stochastic).
  - Inside layer `L`, `attn_output` enters the 4 streams via `post_attn` and is then mixed before layer `L`'s output
    by `comb_ffn.T @ hidden_states`. Therefore the exact first-order per-token reach of `(L, "attn")` into layer `L`'s
    output `h_L` is `einsum("bsi,bsij->bsj", post_attn, comb_ffn)`.
- Engram token map: the HF checkpoint omits the compressed-vocabulary token map buffer, so `set_ngram_token_map` is
  invoked once on load whenever an Engram `ngram_hasher` is present.
- Official chat template (`chat_template.jinja` / `encoding/encoding.py`): defaults to thinking mode if
  `enable_thinking` is omitted, so `render_messages` always passes `enable_thinking=bool(thinking)` explicitly (direct
  mode omits `Reasoning Effort:` and ends with `<｜Assistant｜></think>`; thinking mode includes `Reasoning Effort:`
  and ends with `<｜Assistant｜><think>`).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from sparrow.models.base import WriterKey, _layer_input
from sparrow.models.generic import GenericAdapter, get_path

log = logging.getLogger(__name__)

MODEL_TYPES = (
    "deepseek_v41",
    "deepseek_v41_text",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "DeepseekV41TextModel",
)
DS41_WRITER_PATHS = {
    "attn": ("self_attn.o_b_proj", "attn.wo_b"),
    "mlp": ("mlp.shared_experts.down_proj", "ffn.shared_experts.w2"),
}


def _maybe_init_engram_token_map(model: nn.Module, tokenizer: Any) -> None:
    """Populate DeepSeek-V4.1's Engram token_map buffer once after loading, if Engram layers are present."""
    fn = getattr(model, "set_ngram_token_map", None)
    if not callable(fn):
        return
    # Skip if the model has no Engram hasher or already has a populated token map.
    hasher = next((m for m in model.modules() if hasattr(m, "token_map") and "NGramHasher" in type(m).__name__), None)
    if hasher is None:
        return
    tmap = getattr(hasher, "token_map", None)
    if isinstance(tmap, Tensor) and tmap.numel() > 0 and bool((tmap > 0).any()):
        return
    try:
        fn(tokenizer)
        log.info("initialized DeepSeek-V4.1 Engram ngram token map from tokenizer")
    except ValueError as e:
        if "no Engram layers" in str(e):
            return
        raise


def _pin_offloaded_engram_to_cpu(model: nn.Module) -> None:
    """Keep CPU-offloaded Engram `ngram_embedding` tables resident on CPU instead of GPU-onloading 94 GiB per forward.

    When an explicit `device_map` assigns `ple.ngram_embedding = "cpu"`, `accelerate` attaches an `AlignDevicesHook`
    with `offload=True` whose `pre_forward` tries to move the entire ~94 GiB FP8 table onto GPU 0. `DeepseekV41PLELayer`
    natively gathers rows on `ngram_embedding.weight.device` and copies only the selected rows to the layer's GPU, so
    materializing the CPU `weights_map` tensors in place and removing the offload hook matches PR #50919's
    `_no_placement_params` behavior with an explicit balanced multi-GPU `device_map`.
    """
    for name, mod in model.named_modules():
        if not name.endswith(".ple.ngram_embedding"):
            continue
        hook = getattr(mod, "_hf_hook", None)
        if hook is None or not getattr(hook, "offload", False):
            continue
        wmap = getattr(hook, "weights_map", None)
        if wmap is None:
            continue
        from accelerate.hooks import remove_hook_from_module
        from accelerate.utils import send_to_device

        # Remove the offload hook first, then attach the resident CPU tensors directly.
        remove_hook_from_module(mod)
        for p_name, _param in list(mod.named_parameters(recurse=False)):
            if p_name in wmap:
                val = wmap[p_name].to("cpu")
                mod._parameters[p_name] = nn.Parameter(val, requires_grad=False)
        for b_name, _buf in list(mod.named_buffers(recurse=False)):
            if b_name in wmap:
                mod._buffers[b_name] = wmap[b_name].to("cpu")
        log.info("pinned Engram table %s permanently on CPU (%s)", name,
                 {k: (tuple(v.shape), str(v.dtype)) for k, v in mod.named_parameters(recurse=False)})

        # Leaf-split decoder layers holding a CPU Engram table have no parent AlignDevicesHook, so align their
        # GPU tensor inputs (masks, RoPE, hidden_states, pre, selected_entries) to the layer's GPU before forward.
        layer_path = name.removesuffix(".ple.ngram_embedding")
        layer = get_path(model, layer_path)
        if layer is not None and getattr(layer, "_hf_hook", None) is None:
            ln = getattr(layer, "input_layernorm", None)
            target_dev = ln.weight.device if ln is not None and hasattr(ln, "weight") else None
            if target_dev is not None and target_dev.type == "cuda":
                def _align_layer_inputs(_m, args, kwargs, _dev=target_dev):
                    new_args = tuple(send_to_device(a, _dev) for a in args)
                    new_kw = {
                        k: (v if k in ("ngram_hash_ids", "cache", "shared_kv_states") else send_to_device(v, _dev))
                        for k, v in kwargs.items()
                    }
                    return new_args, new_kw

                layer.register_forward_pre_hook(_align_layer_inputs, with_kwargs=True)


def _patch_multigpu_ldexp() -> None:
    """Guard `torch.ldexp` with `torch.cuda.device(input.device)` on multi-GPU CUDA.

    PyTorch `2.14.1+cu130` lacks an internal CUDA device guard in `torch.ldexp`, returning `±inf` on `cuda:1..7`
    when `current_device() == 0` (which breaks DeepSeek-V4.1's `fake_quantize` on layers placed off GPU 0).
    """
    if getattr(torch.ldexp, "_sparrow_cuda_guarded", False):
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return
    orig = torch.ldexp

    def _guarded_ldexp(input: Tensor, other: Tensor, *, out: Tensor | None = None) -> Tensor:
        dev = input.device if input.is_cuda else (other.device if isinstance(other, Tensor) and other.is_cuda else None)
        if dev is not None:
            with torch.cuda.device(dev):
                return orig(input, other) if out is None else orig(input, other, out=out)
        return orig(input, other) if out is None else orig(input, other, out=out)

    _guarded_ldexp._sparrow_cuda_guarded = True  # type: ignore[attr-defined]
    torch.ldexp = _guarded_ldexp  # type: ignore[assignment]
    log.info("installed multi-GPU CUDA device guard for torch.ldexp")


def _enable_fast_experts(model: nn.Module) -> None:
    """Switch DeepSeek-V4.1's `FP8Experts` from the eager 384-expert Python loop to fused Triton `grouped_mm`.

    Bit-exact (`max_diff == 0.0`, zero NaNs across multi-GPU CUDA) and ~40x faster per MoE layer on Hopper.
    Skipped on CPU so CPU unit tests stay on the eager reference path.
    """
    if not torch.cuda.is_available():
        return
    setter = getattr(model, "set_experts_implementation", None)
    if callable(setter):
        try:
            setter("grouped_mm")
        except (ValueError, KeyError, NotImplementedError, RuntimeError) as e:
            log.warning("set_experts_implementation('grouped_mm') skipped (%s)", e)
    n_fast = 0
    for mod in model.modules():
        if type(mod).__name__ != "FP8Experts" or getattr(mod, "activation_scheme", None) == "static":
            continue
        cfg = getattr(mod, "config", None)
        if cfg is not None:
            if getattr(cfg, "_experts_implementation", None) != "grouped_mm":
                cfg._experts_implementation_internal = "grouped_mm"
            n_fast += 1
    if n_fast:
        log.info("enabled fused Triton grouped_mm on %d DeepSeek-V4.1 FP8Experts layers", n_fast)


def _mhc_forward_eager(
    hidden_streams: Tensor,
    fn: Tensor,
    base: Tensor,
    scale: Tensor,
    hc: int,
    iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    flattened = hidden_streams.flatten(2).float()
    rsqrt = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + norm_eps)
    mixes = torch.nn.functional.linear(flattened, fn.float()) * rsqrt

    pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = base.float().split([hc, hc, hc * hc])
    pre_scale, post_scale, comb_scale = scale.float().unbind(0)

    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + hc_eps
    post = 2 * torch.sigmoid(post_w * post_scale + post_b)
    comb = comb_w.unflatten(-1, (hc, hc)) * comb_scale + comb_b.view(hc, hc)
    comb = torch.softmax(comb, dim=-1) + hc_eps

    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


_COMPILED_MHC_FORWARD: Any = None


def _compile_mhc_layers(model: nn.Module) -> None:
    """Share ONE `torch.compile(dynamic=True)` kernel across all 80 DeepSeek-V4.1 mHC Sinkhorn modules.

    Replaces 80 per-step Python Sinkhorn-Knopp loops with a single compiled Inductor kernel (~4.3x faster, 0.0 max
    diff, compiles once in ~2s instead of 80x) while keeping `nn.Module.register_forward_hook` untouched for
    `writer_probe`. Skipped on CPU.
    """
    global _COMPILED_MHC_FORWARD
    if not torch.cuda.is_available() or not hasattr(torch, "compile"):
        return
    hc_cls = None
    _req_attrs = ("fn", "base", "scale", "hc_mult", "hc_sinkhorn_iters", "hc_eps", "norm_eps")
    for mod in model.modules():
        if type(mod).__name__ == "DeepseekV41HyperConnection":
            if not all(hasattr(mod, a) for a in _req_attrs):
                log.warning("DeepseekV41HyperConnection attributes changed; skipping compiled mHC fast path")
                return
            hc_cls = type(mod)
            break
    if hc_cls is None or getattr(hc_cls.forward, "_sparrow_mhc_compiled", False):
        return
    if _COMPILED_MHC_FORWARD is None:
        _COMPILED_MHC_FORWARD = torch.compile(_mhc_forward_eager, dynamic=True)

    def _fast_forward(self, hidden_streams: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return _COMPILED_MHC_FORWARD(
            hidden_streams,
            self.fn,
            self.base,
            self.scale,
            int(self.hc_mult),
            int(self.hc_sinkhorn_iters),
            float(self.hc_eps),
            float(self.norm_eps),
        )

    _fast_forward._sparrow_mhc_compiled = True  # type: ignore[attr-defined]
    hc_cls.forward = _fast_forward  # type: ignore[method-assign]
    log.info("enabled shared torch.compile(dynamic=True) kernel for %s", hc_cls.__name__)


class DeepSeekV41Adapter(GenericAdapter):
    """Adapter for DeepSeek-V4.1-Flash (4-stream mHC, factorized FP8 `o_b_proj`, Engram, official template)."""

    def __init__(self, spec, model, tokenizer):
        super().__init__(spec, model, tokenizer)
        _patch_multigpu_ldexp()
        _enable_fast_experts(model)
        _compile_mhc_layers(model)
        _pin_offloaded_engram_to_cpu(model)
        _maybe_init_engram_token_map(model, tokenizer)

    def find_streams(self) -> int:
        return int(getattr(self.text_config, "hc_mult", 4) or 4)

    def read_view(self, h: Tensor) -> Tensor:
        return h.flatten(-2) if h.dim() == 4 else h

    def writer(self, key: WriterKey) -> nn.Module:
        L, kind = key
        layer = self._layers[L]
        for path in DS41_WRITER_PATHS[kind]:
            m = get_path(layer, path)
            if isinstance(m, nn.Module):
                return m
        raise LookupError(f"no {kind} writer in layer {L} ({type(layer).__name__})")

    def injection(self, L: int, kind: str) -> tuple[nn.Module, Any] | None:
        hc = getattr(self._layers[L], "attn_hc" if kind == "attn" else "ffn_hc", None)
        return None if hc is None else (hc, lambda o: o[1])

    def writer_probe(self, key: WriterKey, sink: dict) -> list[RemovableHandle]:
        """Capture writer input `z` and exact per-token mHC stream reach `a` into layer `L`'s output `h_L`.

        For `(L, "attn")`, `attn_output` enters the 4 streams with `post_attn = attn_hc(...)[1]` and is then mixed
        by `ffn_hc(...)[2].T` before layer `L` returns, giving exact reach `einsum("bsi,bsij->bsj", post_attn, comb_ffn)`.
        For `(L, "mlp")`, reach into `h_L` is `post_ffn = ffn_hc(...)[1]`.
        """
        L, kind = key
        layer = self._layers[L]
        attn_hc = getattr(layer, "attn_hc", None)
        ffn_hc = getattr(layer, "ffn_hc", None)
        if kind != "attn" or attn_hc is None or ffn_hc is None:
            return super().writer_probe(key, sink)

        parts: dict[str, Any] = {}

        def update() -> None:
            if "z" not in parts or "post" not in parts or "comb" not in parts:
                return
            b, s = parts["bs"]
            z = parts["z"].reshape(b, s, -1)
            post = parts["post"].to(z.device, torch.float32)
            comb = parts["comb"].to(z.device, torch.float32)
            # `comb.T @ (post * d_attn)` -> sum_i post[..., i] * comb[..., i, j]
            a = torch.einsum("bsi,bsij->bsj", post, comb)
            sink[key] = (z, a)

        def shape_hook(_m, args, kwargs):
            parts["bs"] = tuple(_layer_input(args, kwargs).shape[:2])

        def z_hook(_m, args, _o):
            parts["z"] = args[0]
            update()

        def attn_hc_hook(_m, _a, o):
            parts["post"] = o[1].float()
            update()

        def ffn_hc_hook(_m, _a, o):
            parts["comb"] = o[2].float()
            update()

        return [
            layer.register_forward_pre_hook(shape_hook, with_kwargs=True),
            self.writer(key).register_forward_hook(z_hook),
            attn_hc.register_forward_hook(attn_hc_hook),
            ffn_hc.register_forward_hook(ffn_hc_hook),
        ]

    def mhc_comb_probe(self, layers: Sequence[int], sink: dict) -> list[RemovableHandle]:
        """Capture per-token combined 4x4 Sinkhorn stream-mixing matrix `comb_attn @ comb_ffn` for each layer `k`.

        Because layer `k` mixes incoming streams first by `comb_attn.T` and then by `comb_ffn.T`, row-vector reach
        `a` into layer `k-1` propagates to layer `k` via `einsum("bsi,bsij->bsj", a, comb_attn @ comb_ffn)`.
        """
        handles: list[RemovableHandle] = []
        for k in layers:
            layer = self._layers[k]
            attn_hc = getattr(layer, "attn_hc", None)
            ffn_hc = getattr(layer, "ffn_hc", None)
            if attn_hc is None or ffn_hc is None:
                continue
            buf: dict[str, Tensor] = {}

            def _attn_hook(_m, _a, o, _buf=buf, _k=k):
                _buf["ca"] = o[2].detach().float()
                if "cf" in _buf:
                    sink[_k] = torch.einsum("bsij,bsjk->bsik", _buf["ca"], _buf["cf"])

            def _ffn_hook(_m, _a, o, _buf=buf, _k=k):
                _buf["cf"] = o[2].detach().float()
                if "ca" in _buf:
                    sink[_k] = torch.einsum("bsij,bsjk->bsik", _buf["ca"], _buf["cf"])

            handles.append(attn_hc.register_forward_hook(_attn_hook))
            handles.append(ffn_hc.register_forward_hook(_ffn_hook))
        return handles

    def generate_texts(self, texts: Sequence[str], max_new_tokens: int, batch_size: int | None = None,
                       clean: bool = True, legacy: bool = False, greedy: bool = False) -> list[str]:
        """Cap sub-batch size only on long prefills (`S > 185`) when using eager PyTorch generation.

        Skipped when an external high-throughput generation backend (e.g. `vllm_http`) is active.
        """
        if self._resolve_backend() is not None:
            return super().generate_texts(texts, max_new_tokens, batch_size, clean=clean, legacy=legacy, greedy=greedy)
        eff_bs = batch_size or self.spec.batch_size
        if eff_bs > 1 and texts and torch.cuda.is_available():
            enc = self.tokenizer(list(texts), add_special_tokens=False)
            max_s = max((len(ids) for ids in enc["input_ids"]), default=0)
            if max_s > 185:
                safe_bs = max(1, 4_500_000 // (max_s * max_s))
                if safe_bs < eff_bs:
                    log.info("DeepSeek-V4.1 long prefill (max_s=%d): capping batch_size %d -> %d", max_s, eff_bs, safe_bs)
                    torch.cuda.empty_cache()
                    eff_bs = safe_bs
        return super().generate_texts(texts, max_new_tokens, eff_bs, clean=clean, legacy=legacy, greedy=greedy)

    def render_messages(self, msgs: list[dict], thinking: bool = False, generation_prompt: bool = True,
                        prefix: bool = True) -> str:
        """Render using DeepSeek-V4.1's official `chat_template.jinja` / `encoding.py` semantics.

        - Explicitly passes `enable_thinking=bool(thinking)` because the template defaults to thinking mode when
          omitted.
        - Passes `reasoning_effort` (converting numeric strings like `"50"` to `int`) only when `thinking=True`.
        - Does not force an extra `</think>` prefix unless `spec.response_prefix` is explicitly configured (the
          official template already ends chat turns with `<｜Assistant｜></think>`).
        """
        kw: dict[str, Any] = {"enable_thinking": bool(thinking)}
        if thinking and self.spec.reasoning_effort is not None:
            raw = self.spec.reasoning_effort.strip()
            kw["reasoning_effort"] = int(raw) if raw.isdigit() else raw
        text = self._template(msgs, generation_prompt, **kw)
        if generation_prompt:
            if thinking and self.spec.think_prefix:
                text += self.spec.think_prefix
            elif not thinking and prefix and self.spec.response_prefix:
                text += self.spec.response_prefix
        return text
