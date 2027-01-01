# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Persistent local vLLM HTTP server with in-place weight-delta hot-patching (generation-only).

Supports BOTH unquantized BF16/FP16/FP32 writers (e.g. Mistral 5 NemoChonk, Qwen3) AND quantized
block-FP8 / MXFP8 writers (e.g. DeepSeek-V4.1 `attn.wo_b` / `self_attn.o_b_proj` with 32x32 E4M3FN +
UE8M0 scales) across single-GPU or Tensor-Parallel (`--tp >= 2`) workers without rebuilding CUDA graphs.

Strictly generation-only: KLD / logprob scoring ALWAYS stays on PyTorch `ModelAdapter` (`batch=1`, `float32`).

Run in the vLLM Python environment (typically on dedicated GPUs, e.g. `CUDA_VISIBLE_DEVICES=2,3`):
    python -m sparrow.backends.vllm_patch_server \
        --model /workspace/models/DeepSeek-V4.1-Flash-1214 \
        --tp 2 --writer-kinds attn --port 8099
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from torch import nn

from sparrow.models.export import (
    _quantize_fp8_f32_block,
    dequantize_fp8_block,
    match_writer_keys,
    quantize_fp8_ue8m0_block,
    weight_map,
)

log = logging.getLogger("sparrow.vllm_patch_server")

_LAYER_PARAM_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+?)\.weight$")
_LORA_KEY_RE = re.compile(r"layers\.(\d+)\.(.+?)\.(lora_[AB])(?:\.[^.]+)?\.weight$")

_DEEPSEEK_V41_TYPES = {
    "deepseek_v41",
    "deepseek_v41_text",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "DeepseekV41TextModel",
}

_VLLM_WRITER_PATHS: dict[str, tuple[str, ...]] = {
    "attn": (
        "attn.wo_b",
        "self_attn.o_b_proj",
        "self_attn.o_proj",
        "self_attn.out_proj",
        "linear_attn.out_proj",
        "attention.wo",
        "attn.c_proj",
        "attn.out_proj",
    ),
    "mlp": (
        "ffn.shared_experts.down_proj",
        "ffn.shared_experts.w2",
        "mlp.shared_expert.down_proj",
        "mlp.shared_experts.down_proj",
        "mlp.routed_expert_up_proj",
        "mlp.fc2_latent_proj",
        "mlp.down_proj",
        "mlp.c_proj",
        "feed_forward.w2",
    ),
}


def _classify_writer(subpath: str) -> str | None:
    if subpath.endswith((
        "self_attn.o_proj",
        "self_attn.out_proj",
        "self_attn.o_b_proj",
        "attn.wo_b",
        "attention.wo",
        "linear_attn.out_proj",
        "attn.c_proj",
        "attn.out_proj",
    )):
        return "attn"
    if subpath.endswith((
        "mlp.routed_expert_up_proj",
        "mlp.fc2_latent_proj",
        "mlp.down_proj",
        "mlp.shared_experts.down_proj",
        "mlp.shared_expert.down_proj",
        "ffn.shared_experts.w2",
        "ffn.shared_experts.down_proj",
        "mlp.c_proj",
        "feed_forward.w2",
    )):
        return "mlp"
    return None


def _get_attr_path(root: Any, path: str) -> Any | None:
    cur = root
    for part in path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _find_vllm_layers(model: nn.Module) -> list[nn.Module]:
    for path in (
        "language_model.model.layers",
        "language_model.layers",
        "model.language_model.layers",
        "model.layers",
        "transformer.h",
        "layers",
    ):
        cand = _get_attr_path(model, path)
        if isinstance(cand, (nn.ModuleList, list, tuple)) and len(cand) > 0:
            return list(cand)
    return []


def _find_vllm_writer(layer: nn.Module, kind: str) -> nn.Module | None:
    for path in _VLLM_WRITER_PATHS.get(kind, ()):
        mod = _get_attr_path(layer, path)
        if isinstance(mod, nn.Module):
            return mod
    return None


def _tp_rank_and_size() -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
    except (ImportError, RuntimeError, AssertionError):
        return 0, 1


def _detect_writer_mode(mod: nn.Module) -> str | None:
    if getattr(mod, "b12x_mxfp8_packed_weight", None) is not None:
        return "mxfp8_b12x"
    qm = getattr(mod, "quant_method", None)
    spec = getattr(qm, "spec", None)
    if spec is not None and "mxfp8" in str(getattr(spec, "weight", "")).lower():
        if hasattr(mod, "weight") and mod.weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return "mxfp8_bf16"
        return "mxfp8_kernel"
    if (
        hasattr(mod, "weight_scale")
        and getattr(mod, "weight", None) is not None
        and mod.weight.dtype == torch.float8_e4m3fn
    ):
        return "mxfp8_kernel"
    if (
        hasattr(mod, "weight_scale_inv")
        and getattr(mod, "weight", None) is not None
        and mod.weight.dtype == torch.float8_e4m3fn
    ):
        return "fp8_block"
    if hasattr(mod, "weight") and mod.weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return "dense"
    return None


def _clone_b12x_packed(packed: Any) -> dict[str, torch.Tensor]:
    saved: dict[str, torch.Tensor] = {}
    seen: set[int] = set()

    def _walk(obj: Any, prefix: str) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            saved[prefix] = obj.detach().cpu().clone()
            return
        d = getattr(obj, "__dict__", None)
        names = list(d.keys()) if isinstance(d, dict) and d else [
            a for a in getattr(type(obj), "__slots__", ()) if isinstance(a, str)
        ]
        for attr in names:
            if attr.startswith("__"):
                continue
            try:
                val = getattr(obj, attr)
            except AttributeError:
                continue
            if isinstance(val, torch.Tensor) or hasattr(val, "__dict__") or hasattr(type(val), "__slots__"):
                _walk(val, f"{prefix}.{attr}" if prefix else attr)

    _walk(packed, "")
    return saved


def _restore_b12x_packed(packed: Any, saved: dict[str, torch.Tensor]) -> None:
    for path, cpu_t in saved.items():
        cur = packed
        for part in path.split("."):
            cur = getattr(cur, part)
        cur.data.copy_(cpu_t.to(cur.device, non_blocking=False))


def _transform_mxfp8_via_kernel(
    mod: nn.Module, w_q: torch.Tensor, s_u8_2d: torch.Tensor, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the live vLLM MXFP8 kernel's `process_weights_after_loading` on a throwaway proxy module."""
    qm = mod.quant_method
    kernel = getattr(qm, "kernel", None)
    if kernel is None or not hasattr(kernel, "process_weights_after_loading"):
        raise RuntimeError(f"MXFP8 layer {type(mod).__name__} has no kernel.process_weights_after_loading")

    class _DummyLinear(nn.Module):
        pass

    dummy = _DummyLinear()
    dummy.weight = nn.Parameter(w_q.to(dev).contiguous(), requires_grad=False)
    dummy.weight_scale = nn.Parameter(s_u8_2d.to(dev).contiguous(), requires_grad=False)
    for attr in (
        "output_size_per_partition",
        "input_size_per_partition",
        "params_dtype",
        "logical_widths",
        "weight_block_size",
        "is_bmm",
        "bmm_batch_size",
    ):
        if hasattr(mod, attr):
            setattr(dummy, attr, getattr(mod, attr))
    kernel.process_weights_after_loading(dummy)
    return dummy.weight.data, dummy.weight_scale.data


def _is_deepseek_v41_path(model_path: str) -> bool:
    """Detect DeepSeek-V4.1 checkpoint from config.json (zero extra imports if local)."""
    p = Path(model_path)
    cfg_file = p / "config.json"
    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            names = {
                cfg.get("model_type"),
                (cfg.get("text_config") or {}).get("model_type"),
                *(cfg.get("architectures") or ()),
            }
            return bool(names & _DEEPSEEK_V41_TYPES)
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            log.debug("could not parse local config.json for %s: %s", model_path, exc)
    try:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    except (ImportError, OSError, ValueError, RuntimeError):
        try:
            from vllm.transformers_utils.config import get_config

            hf_cfg = get_config(model_path, trust_remote_code=True)
        except (ImportError, OSError, ValueError, RuntimeError):
            return False
    text = hf_cfg.get_text_config() if hasattr(hf_cfg, "get_text_config") else hf_cfg
    names = {
        getattr(hf_cfg, "model_type", None),
        getattr(text, "model_type", None),
        *(getattr(hf_cfg, "architectures", None) or ()),
    }
    return bool(names & _DEEPSEEK_V41_TYPES)


class BF16PatchExtension:
    """vLLM v1 Worker extension: snapshots editable BF16 / MXFP8 / FP8 writers and applies PEFT LoRA deltas in place.

    Preserves the upstream `BF16PatchExtension` class & method names for backwards compatibility while adding
    full TP-sharded MXFP8 (`attn.wo_b`) and block-FP8 generation-only hot-patching + exact base verification.
    """

    def init_bf16_base(
        self,
        base_ckpt_path: str | None = None,
        writer_kinds: Sequence[str] = ("attn", "mlp"),
    ) -> dict[str, Any]:
        model = self.model_runner.model
        tp_rank, tp_size = _tp_rank_and_size()
        kinds = tuple(writer_kinds)
        layers = _find_vllm_layers(model)

        recs: dict[tuple[int, str], dict[str, Any]] = {}
        # Legacy BF16 Parameter-level dict kept populated for any dense-only callers/tests.
        writers_param: dict[tuple[int, str], torch.nn.Parameter] = {}
        bases_param: dict[tuple[int, str], torch.Tensor] = {}

        if layers:
            for L, layer in enumerate(layers):
                for kind in kinds:
                    mod = _find_vllm_writer(layer, kind)
                    if mod is None:
                        continue
                    mode = _detect_writer_mode(mod)
                    if mode is None:
                        continue
                    key = (int(L), str(kind))
                    rec = self._snapshot_module(mod, mode, tp_rank, tp_size)
                    recs[key] = rec
                    if mode == "dense" and hasattr(mod, "weight"):
                        writers_param[key] = mod.weight
                        bases_param[key] = rec["orig_weight"]
        else:
            # Fallback to named_parameters scan (exact upstream BF16 behavior).
            for name, param in model.named_parameters():
                if param.dtype != torch.bfloat16:
                    continue
                m = _LAYER_PARAM_RE.search(name)
                if not m:
                    continue
                kind = _classify_writer(m.group(2))
                if kind is None or kind not in kinds:
                    continue
                key = (int(m.group(1)), kind)
                cpu_copy = param.detach().to("cpu", copy=True)
                if torch.cuda.is_available():
                    cpu_copy = cpu_copy.pin_memory()
                writers_param[key] = param
                bases_param[key] = cpu_copy
                recs[key] = {
                    "module": None,
                    "param": param,
                    "mode": "dense_param",
                    "tp_rank": tp_rank,
                    "tp_size": tp_size,
                    "in_local": int(param.shape[1]),
                    "out_local": int(param.shape[0]),
                    "in_total": int(param.shape[1]),
                    "is_row_sharded": False,
                    "orig_weight": cpu_copy,
                    "edited": False,
                }

        # Pre-index local base safetensors if any quantized writer exists so missing files fail immediately.
        quant_keys = [k for k, r in recs.items() if r["mode"] in ("mxfp8_b12x", "mxfp8_kernel", "mxfp8_bf16", "fp8_block")]
        ckpt_dir = Path(base_ckpt_path) if base_ckpt_path and Path(base_ckpt_path).is_dir() else None
        bmap: dict[str, str] = {}
        matched_ckpt: dict[tuple[int, str], str] = {}
        if quant_keys:
            if ckpt_dir is None:
                raise RuntimeError(
                    f"quantized vLLM writers {quant_keys[:4]} require a local base_ckpt_path directory; got {base_ckpt_path!r}"
                )
            bmap = weight_map(ckpt_dir)
            matched_ckpt = match_writer_keys(bmap, quant_keys) or {}
            missing_keys = [k for k in quant_keys if k not in matched_ckpt]
            if missing_keys:
                raise RuntimeError(
                    f"could not match quantized vLLM writers {missing_keys[:4]} in safetensors index of {ckpt_dir}"
                )

        self._sparrow_recs = recs
        self._sparrow_ckpt_dir = ckpt_dir
        self._sparrow_bmap = bmap
        self._sparrow_matched_ckpt = matched_ckpt
        self._sparrow_writers = writers_param
        self._sparrow_bases = bases_param
        self._sparrow_dirty: set[tuple[int, str]] = set()
        self._sparrow_active_dir: str | None = None

        mode_counts: dict[str, int] = {}
        for r in recs.values():
            mode_counts[r["mode"]] = mode_counts.get(r["mode"], 0) + 1
        out: dict[str, Any] = {
            "n_writers": len(recs),
            "n_attn": sum(1 for _, k in recs if k == "attn"),
            "n_mlp": sum(1 for _, k in recs if k == "mlp"),
        }
        # Preserve exact dict keys for upstream BF16 unit test when all writers are dense BF16 on TP=1!
        if any(m != "dense" for m in mode_counts) or tp_size > 1:
            out["modes"] = mode_counts
            out["tp_rank"] = tp_rank
            out["tp_size"] = tp_size
        return out

    def _snapshot_module(self, mod: nn.Module, mode: str, tp_rank: int, tp_size: int) -> dict[str, Any]:
        in_local = int(getattr(mod, "input_size_per_partition", 0) or 0)
        out_local = int(getattr(mod, "output_size_per_partition", 0) or 0)
        in_total = int(getattr(mod, "input_size", in_local * tp_size) or in_local * tp_size)
        is_row_sharded = tp_size > 1 and in_local > 0 and in_local * tp_size == in_total

        rec: dict[str, Any] = {
            "module": mod,
            "mode": mode,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "in_local": in_local,
            "out_local": out_local,
            "in_total": in_total,
            "is_row_sharded": is_row_sharded,
            "edited": False,
        }
        if mode == "dense":
            cpu_copy = mod.weight.detach().to("cpu", copy=True)
            if torch.cuda.is_available():
                cpu_copy = cpu_copy.pin_memory()
            rec["orig_weight"] = cpu_copy
            rec["in_local"] = int(cpu_copy.shape[1])
            rec["out_local"] = int(cpu_copy.shape[0])
            if in_total == 0:
                rec["in_total"] = rec["in_local"] * tp_size if getattr(mod, "input_dim", None) == 1 else rec["in_local"]
            rec["is_row_sharded"] = tp_size > 1 and (
                getattr(mod, "input_dim", None) == 1
                or (rec["in_local"] * tp_size == rec["in_total"])
            )
        elif mode == "mxfp8_b12x":
            rec["orig_b12x"] = _clone_b12x_packed(mod.b12x_mxfp8_packed_weight)
            rec["device_attr"] = next(iter(rec["orig_b12x"].keys()))
        elif mode == "mxfp8_kernel":
            rec["orig_weight"] = mod.weight.data.detach().cpu().clone()
            rec["orig_scale"] = mod.weight_scale.data.detach().cpu().clone()
        elif mode == "mxfp8_bf16":
            rec["orig_weight"] = mod.weight.data.detach().cpu().clone()
            for extra in ("_gemv_weight", "_gemv_scale", "fp8_weight", "fp8_weight_scale"):
                if hasattr(mod, extra) and isinstance(getattr(mod, extra), torch.Tensor):
                    rec[f"orig_{extra}"] = getattr(mod, extra).detach().cpu().clone()
        elif mode == "fp8_block":
            rec["orig_weight"] = mod.weight.data.detach().cpu().clone()
            rec["orig_scale"] = mod.weight_scale_inv.data.detach().cpu().clone()
        return rec

    def _ensure_quant_w0(self, key: tuple[int, str], rec: dict[str, Any]) -> None:
        """Lazily load and cache this TP rank's float32 base slice `w0_f32` from local base safetensors."""
        if "w0_f32" in rec:
            return
        from safetensors import safe_open

        ckpt_dir = self._sparrow_ckpt_dir
        bmap = self._sparrow_bmap
        tname = self._sparrow_matched_ckpt[key]
        w_shard = bmap[tname]
        stem = tname.removesuffix(".weight")
        s_name = next((stem + s for s in (".scale", ".weight_scale_inv", ".weight_scale") if stem + s in bmap), None)
        if s_name is None:
            raise RuntimeError(f"no companion scale tensor found for {tname} in {ckpt_dir}")
        with safe_open(ckpt_dir / w_shard, framework="pt", device="cpu") as f:
            w0_raw = f.get_tensor(tname)
        with safe_open(ckpt_dir / bmap[s_name], framework="pt", device="cpu") as sf:
            s0_raw = sf.get_tensor(s_name)
        w0_full_f32 = dequantize_fp8_block(w0_raw, s0_raw)
        rows, cols = w0_full_f32.shape
        tp_rank, tp_size = rec["tp_rank"], rec["tp_size"]
        in_local = rec["in_local"] or (cols // tp_size if rec["is_row_sharded"] else cols)
        out_local = rec["out_local"] or rows
        is_row_sharded = cols != in_local
        k0 = tp_rank * in_local if is_row_sharded else 0
        k1 = k0 + in_local
        rec["in_local"] = in_local
        rec["out_local"] = out_local
        rec["in_total"] = cols
        rec["is_row_sharded"] = is_row_sharded
        rec["w0_f32"] = w0_full_f32[:, k0:k1].contiguous()
        bm = (rows + s0_raw.shape[0] - 1) // s0_raw.shape[0]
        bk = (cols + s0_raw.shape[1] - 1) // s0_raw.shape[1]
        rec["block_size"] = (bm, bk)
        rec["orig_scale_dtype"] = s0_raw.dtype

    @torch.no_grad()
    def _restore_one(self, rec: dict[str, Any]) -> None:
        mode = rec["mode"]
        if mode == "dense_param":
            rec["param"].data.copy_(rec["orig_weight"], non_blocking=False)
        else:
            mod = rec["module"]
            if mode == "dense":
                mod.weight.data.copy_(rec["orig_weight"].to(mod.weight.device, non_blocking=False))
            elif mode == "mxfp8_b12x":
                _restore_b12x_packed(mod.b12x_mxfp8_packed_weight, rec["orig_b12x"])
            elif mode == "mxfp8_kernel":
                mod.weight.data.copy_(rec["orig_weight"].to(mod.weight.device, non_blocking=False))
                mod.weight_scale.data.copy_(rec["orig_scale"].to(mod.weight_scale.device, non_blocking=False))
            elif mode == "mxfp8_bf16":
                mod.weight.data.copy_(rec["orig_weight"].to(mod.weight.device, non_blocking=False))
                for extra in ("_gemv_weight", "_gemv_scale", "fp8_weight", "fp8_weight_scale"):
                    k = f"orig_{extra}"
                    if k in rec:
                        getattr(mod, extra).data.copy_(rec[k].to(getattr(mod, extra).device, non_blocking=False))
            elif mode == "fp8_block":
                mod.weight.data.copy_(rec["orig_weight"].to(mod.weight.device, non_blocking=False))
                mod.weight_scale_inv.data.copy_(rec["orig_scale"].to(mod.weight_scale_inv.device, non_blocking=False))
        rec["edited"] = False

    @torch.no_grad()
    def apply_lora_dir(self, lora_dir: str | None) -> dict[str, Any]:
        if not hasattr(self, "_sparrow_recs"):
            self.init_bf16_base()
        norm_dir = str(Path(lora_dir).resolve()) if lora_dir else None
        if norm_dir == self._sparrow_active_dir:
            return {"changed": False, "n_patched": len(self._sparrow_dirty)}

        t0 = time.perf_counter()
        # 1. Restore any previously patched writers back to exact base weights (bit-identical).
        for key in list(self._sparrow_dirty):
            self._restore_one(self._sparrow_recs[key])
        self._sparrow_dirty.clear()

        # 2. If an edit is requested, merge its PEFT LoRA deltas into the corresponding writers.
        n_patched = 0
        if norm_dir is not None:
            from safetensors import safe_open

            lpath = Path(norm_dir)
            cfg = json.loads((lpath / "adapter_config.json").read_text())
            scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
            sf_path = lpath / "adapter_model.safetensors"
            pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118 - safetensors safe_open is not directly iterable
                    m = _LORA_KEY_RE.search(k)
                    if not m:
                        continue
                    kind = _classify_writer(m.group(2))
                    if kind is None:
                        continue
                    key = (int(m.group(1)), kind)
                    pairs.setdefault(key, {})[m.group(3)] = f.get_tensor(k)

            for key, ab in pairs.items():
                if "lora_A" not in ab or "lora_B" not in ab:
                    continue
                if key not in self._sparrow_recs:
                    raise KeyError(f"vLLM model has no editable writer for {key}")
                rec = self._sparrow_recs[key]
                mode = rec["mode"]

                if mode in ("dense", "dense_param"):
                    param = rec["param"] if mode == "dense_param" else rec["module"].weight
                    dev = param.device
                    A = ab["lora_A"].to(dev, torch.float32)
                    B = ab["lora_B"].to(dev, torch.float32)
                    dW_full = (B @ A) * scaling
                    if float(dW_full.abs().max()) == 0.0:
                        continue
                    if rec["is_row_sharded"]:
                        k0 = rec["tp_rank"] * rec["in_local"]
                        k1 = k0 + rec["in_local"]
                        dW_local = dW_full[:, k0:k1]
                    else:
                        dW_local = dW_full
                    if tuple(dW_local.shape) != tuple(param.shape):
                        raise ValueError(
                            f"Shape mismatch for {key}: dW={tuple(dW_local.shape)} vs param={tuple(param.shape)}"
                        )
                    merged = (rec["orig_weight"].to(dev, torch.float32) + dW_local).to(param.dtype)
                    param.data.copy_(merged)
                else:
                    self._ensure_quant_w0(key, rec)
                    mod = rec["module"]
                    # Compute dW_full on CPU or CUDA (small: [5120, 4096] via rank-128 matmul takes <1ms)
                    compute_dev = mod.weight.device if hasattr(mod, "weight") else torch.device("cpu")
                    A = ab["lora_A"].to(compute_dev, torch.float32)
                    B = ab["lora_B"].to(compute_dev, torch.float32)
                    dW_full = ((B @ A) * scaling).cpu()
                    if float(dW_full.abs().max()) == 0.0:
                        continue
                    if rec["is_row_sharded"]:
                        if tuple(dW_full.shape) != (rec["out_local"], rec["in_total"]):
                            raise ValueError(
                                f"Shape mismatch for sharded {key}: dW={tuple(dW_full.shape)} vs "
                                f"expected {(rec['out_local'], rec['in_total'])}"
                            )
                        k0 = rec["tp_rank"] * rec["in_local"]
                        k1 = k0 + rec["in_local"]
                        dW_local = dW_full[:, k0:k1].contiguous()
                    else:
                        if tuple(dW_full.shape) != (rec["out_local"], rec["in_local"]):
                            raise ValueError(
                                f"Shape mismatch for {key}: dW={tuple(dW_full.shape)} vs "
                                f"expected {(rec['out_local'], rec['in_local'])}"
                            )
                        dW_local = dW_full

                    w_new_f32 = rec["w0_f32"] + dW_local
                    bm, bk = rec["block_size"]

                    if mode == "mxfp8_kernel":
                        w_q, s_q_2d = quantize_fp8_ue8m0_block(w_new_f32, (bm, bk))
                        s_u8 = s_q_2d.view(torch.uint8).repeat_interleave(bm, dim=0)[: w_q.shape[0]].contiguous()
                        dev = mod.weight.device
                        w_proc, s_proc = _transform_mxfp8_via_kernel(mod, w_q, s_u8, dev)
                        if w_proc.shape != mod.weight.shape:
                            raise RuntimeError(f"MXFP8 weight shape mismatch {w_proc.shape} != {mod.weight.shape}")
                        if s_proc.shape != mod.weight_scale.shape:
                            raise RuntimeError(
                                f"MXFP8 scale shape mismatch {s_proc.shape} != {mod.weight_scale.shape}"
                            )
                        mod.weight.data.copy_(w_proc)
                        mod.weight_scale.data.copy_(s_proc)
                    elif mode == "mxfp8_b12x":
                        from vllm.utils.b12x import get_b12x_mxfp8_linear as _import_b12x_mxfp8
                        from vllm.utils.b12x import reuse_packed_weight_storage

                        w_q, s_q_2d = quantize_fp8_ue8m0_block(w_new_f32, (bm, bk))
                        s_u8 = s_q_2d.view(torch.uint8).repeat_interleave(bm, dim=0)[: w_q.shape[0]].contiguous()
                        packed_cur = mod.b12x_mxfp8_packed_weight
                        cur = packed_cur
                        for part in rec["device_attr"].split("."):
                            cur = getattr(cur, part)
                        dev = cur.device
                        mxfp8 = _import_b12x_mxfp8()
                        packed_new = mxfp8.pack_weight(w_q.to(dev), s_u8.to(dev))
                        mod.b12x_mxfp8_packed_weight = reuse_packed_weight_storage(packed_cur, packed_new)
                    elif mode == "mxfp8_bf16":
                        w_q, s_q_2d = quantize_fp8_ue8m0_block(w_new_f32, (bm, bk))
                        w_deq = dequantize_fp8_block(w_q, s_q_2d).to(mod.weight.dtype)
                        mod.weight.data.copy_(w_deq.to(mod.weight.device))
                    elif mode == "fp8_block":
                        w_q, s_q = _quantize_fp8_f32_block(w_new_f32, (bm, bk))
                        s_q = s_q.to(rec["orig_scale_dtype"])
                        dev = mod.weight.device
                        if mod.weight.shape == w_q.shape:
                            w_ed = w_q
                        elif mod.weight.shape == (w_q.shape[1], w_q.shape[0]):
                            w_ed = w_q.t().contiguous()
                        else:
                            raise RuntimeError(f"fp8_block weight shape mismatch {mod.weight.shape} vs {w_q.shape}")
                        mod.weight.data.copy_(w_ed.to(dev))
                        mod.weight_scale_inv.data.copy_(s_q.to(dev))
                    else:
                        raise NotImplementedError(f"unsupported mode {mode!r} for {key}")

                rec["edited"] = True
                self._sparrow_dirty.add(key)
                n_patched += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._sparrow_active_dir = norm_dir
        return {
            "changed": True,
            "n_patched": n_patched,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    @torch.no_grad()
    def verify_base_exact(self) -> dict[str, Any]:
        """Assert live GPU writer weights match snapshotted clean base bit-for-bit (max_diff == 0.0)."""
        if not hasattr(self, "_sparrow_recs"):
            return {"tp_rank": _tp_rank_and_size()[0], "max_diff": -1.0, "n_checked": 0, "active_dir": None}
        tp_rank, _ = _tp_rank_and_size()
        max_diff = 0.0
        for rec in self._sparrow_recs.values():
            mode = rec["mode"]
            if mode == "dense_param":
                d = (rec["param"].data.cpu().float() - rec["orig_weight"].float()).abs().max().item()
                max_diff = max(max_diff, float(d))
            elif mode in ("dense", "mxfp8_bf16"):
                d = (rec["module"].weight.data.cpu().float() - rec["orig_weight"].float()).abs().max().item()
                max_diff = max(max_diff, float(d))
            elif mode == "mxfp8_kernel":
                mod = rec["module"]
                dw = (mod.weight.data.cpu().view(torch.uint8) != rec["orig_weight"].view(torch.uint8)).sum().item()
                ds = (
                    mod.weight_scale.data.cpu().view(torch.uint8) != rec["orig_scale"].view(torch.uint8)
                ).sum().item()
                max_diff = max(max_diff, float(dw + ds))
            elif mode == "fp8_block":
                mod = rec["module"]
                dw = (mod.weight.data.cpu().view(torch.uint8) != rec["orig_weight"].view(torch.uint8)).sum().item()
                ds = (mod.weight_scale_inv.data.cpu().float() - rec["orig_scale"].float()).abs().max().item()
                max_diff = max(max_diff, float(dw) + float(ds))
            elif mode == "mxfp8_b12x":
                cur_map = _clone_b12x_packed(rec["module"].b12x_mxfp8_packed_weight)
                for p, orig_t in rec["orig_b12x"].items():
                    if not torch.equal(cur_map[p], orig_t):
                        max_diff = max(max_diff, 1.0)
        return {
            "tp_rank": tp_rank,
            "max_diff": max_diff,
            "n_checked": len(self._sparrow_recs),
            "n_dirty": len(self._sparrow_dirty),
            "active_dir": self._sparrow_active_dir,
        }


def _build_sampling_params(sampling: dict[str, Any], stop_token_ids: list[int] | None):
    from vllm import SamplingParams

    temp = float(sampling.get("temperature", 0.0))
    kw: dict[str, Any] = {
        "max_tokens": int(sampling.get("max_tokens", 128)),
        "temperature": temp,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "detokenize": False,
    }
    if temp > 0.0:
        if sampling.get("top_p") is not None:
            kw["top_p"] = float(sampling["top_p"])
        if sampling.get("top_k") is not None:
            kw["top_k"] = int(sampling["top_k"])
        if sampling.get("min_p") is not None and float(sampling["min_p"]) > 0.0:
            kw["min_p"] = float(sampling["min_p"])
        if sampling.get("seed") is not None:
            kw["seed"] = int(sampling["seed"])
    if stop_token_ids:
        kw["stop_token_ids"] = [int(x) for x in stop_token_ids]
    return SamplingParams(**kw)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Persistent vLLM HTTP server with in-place BF16/MXFP8 delta patching")
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--gpu-mem", type=float, default=0.89)
    p.add_argument("--kv-cache-dtype", default=None)
    p.add_argument("--tokenizer-mode", default=None)
    p.add_argument("--config-format", default=None)
    p.add_argument("--load-format", default=None)
    p.add_argument("--language-model-only", action="store_true")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--mtp-tokens", type=int, default=0)
    p.add_argument("--engram-cpu-offload", action="store_true", default=None)
    p.add_argument("--no-engram-cpu-offload", dest="engram_cpu_offload", action="store_false")
    p.add_argument("--writer-kinds", default="attn,mlp", help="Comma-separated writer kinds to snapshot (e.g. attn)")
    args = p.parse_args(argv)

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    is_v41 = _is_deepseek_v41_path(args.model)
    writer_kinds = tuple(k.strip() for k in args.writer_kinds.split(",") if k.strip())

    kw: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_mem,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
        "enforce_eager": args.enforce_eager,
        "worker_extension_cls": "sparrow.backends.vllm_patch_server.BF16PatchExtension",
    }
    if is_v41:
        kw["kv_cache_dtype"] = args.kv_cache_dtype or "fp8"
        kw["attention_config"] = {
            "backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        }
        # Disable FlashInfer MoE autotune (~2.3h per boot on B200) while keeping SM100 FP4 MoE & CUDA graphs ON.
        kw["kernel_config"] = {"enable_flashinfer_autotune": False}
        use_engram_cpu = (args.tp <= 2) if args.engram_cpu_offload is None else bool(args.engram_cpu_offload)
        if use_engram_cpu:
            kw["engram_config"] = {"cpu_offload": True}
    else:
        if args.kv_cache_dtype:
            kw["kv_cache_dtype"] = args.kv_cache_dtype
        if args.engram_cpu_offload:
            kw["engram_config"] = {"cpu_offload": True}

    if args.tokenizer_mode:
        kw["tokenizer_mode"] = args.tokenizer_mode
    if args.config_format:
        kw["config_format"] = args.config_format
    if args.load_format:
        kw["load_format"] = args.load_format
    if args.language_model_only:
        kw["language_model_only"] = True
    if args.mtp_tokens > 0:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": args.mtp_tokens}

    log.info(
        "Booting vLLM patch server (model=%s, deepseek_v41=%s, tp=%d, kv=%s, writers=%s)",
        args.model,
        is_v41,
        args.tp,
        kw.get("kv_cache_dtype", "auto"),
        writer_kinds,
    )
    t0 = time.time()
    llm = LLM(**kw)
    init_res = llm.collective_rpc("init_bf16_base", args=(args.model, writer_kinds))
    info = init_res[0]
    log.info("vLLM ready in %.1fs across %d TP rank(s): %s", time.time() - t0, len(init_res), info)

    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": args.model, "deepseek_v41": is_v41, **info})
            elif self.path == "/verify_base":
                with lock:
                    res = llm.collective_rpc("verify_base_exact")
                self._send(200, {"ranks": res, "max_diff": max(r["max_diff"] for r in res)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/generate":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt_ids = req["prompt_token_ids"]
                sampling = req.get("sampling") or {}
                stop_ids = req.get("stop_token_ids")
                lora_dir = req.get("lora_dir")

                with lock:
                    patch_all = llm.collective_rpc("apply_lora_dir", args=(lora_dir,))
                    patch_res = patch_all[0]
                    if any(r["n_patched"] != patch_res["n_patched"] for r in patch_all):
                        raise RuntimeError(f"TP rank patch count mismatch: {patch_all}")
                    if patch_res.get("changed"):
                        llm.reset_prefix_cache()
                        log.info(
                            "patched lora_dir=%s -> %d writers in %.1fms",
                            Path(lora_dir).name if lora_dir else "BASE",
                            patch_res["n_patched"],
                            patch_res.get("ms", 0.0),
                        )
                    if not prompt_ids:
                        self._send(200, {"token_ids": []})
                        return
                    sp = _build_sampling_params(sampling, stop_ids)
                    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
                    t_gen = time.perf_counter()
                    outputs = llm.generate(prompts, sp, use_tqdm=False)
                    out_ids = [list(o.outputs[0].token_ids) for o in outputs]
                    dt = time.perf_counter() - t_gen
                    ntok = sum(len(x) for x in out_ids)
                    log.info(
                        "generate n=%d max=%d -> %d tok in %.2fs (%.0f tok/s)",
                        len(prompts),
                        sp.max_tokens,
                        ntok,
                        dt,
                        ntok / max(dt, 1e-6),
                    )
                self._send(200, {"token_ids": out_ids})
            except Exception as exc:
                log.exception("generate failed")
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("listening on http://%s:%d", args.host, args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
