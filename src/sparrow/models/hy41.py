# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Adapter and streaming memory-compact loader for Tencent Hy4.1-flash (`HYV4FlashForConditionalGeneration`).

Architecture summary (verified against `tencent/Hy4.1-flash`, transformers PR #50903):
- 42 hybrid decoder layers (`model.language_model.layers`): 12 DeepSeek Sparse Attention (`indexed_attention`) and
  30 Sliding-Window Attention (`sliding_attention`), all Gated MLA with BF16 `self_attn.o_proj` writers.
- 1 dense MLP layer (`L0`) + 41 LatentMoE layers (`L1..L41`, 512 routed experts × 16 active + 1 shared expert).
- Identity Hyper-Connections (iHC) with `S = hc_mult = 4` streams: each layer outputs `[b, s, 4, H]`, `attn_hc`
  and `ffn_hc` return `(post, out)` where `post [b, s, 4]` is the per-token stream write weight and streams carry
  unattenuated (`stream_gain = None`, exact identity residual addition).
- Sandwich post-norm `post_self_attn_layernorm` (`HYV4FlashRMSNorm`) sits between `self_attn.o_proj` and the iHC
  residual add, so `ModelAdapter.writer_probe` multiplies `post * (1/rms(o))` and `ModelAdapter.gain` captures the
  exact per-dimension RMSNorm weight.
- 4 Engram n-gram lookup tables (`engram_layer_ids = [2, 12, 22, 32]`, 63.5B params = 126.7 GB BF16): `HYV4FlashEngramLayer`
  applies per-row E4M3 FP8 round-trip (`_fp8_round_trip`) to every looked-up row on every forward pass in BF16.
  `FP8CpuEngramEmbedding` pre-stores the 4 tables on CPU RAM in exact per-row E4M3 FP8 (`~66 GB` RAM total) with
  100% bit-exact parity to BF16 Engram.
- Routed expert stacks (`41 × 512` experts = `297 GB` BF16): `load_hy41_flash` streams shards one at a time from a
  local BF16 safetensors folder and quantizes *only* `HYV4FlashExperts` (`fp8` ~149 GB VRAM or `int4` ~77 GB VRAM,
  controlled by `HY41_EXPERT_QUANT`, default `fp8`) while keeping every `self_attn.o_proj` in exact BF16 so CPU
  safetensors patch export produces a genuine BF16 checkpoint.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from sparrow.config import ModelSpec
from sparrow.models.base import WriterKey
from sparrow.models.export import resolve_local
from sparrow.models.generic import GenericAdapter

log = logging.getLogger(__name__)

MODEL_TYPES = (
    "hy_v4_flash",
    "hy_v4_flash_text",
    "HYV4FlashForConditionalGeneration",
    "HYV4FlashForCausalLM",
)
HC_NAMES = {"attn": "attn_hc", "mlp": "ffn_hc"}
_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


# ---------------------------------------------------------------------------
# Bit-Exact FP8 CPU Engram Table
# ---------------------------------------------------------------------------


class FP8CpuEngramEmbedding(nn.Module):
    """Drop-in replacement for `HYV4FlashEngramEmbedding` storing weights on CPU in per-row E4M3 FP8.

    Because `HYV4FlashEngramLayer.forward` runs `_fp8_round_trip` (per-row `float8_e4m3fn` with scale
    `amax(dim=-1) / 448.0`) on every lookup, pre-quantizing each row once on CPU RAM halves memory
    (126.7 GB -> ~66.0 GB) while matching BF16 forward outputs bit-for-bit.
    """

    def __init__(self, head_vocab_sizes: list[int], embedding_dim: int):
        super().__init__()
        self.head_vocab_sizes = list(head_vocab_sizes)
        self.num_embeddings = int(sum(head_vocab_sizes))
        self.embedding_dim = int(embedding_dim)
        self.offsets = nn.Buffer(self.head_offsets(), persistent=False)
        # Kept permanently on CPU (not moved by `.to(cuda)` or `accelerate.dispatch_model`).
        self.weight_fp8: Tensor | None = None
        self.row_scale: Tensor | None = None

    def head_offsets(self) -> Tensor:
        return torch.tensor([0] + self.head_vocab_sizes[:-1], dtype=torch.long).cumsum(0)

    def _apply(self, fn, recurse=True):
        # Allow offsets to move, but keep the huge CPU tables permanently pinned to CPU.
        if self.offsets is not None:
            self.offsets = fn(self.offsets)
        return self

    @torch.no_grad()
    def load_from_bf16(self, weight: Any, chunk_rows: int = 2_097_152) -> None:
        """Quantize a `[N, D]` BF16 tensor or safetensors slice on CPU in streaming chunks matching `_fp8_round_trip` bit-for-bit."""
        shape = tuple(weight.get_shape()) if hasattr(weight, "get_shape") else tuple(weight.shape)
        n, d = shape
        assert n == self.num_embeddings and d == self.embedding_dim, (shape, (self.num_embeddings, self.embedding_dim))
        w_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device="cpu")
        scales = torch.empty((n, 1), dtype=torch.bfloat16, device="cpu")
        qdev = torch.device("cuda:0") if torch.cuda.is_available() and n >= 1_000_000 else torch.device("cpu")
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            blk = weight[start:end].to(device=qdev, dtype=torch.bfloat16)
            s = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / _FP8_MAX
            q = (blk / s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            w_fp8[start:end] = q.to("cpu")
            scales[start:end] = s.to("cpu")
        self.weight_fp8 = w_fp8
        self.row_scale = scales

    def forward(self, hash_ids: Tensor) -> Tensor:
        assert self.weight_fp8 is not None and self.row_scale is not None, "FP8CpuEngramEmbedding not loaded"
        dev = hash_ids.device
        idx = (hash_ids.clamp_min(0) + self.offsets.to(dev)).to("cpu", non_blocking=False)
        flat = idx.reshape(-1)
        w = self.weight_fp8.index_select(0, flat).to(torch.bfloat16)
        s = self.row_scale.index_select(0, flat)
        out = (w * s).view(*hash_ids.shape, self.embedding_dim).to(dev)
        return out.masked_fill(hash_ids.unsqueeze(-1) < 0, 0.0)


# ---------------------------------------------------------------------------
# Compact On-GPU Routed Expert Stacks (FP8 or Group-128 INT4) + Triton MoE Kernels
# ---------------------------------------------------------------------------

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _fp8_moe_gemm_kernel(
        x_ptr, w_ptr, scale_ptr, out_ptr,
        order_ptr, block_e_ptr, row_start_ptr, row_end_ptr, weights_ptr,
        N, K,
        stride_xm, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn,
        stride_om, stride_on,
        TOPK: tl.constexpr,
        DIV_TOPK: tl.constexpr,
        MUL_WEIGHT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        e = tl.load(block_e_ptr + pid_m).to(tl.int64)
        r_start = tl.load(row_start_ptr + pid_m)
        r_end = tl.load(row_end_ptr + pid_m)

        rm = tl.arange(0, BLOCK_M)
        mask_m = (r_start + rm) < r_end
        flat_idx = tl.load(order_ptr + r_start + rm, mask=mask_m, other=0).to(tl.int64)
        x_row = flat_idx // TOPK if DIV_TOPK else flat_idx

        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = rn < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_base = w_ptr + e * stride_we + rn[:, None] * stride_wn

        for k in range(0, K, BLOCK_K):
            rk = k + tl.arange(0, BLOCK_K)
            mask_k = rk < K
            a = tl.load(
                x_ptr + x_row[:, None] * stride_xm + rk[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            b_fp8 = tl.load(
                w_base + rk[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc = tl.dot(a, tl.trans(b_fp8.to(tl.bfloat16)), acc)

        sc = tl.load(scale_ptr + e * stride_se + rn * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * sc[None, :]
        if MUL_WEIGHT:
            wt = tl.load(weights_ptr + flat_idx, mask=mask_m, other=0.0).to(tl.float32)
            acc = acc * wt[:, None]

        tl.store(
            out_ptr + flat_idx[:, None] * stride_om + rn[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _int4_moe_gemm_kernel(
        x_ptr, w_q_ptr, scale_ptr, out_ptr,
        order_ptr, block_e_ptr, row_start_ptr, row_end_ptr, weights_ptr,
        N, K,
        stride_xm, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn, stride_sg,
        stride_om, stride_on,
        TOPK: tl.constexpr,
        DIV_TOPK: tl.constexpr,
        MUL_WEIGHT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HALF_GROUP: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        e = tl.load(block_e_ptr + pid_m).to(tl.int64)
        r_start = tl.load(row_start_ptr + pid_m)
        r_end = tl.load(row_end_ptr + pid_m)

        rm = tl.arange(0, BLOCK_M)
        mask_m = (r_start + rm) < r_end
        flat_idx = tl.load(order_ptr + r_start + rm, mask=mask_m, other=0).to(tl.int64)
        x_row = flat_idx // TOPK if DIV_TOPK else flat_idx

        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = rn < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_base = w_q_ptr + e * stride_we + rn[:, None] * stride_wn
        s_base = scale_ptr + e * stride_se + rn * stride_sn

        rkh = tl.arange(0, HALF_GROUP)
        n_groups = K // (2 * HALF_GROUP)

        for g in range(0, n_groups):
            k_base = g * (2 * HALF_GROUP)
            rk_even = k_base + 2 * rkh
            rk_odd = rk_even + 1

            a_even = tl.load(
                x_ptr + x_row[:, None] * stride_xm + rk_even[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            a_odd = tl.load(
                x_ptr + x_row[:, None] * stride_xm + rk_odd[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            pk = tl.load(
                w_base + (g * HALF_GROUP + rkh)[None, :] * stride_wk,
                mask=mask_n[:, None],
                other=0,
            )
            w_lo = ((pk & 0x0F).to(tl.int8) - 8).to(tl.bfloat16)
            w_hi = (((pk >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16)

            sc = tl.load(s_base + g * stride_sg, mask=mask_n, other=0.0).to(tl.float32)
            acc += (tl.dot(a_even, tl.trans(w_lo)) + tl.dot(a_odd, tl.trans(w_hi))) * sc[None, :]

        if MUL_WEIGHT:
            wt = tl.load(weights_ptr + flat_idx, mask=mask_m, other=0.0).to(tl.float32)
            acc = acc * wt[:, None]

        tl.store(
            out_ptr + flat_idx[:, None] * stride_om + rn[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _plan_moe_blocks(top_k_index: Tensor, num_experts: int, block_m: int) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    flat_e = top_k_index.reshape(-1)
    order = torch.argsort(flat_e, stable=False)
    sorted_e = flat_e[order]
    counts = torch.bincount(sorted_e, minlength=num_experts + 1)[:num_experts]
    nb = (counts + block_m - 1) // block_m
    total_blocks = int(nb.sum().item())
    dev = top_k_index.device
    if total_blocks == 0:
        empty = torch.empty(0, dtype=torch.int64, device=dev)
        return order, empty, empty, empty, 0
    block_e = torch.repeat_interleave(torch.arange(num_experts, device=dev, dtype=torch.int32), nb)
    e_starts = torch.cumsum(counts, 0) - counts
    b_starts = torch.cumsum(nb, 0) - nb
    local_b = torch.arange(total_blocks, device=dev, dtype=torch.int64) - b_starts[block_e]
    row_start = e_starts[block_e] + local_b * block_m
    row_end = torch.minimum(row_start + block_m, e_starts[block_e] + counts[block_e])
    return order, block_e, row_start, row_end, total_blocks


def _quantize_fp8_per_row(w: Any, device: str | torch.device = "cpu") -> tuple[Tensor, Tensor]:
    """`[E, out, in]` BF16 tensor or safetensors slice -> `(weight_fp8 [E, out, in], scale [E, out, 1] fp32)`."""
    e, o, i = tuple(w.get_shape()) if hasattr(w, "get_shape") else tuple(w.shape)
    dev = torch.device(device)
    w_fp8 = torch.empty((e, o, i), dtype=torch.float8_e4m3fn, device=dev)
    scale = torch.empty((e, o, 1), dtype=torch.float32, device=dev)
    step = 64
    for s0 in range(0, e, step):
        s1 = min(s0 + step, e)
        blk = w[s0:s1].to(device=dev, dtype=torch.float32)
        sc = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / _FP8_MAX
        w_fp8[s0:s1] = (blk / sc).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        scale[s0:s1] = sc
    return w_fp8, scale


def _quantize_int4_group(w: Any, group_size: int = 128, device: str | torch.device = "cpu") -> tuple[Tensor, Tensor]:
    """Symmetric signed int4 `[-7, 7]` packed 2-per-byte `uint8` (`[E, out, in//2]`) + `bf16` group scales."""
    e, o, i = tuple(w.get_shape()) if hasattr(w, "get_shape") else tuple(w.shape)
    assert i % group_size == 0 and group_size % 2 == 0, (i, group_size)
    dev = torch.device(device)
    ng = i // group_size
    packed = torch.empty((e, o, i // 2), dtype=torch.uint8, device=dev)
    scales = torch.empty((e, o, ng), dtype=torch.bfloat16, device=dev)
    step = 64
    for s0 in range(0, e, step):
        s1 = min(s0 + step, e)
        blk = w[s0:s1].to(device=dev, dtype=torch.float32).view(s1 - s0, o, ng, group_size)
        sc = blk.abs().amax(dim=-1).clamp(min=1e-12) / 7.0  # [step, o, ng]
        q = torch.round(blk / sc.unsqueeze(-1)).clamp(-7, 7).to(torch.int8) + 8  # [1..15] in uint4
        q = q.to(torch.uint8).view(s1 - s0, o, i)
        packed[s0:s1] = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
        scales[s0:s1] = sc.to(torch.bfloat16)
    return packed, scales


class FP8Hy41Experts(nn.Module):
    """Per-row E4M3 FP8 drop-in replacement for `HYV4FlashExperts` (halves expert VRAM: 297 GB -> 149 GB)."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, swiglu_limit: float):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.swiglu_limit = swiglu_limit
        self.register_buffer("gate_up_proj_fp8", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=False)
        self.register_buffer("gate_up_scale", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("down_proj_fp8", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=False)
        self.register_buffer("down_scale", torch.empty(0, dtype=torch.float32), persistent=False)

    def _apply_gate(self, gate_up: Tensor) -> Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(min=None, max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return F.silu(gate) * up

    def forward(self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        if _HAS_TRITON and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16:
            return self._forward_triton(hidden_states, top_k_index, top_k_weights)
        dtype = hidden_states.dtype
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            w_gu = self.gate_up_proj_fp8[e].to(dtype) * self.gate_up_scale[e].to(dtype)
            gate_up = F.linear(x, w_gu)
            act = self._apply_gate(gate_up)
            w_dn = self.down_proj_fp8[e].to(dtype) * self.down_scale[e].to(dtype)
            out = F.linear(act, w_dn) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(dtype))
        return final_hidden_states

    def _forward_triton(self, x: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        T, H = x.shape
        topk = top_k_index.shape[1]
        N_gu = 2 * self.intermediate_dim
        block_m = 16 if T <= 128 else 32
        with torch.cuda.device(x.device):
            order, block_e, row_start, row_end, total_blocks = _plan_moe_blocks(top_k_index, self.num_experts, block_m)
            if total_blocks == 0:
                return torch.zeros_like(x)
            x_c = x.contiguous()
            s_gu = self.gate_up_scale.squeeze(-1).contiguous()
            s_dn = self.down_scale.squeeze(-1).contiguous()
            gu_out = torch.empty((T * topk, N_gu), dtype=x.dtype, device=x.device)
            _fp8_moe_gemm_kernel[(total_blocks, triton.cdiv(N_gu, 64))](
                x_c, self.gate_up_proj_fp8, s_gu, gu_out,
                order, block_e, row_start, row_end, top_k_weights,
                N_gu, H,
                x_c.stride(0), x_c.stride(1),
                self.gate_up_proj_fp8.stride(0), self.gate_up_proj_fp8.stride(1), self.gate_up_proj_fp8.stride(2),
                s_gu.stride(0), s_gu.stride(1),
                gu_out.stride(0), gu_out.stride(1),
                TOPK=topk, DIV_TOPK=True, MUL_WEIGHT=False,
                BLOCK_M=block_m, BLOCK_N=64, BLOCK_K=128,
                num_warps=4, num_stages=3,
            )
            act = self._apply_gate(gu_out).contiguous()
            del gu_out
            dn_out = torch.zeros((T * topk, H), dtype=x.dtype, device=x.device)
            w_flat = top_k_weights.reshape(-1).contiguous()
            _fp8_moe_gemm_kernel[(total_blocks, triton.cdiv(H, 64))](
                act, self.down_proj_fp8, s_dn, dn_out,
                order, block_e, row_start, row_end, w_flat,
                H, self.intermediate_dim,
                act.stride(0), act.stride(1),
                self.down_proj_fp8.stride(0), self.down_proj_fp8.stride(1), self.down_proj_fp8.stride(2),
                s_dn.stride(0), s_dn.stride(1),
                dn_out.stride(0), dn_out.stride(1),
                TOPK=topk, DIV_TOPK=False, MUL_WEIGHT=True,
                BLOCK_M=block_m, BLOCK_N=64, BLOCK_K=128,
                num_warps=4, num_stages=3,
            )
            return dn_out.view(T, topk, H).sum(dim=1)


class Int4Hy41Experts(nn.Module):
    """Group-128 symmetric INT4 drop-in replacement for `HYV4FlashExperts` (quarters expert VRAM: 297 GB -> 77 GB)."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, swiglu_limit: float,
                 group_size: int = 128):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.swiglu_limit = swiglu_limit
        self.group_size = group_size
        self.register_buffer("gate_up_proj_q", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("gate_up_scale", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("down_proj_q", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("down_scale", torch.empty(0, dtype=torch.bfloat16), persistent=False)

    def _dequant(self, packed: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
        lo = (packed & 0x0F).to(torch.int8) - 8
        hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        out_dim = packed.shape[0]
        w = torch.stack((lo, hi), dim=-1).reshape(out_dim, -1, self.group_size).to(dtype)
        return (w * scales.to(dtype).unsqueeze(-1)).reshape(out_dim, -1)

    def _apply_gate(self, gate_up: Tensor) -> Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(min=None, max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return F.silu(gate) * up

    def forward(self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        if (_HAS_TRITON and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                and self.hidden_dim % self.group_size == 0 and self.intermediate_dim % self.group_size == 0):
            return self._forward_triton(hidden_states, top_k_index, top_k_weights)
        dtype = hidden_states.dtype
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            w_gu = self._dequant(self.gate_up_proj_q[e], self.gate_up_scale[e], dtype)
            gate_up = F.linear(x, w_gu)
            act = self._apply_gate(gate_up)
            w_dn = self._dequant(self.down_proj_q[e], self.down_scale[e], dtype)
            out = F.linear(act, w_dn) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(dtype))
        return final_hidden_states

    def _forward_triton(self, x: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        T, H = x.shape
        topk = top_k_index.shape[1]
        N_gu = 2 * self.intermediate_dim
        half_group = self.group_size // 2
        block_m = 16 if T <= 128 else 32
        with torch.cuda.device(x.device):
            order, block_e, row_start, row_end, total_blocks = _plan_moe_blocks(top_k_index, self.num_experts, block_m)
            if total_blocks == 0:
                return torch.zeros_like(x)
            x_c = x.contiguous()
            gu_out = torch.empty((T * topk, N_gu), dtype=x.dtype, device=x.device)
            _int4_moe_gemm_kernel[(total_blocks, triton.cdiv(N_gu, 64))](
                x_c, self.gate_up_proj_q, self.gate_up_scale, gu_out,
                order, block_e, row_start, row_end, top_k_weights,
                N_gu, H,
                x_c.stride(0), x_c.stride(1),
                self.gate_up_proj_q.stride(0), self.gate_up_proj_q.stride(1), self.gate_up_proj_q.stride(2),
                self.gate_up_scale.stride(0), self.gate_up_scale.stride(1), self.gate_up_scale.stride(2),
                gu_out.stride(0), gu_out.stride(1),
                TOPK=topk, DIV_TOPK=True, MUL_WEIGHT=False,
                BLOCK_M=block_m, BLOCK_N=64, HALF_GROUP=half_group,
                num_warps=4, num_stages=2,
            )
            act = self._apply_gate(gu_out).contiguous()
            del gu_out
            dn_out = torch.zeros((T * topk, H), dtype=x.dtype, device=x.device)
            w_flat = top_k_weights.reshape(-1).contiguous()
            _int4_moe_gemm_kernel[(total_blocks, triton.cdiv(H, 64))](
                act, self.down_proj_q, self.down_scale, dn_out,
                order, block_e, row_start, row_end, w_flat,
                H, self.intermediate_dim,
                act.stride(0), act.stride(1),
                self.down_proj_q.stride(0), self.down_proj_q.stride(1), self.down_proj_q.stride(2),
                self.down_scale.stride(0), self.down_scale.stride(1), self.down_scale.stride(2),
                dn_out.stride(0), dn_out.stride(1),
                TOPK=topk, DIV_TOPK=False, MUL_WEIGHT=True,
                BLOCK_M=block_m, BLOCK_N=64, HALF_GROUP=half_group,
                num_warps=4, num_stages=2,
            )
            return dn_out.view(T, topk, H).sum(dim=1)


# ---------------------------------------------------------------------------
# Streaming Multi-GPU Loader for Local BF16 Hy4.1-flash Checkpoints
# ---------------------------------------------------------------------------


def _apply_conversion_rules(key: str, conv_ops) -> str:
    for op in conv_ops:
        sp = getattr(op, "source_patterns", None)
        tp = getattr(op, "target_patterns", None)
        if not sp or not tp:
            continue
        sp_list = sp if isinstance(sp, list) else [sp]
        tp_list = tp if isinstance(tp, list) else [tp]
        if len(tp_list) != 1:
            continue
        for pat in sp_list:
            new_k = re.sub(pat, tp_list[0], key)
            if new_k != key:
                key = new_k
                break
    return key


def _set_nested_tensor(root: nn.Module, dotted_key: str, value: Tensor, is_param: bool) -> None:
    parts = dotted_key.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if is_param:
        setattr(mod, leaf, nn.Parameter(value, requires_grad=False))
    else:
        mod.register_buffer(leaf, value, persistent=True)


def _layer_device_map(n_layers: int, n_gpus: int, device_map: Any) -> dict[str, str]:
    """Balanced multi-GPU device map putting `vision_tower`/`patch_merger` on CPU and splitting text layers cleanly."""
    if isinstance(device_map, dict):
        return {k: (f"cuda:{v}" if isinstance(v, int) else str(v)) for k, v in device_map.items()}
    if n_gpus <= 0 or device_map == "cpu":
        dev = "cpu"
        dmap = {"model.vision_tower": "cpu", "model.language_model.embed_tokens": dev,
                "model.language_model.norm": dev, "model.language_model.hc_head": dev,
                "model.language_model.rotary_emb": dev, "lm_head": dev}
        for i in range(n_layers):
            dmap[f"model.language_model.layers.{i}"] = dev
        return dmap
    if isinstance(device_map, str) and device_map.startswith("cuda"):
        dev = device_map
        dmap = {"model.vision_tower": "cpu", "model.language_model.embed_tokens": dev,
                "model.language_model.norm": dev, "model.language_model.hc_head": dev,
                "model.language_model.rotary_emb": dev, "lm_head": dev}
        for i in range(n_layers):
            dmap[f"model.language_model.layers.{i}"] = dev
        return dmap
    # Auto split across `n_gpus`: put slightly more layers on early GPUs so the last GPU keeps headroom for fp32 lm_head + logits.
    dmap: dict[str, str] = {"model.vision_tower": "cpu"}
    if n_gpus == 1:
        split = [n_layers]
    elif n_gpus == 2:
        # L0 is dense (small); L1..L41 are MoE -> put L0..L21 (21 MoE) on cuda:0, L22..L41 (20 MoE + lm_head) on cuda:1.
        split = [min(n_layers, (n_layers // 2) + 1), n_layers]
    else:
        per = (n_layers + n_gpus - 1) // n_gpus
        split = [min(n_layers, (g + 1) * per) for g in range(n_gpus)]
    dmap["model.language_model.embed_tokens"] = "cuda:0"
    dmap["model.language_model.rotary_emb"] = "cuda:0"
    g = 0
    for i in range(n_layers):
        while g < len(split) - 1 and i >= split[g]:
            g += 1
        dmap[f"model.language_model.layers.{i}"] = f"cuda:{g}"
    last = f"cuda:{n_gpus - 1}"
    dmap["model.language_model.norm"] = last
    dmap["model.language_model.hc_head"] = last
    dmap["lm_head"] = last
    return dmap


def _target_device_for_key(key: str, dmap: dict[str, str]) -> str:
    if key.startswith("model.vision_tower"):
        return dmap.get("model.vision_tower", "cpu")
    if key.startswith("lm_head"):
        return dmap.get("lm_head", "cuda:0")
    m = re.match(r"^(model\.language_model\.layers\.\d+)\.", key)
    if m and m.group(1) in dmap:
        return dmap[m.group(1)]
    for prefix, dev in dmap.items():
        if key == prefix or key.startswith(prefix + "."):
            return dev
    return "cpu"


def _is_fp32_strict(key: str, strict_patterns: list[str]) -> bool:
    return any(p in key for p in strict_patterns)


def _hy41_chunked_eager_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float,
    dropout: float | int = 0.0,
    **kwargs,
):
    """Bit-exact chunked-Q eager sink attention preventing O(B*H*S^2) fp32 OOM during long prefills."""
    from transformers.models.hy_v4_flash.modeling_hy_v4_flash import eager_attention_forward, repeat_kv

    q_len = query.shape[2]
    if q_len <= 128:
        return eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    key_t = key_states.transpose(2, 3)
    bsz, n_heads, _, v_dim = value_states.shape
    out = torch.empty((bsz, q_len, n_heads, v_dim), dtype=value_states.dtype, device=query.device)
    chunk = 128
    sinks_base = module.sinks.reshape(1, -1, 1, 1) if module.sinks is not None else None
    for q0 in range(0, q_len, chunk):
        q1 = min(q0 + chunk, q_len)
        w = torch.matmul(query[:, :, q0:q1, :], key_t) * scaling
        if attention_mask is not None:
            am = attention_mask[:, :, q0:q1, :] if attention_mask.shape[2] == q_len else attention_mask
            w = w + am
        if sinks_base is not None:
            sinks = sinks_base.expand(bsz, -1, q1 - q0, -1)
            w = torch.cat([w, sinks], dim=-1)
        w = w - w.max(dim=-1, keepdim=True).values
        probs = F.softmax(w, dim=-1, dtype=w.dtype)
        if sinks_base is not None:
            probs = probs[..., :-1]
        if dropout > 0.0 and module.training:
            probs = F.dropout(probs, p=dropout, training=True)
        out[:, q0:q1, :, :] = torch.matmul(probs.to(value_states.dtype), value_states).transpose(1, 2)
    return out, None


def load_hy41_flash(spec: ModelSpec, *, expert_quant: str | None = None):
    """Stream-load `HYV4FlashForConditionalGeneration` from a local BF16 safetensors folder.

    - Converts the 4 Engram lookup tables (126.7 GB BF16) on the fly to bit-exact CPU per-row FP8 (~66 GB RAM).
    - Quantizes the 41 `HYV4FlashExperts` stacks on the fly (`fp8` ~149 GB VRAM, `int4` ~77 GB VRAM, or `none` BF16).
    - Keeps every `self_attn.o_proj` and all non-expert backbone weights in exact BF16 (or FP32 for `_keep_in_fp32_modules_strict`).
    """
    from accelerate import dispatch_model
    from transformers import AutoConfig, HYV4FlashForConditionalGeneration
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    local = resolve_local(spec.path)
    if local is None:
        raise FileNotFoundError(f"Hy4.1-flash streaming loader requires a local safetensors folder, got: {spec.path}")

    mode = (expert_quant or os.environ.get("HY41_EXPERT_QUANT", "fp8")).strip().lower()
    if mode not in ("fp8", "int4", "none"):
        raise ValueError(f"HY41_EXPERT_QUANT must be 'fp8', 'int4', or 'none', got {mode!r}")

    if "hy41_chunked_eager" not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register("hy41_chunked_eager", _hy41_chunked_eager_attention)

    cfg = AutoConfig.from_pretrained(local)
    cfg.text_config._attn_implementation = "hy41_chunked_eager"
    with torch.device("meta"):
        model = HYV4FlashForConditionalGeneration(cfg)

    conv_ops = get_model_conversion_mapping(model)
    strict_fp32 = list(getattr(model, "_keep_in_fp32_modules_strict", ()))
    text_cfg = cfg.get_text_config()
    n_layers = int(text_cfg.num_hidden_layers)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dmap = _layer_device_map(n_layers, n_gpus, spec.device_map)
    log.info("Hy4.1-flash streaming load: %s (expert_quant=%s, n_gpus=%d, layers=%d)", local, mode, n_gpus, n_layers)

    # Record original param/buffer sets before swapping Engram & Experts modules
    param_keys = set(dict(model.named_parameters()).keys())
    buffer_keys = set(dict(model.named_buffers()).keys())

    # Replace Engram embedding modules with bit-exact FP8 CPU tables
    engram_targets: dict[str, FP8CpuEngramEmbedding] = {}
    for i, layer in enumerate(model.model.language_model.layers):
        eng = getattr(layer, "engram_layer", None)
        if eng is not None:
            orig = eng.multi_head_embedding
            fp8_emb = FP8CpuEngramEmbedding(orig.head_vocab_sizes, orig.embedding.embedding_dim)
            eng.multi_head_embedding = fp8_emb
            engram_targets[f"model.language_model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight"] = fp8_emb

    # Replace MoE expert modules when expert_quant != "none"
    expert_targets: dict[str, tuple[nn.Module, str, str]] = {}
    if mode in ("fp8", "int4"):
        for i, layer in enumerate(model.model.language_model.layers):
            exp = getattr(layer.mlp, "experts", None)
            if exp is None:
                continue
            dev = dmap[f"model.language_model.layers.{i}"]
            if mode == "fp8":
                new_exp: nn.Module = FP8Hy41Experts(exp.num_experts, exp.hidden_dim, exp.intermediate_dim, exp.swiglu_limit)
            else:
                new_exp = Int4Hy41Experts(exp.num_experts, exp.hidden_dim, exp.intermediate_dim, exp.swiglu_limit)
            layer.mlp.experts = new_exp
            prefix = f"model.language_model.layers.{i}.mlp.experts"
            expert_targets[f"{prefix}.gate_up_proj"] = (new_exp, "gate_up_proj", dev)
            expert_targets[f"{prefix}.down_proj"] = (new_exp, "down_proj", dev)

    # Locate safetensors shards
    idx_file = local / "model.safetensors.index.json"
    if idx_file.exists():
        wm = json.loads(idx_file.read_text())["weight_map"]
    else:
        single = local / "model.safetensors"
        with safe_open(single, framework="pt", device="cpu") as f:
            wm = dict.fromkeys(f.keys(), "model.safetensors")

    by_shard: dict[str, list[str]] = {}
    for k, shard in wm.items():
        by_shard.setdefault(shard, []).append(k)

    base_dtype = torch.bfloat16 if spec.dtype in ("auto", "bfloat16") else getattr(torch, spec.dtype)
    loaded = 0
    for si, shard in enumerate(sorted(by_shard), 1):
        with safe_open(local / shard, framework="pt", device="cpu") as f:
            for raw_k in by_shard[shard]:
                if re.search(r"\.(mtp|dfly)", raw_k):
                    continue
                mk = _apply_conversion_rules(raw_k, conv_ops)
                if mk in engram_targets:
                    engram_targets[mk].load_from_bf16(f.get_slice(raw_k))
                    loaded += 1
                    continue
                if mk in expert_targets:
                    mod, kind, dev = expert_targets[mk]
                    sl = f.get_slice(raw_k)
                    if mode == "fp8":
                        w_q, sc = _quantize_fp8_per_row(sl, device=dev)
                        if kind == "gate_up_proj":
                            mod.register_buffer("gate_up_proj_fp8", w_q, persistent=False)
                            mod.register_buffer("gate_up_scale", sc, persistent=False)
                        else:
                            mod.register_buffer("down_proj_fp8", w_q, persistent=False)
                            mod.register_buffer("down_scale", sc, persistent=False)
                    else:
                        w_q, sc = _quantize_int4_group(sl, device=dev)
                        if kind == "gate_up_proj":
                            mod.register_buffer("gate_up_proj_q", w_q, persistent=False)
                            mod.register_buffer("gate_up_scale", sc, persistent=False)
                        else:
                            mod.register_buffer("down_proj_q", w_q, persistent=False)
                            mod.register_buffer("down_scale", sc, persistent=False)
                    del w_q, sc
                    loaded += 1
                    continue
                if mk not in param_keys and mk not in buffer_keys:
                    raise KeyError(f"Unmapped checkpoint key {raw_k!r} -> {mk!r}")
                t = f.get_tensor(raw_k)
                dev = _target_device_for_key(mk, dmap)
                is_param = mk in param_keys
                if is_param:
                    want_dtype = torch.float32 if _is_fp32_strict(mk, strict_fp32) else base_dtype
                    t = t.to(device=dev, dtype=want_dtype)
                else:
                    # Keep integer buffers (like engram lookup_table) intact; fp32 buffers stay fp32.
                    if t.is_floating_point():
                        want_dtype = torch.float32 if _is_fp32_strict(mk, strict_fp32) else t.dtype
                        t = t.to(device=dev, dtype=want_dtype)
                    else:
                        t = t.to(device=dev)
                _set_nested_tensor(model, mk, t, is_param=is_param)
                loaded += 1
        if si % 16 == 0 or si == len(by_shard):
            gc.collect()
            log.info("  streamed shard %d/%d (%d tensors loaded)", si, len(by_shard), loaded)

    # Materialize all non-persistent buffers (rotary inv_freq + engram head_vocab_sizes & hash_multipliers from loaded lookup_table!)
    rot = model.model.language_model.rotary_emb
    rot_dev = dmap.get("model.language_model.rotary_emb", "cuda:0")
    for layer_type, rope_type in rot.rope_type.items():
        fn = rot.compute_default_rope_parameters if rope_type == "default" else ROPE_INIT_FUNCTIONS[rope_type]
        inv_freq, _ = fn(rot.config, layer_type=layer_type)
        inv_freq = inv_freq.to(rot_dev)
        rot.register_buffer(f"{layer_type}_inv_freq", inv_freq, persistent=False)
        rot.register_buffer(f"{layer_type}_original_inv_freq", inv_freq.clone(), persistent=False)

    for i, layer in enumerate(model.model.language_model.layers):
        eng = getattr(layer, "engram_layer", None)
        if eng is None:
            continue
        dev = dmap[f"model.language_model.layers.{i}"]
        eng.register_buffer("head_vocab_sizes", torch.tensor(eng.config_head_vocab_sizes, device=dev), persistent=False)
        compressed_vocab_size = int(eng.lookup_table.max().item()) + 1
        hm = eng.draw_hash_multipliers(compressed_vocab_size).to(dev)
        eng.register_buffer("hash_multipliers", hm, persistent=False)
        eng.multi_head_embedding.register_buffer("offsets", eng.multi_head_embedding.head_offsets().to(dev), persistent=False)

    # Verify zero leftover meta tensors anywhere in the model
    meta_left = [k for k, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if meta_left:
        raise RuntimeError(f"Hy4.1-flash streaming load left {len(meta_left)} meta tensors: {meta_left[:10]}")

    # Wire multi-GPU accelerate dispatch hooks cleanly
    if len(set(dmap.values())) > 1:
        dispatch_model(model, device_map=dmap)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# SPARROW ModelAdapter for Tencent Hy4.1-flash
# ---------------------------------------------------------------------------


class Hy41FlashAdapter(GenericAdapter):
    """SPARROW adapter for Tencent Hy4.1-flash (4-stream iHC + sandwich post-norm + hybrid MLA + Engram)."""

    def find_streams(self) -> int:
        return int(getattr(self.text_config, "hc_mult", 4))

    def read_view(self, h: Tensor) -> Tensor:
        return h.flatten(-2) if h.dim() == 4 else h

    def injection(self, L: int, kind: str) -> tuple[nn.Module, Any] | None:
        hc = getattr(self._layers[L], HC_NAMES[kind], None)
        return None if hc is None else (hc, lambda o: o[0])  # (post, out): post [b, s, 4]

    def post_norm(self, L: int, kind: str) -> nn.Module | None:
        layer = self._layers[L]
        if kind == "attn":
            return getattr(layer, "post_self_attn_layernorm", None)
        if kind == "mlp":
            m = getattr(layer, "post_mlp_layernorm", None)
            if m is not None and not isinstance(m, nn.Identity):
                return m
            mlp = getattr(layer, "mlp", None)
            return getattr(mlp, "post_experts_norm", None) if mlp is not None else None
        return None

    def render_messages(self, msgs: list[dict], thinking: bool = False, generation_prompt: bool = True,
                        prefix: bool = True) -> str:
        """Hy4.1-flash uses `reasoning_effort='high'` (thinking) vs `'no_think'` (direct)."""
        effort = "high" if thinking else "no_think"
        text = self._template(msgs, generation_prompt, reasoning_effort=effort)
        if generation_prompt:
            tp = self.spec.think_prefix
            if thinking and tp and not text.endswith(tp):
                text += tp
            elif not thinking and prefix and self.spec.response_prefix and not text.endswith(self.spec.response_prefix):
                text += self.spec.response_prefix
        return text
