# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Finishing a merged export so the folder matches the base checkpoint apart from the edited weights.

Port of `scripts/71_restore.py` / `78_restore.py` (step 70 and 78 findings):
- the merge drops tensors transformers does not load (Qwen3.8 / Qwen4 `mtp.*`): copy them unchanged from the base
  checkpoint into the export and add them to its index;
- transformers re-serializes the config (dropping fields such as `partial_rotary_factor`) and renames the tokenizer
  class: copy the base's non-weight files over what save_pretrained wrote.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

log = logging.getLogger(__name__)

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
SKIP_NAMES = {INDEX, ".gitattributes", "README.md", ".cache", ".eval_results", ".git", ".huggingface"}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
_NON_TEXT_PREFIXES = (
    "mtp.",
    "model.dfly_layers.",
    "dfly_layers.",
    "vit.",
    "model.visual.",
    "visual.",
    "vision_tower.",
    "vision_model.",
    "multi_modal_projector.",
)


def resolve_local(path: str) -> Path | None:
    """A model path or hub id -> its local folder (hub ids: the cached snapshot, never downloaded); None if absent."""
    p = Path(path).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

    try:
        return Path(snapshot_download(path, local_files_only=True))
    except (HFValidationError, LocalEntryNotFoundError, OSError):
        return None


def weight_map(folder: Path) -> dict[str, str]:
    """tensor name -> file name of a safetensors checkpoint folder (sharded or single file)."""
    if (folder / INDEX).exists():
        return dict(json.loads((folder / INDEX).read_text())["weight_map"])
    if (folder / SINGLE).exists():
        with safe_open(folder / SINGLE, "pt") as f:
            return dict.fromkeys(f.keys(), SINGLE)
    return {}


def restore_dropped_tensors(base: Path, out: Path) -> list[str]:
    """Copy the base tensors missing from the export (e.g. `mtp.*`) into it, unchanged. Returns their names.

    A single-file export gets an index (its file is renamed `model-00001-of-00002.safetensors`) because loaders
    ignore the index next to a `model.safetensors`."""
    bmap, omap = weight_map(base), weight_map(out)
    if not bmap or not omap:
        return []
    extra = set(omap) - set(bmap)
    if extra:
        raise ValueError(f"export has tensors the base lacks (naming mismatch?): {sorted(extra)[:5]}")
    missing = {k: v for k, v in bmap.items() if k not in omap}
    if not missing:
        return []
    tensors = {}
    for shard in sorted(set(missing.values())):
        with safe_open(base / shard, "pt") as f:
            for k, s in missing.items():
                if s == shard:
                    tensors[k] = f.get_tensor(k)
    if (out / INDEX).exists():
        fn = "model-mtp.safetensors" if all(k.startswith("mtp.") for k in tensors) else "model-restored.safetensors"
        idx = json.loads((out / INDEX).read_text())
    else:
        main, fn = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        (out / SINGLE).rename(out / main)
        size = (out / main).stat().st_size
        idx = {"metadata": {"total_size": size}, "weight_map": {k: main for k in omap}}
    save_file(tensors, out / fn, metadata={"format": "pt"})
    idx["weight_map"].update({k: fn for k in tensors})
    idx["weight_map"] = dict(sorted(idx["weight_map"].items()))
    meta = idx.setdefault("metadata", {})
    meta["total_size"] = meta.get("total_size", 0) + sum(t.numel() * t.element_size() for t in tensors.values())
    (out / INDEX).write_text(json.dumps(idx, indent=2))
    return sorted(tensors)


def restore_base_files(base: Path, out: Path) -> list[str]:
    """Copy the base's non-weight files and folders (config, generation config, tokenizer, chat template, processor
    files, licence, `tokenizer-compat/`, ...) over the export. The top-level tokenizer.json / chat_template.jinja
    that save_pretrained wrote are removed if the base has none at the top level. Returns the copied names."""
    copied = []
    for p in sorted(base.iterdir()):
        if p.name in SKIP_NAMES or p.name.endswith(WEIGHT_SUFFIXES):
            continue
        dst = out / p.name
        if p.is_dir():
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(p, dst, symlinks=False)
        else:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(p.resolve(), dst)
        copied.append(p.name)
    for name in ("tokenizer.json", "chat_template.jinja"):
        if not (base / name).exists() and (out / name).exists():
            (out / name).unlink()
    return copied


def match_writer_keys(bmap: Mapping[str, str], writers: list[tuple[int, str]]) -> dict[tuple[int, str], str] | None:
    """Map each SPARROW writer `(layer, kind)` uniquely to its tensor name in a base safetensors `weight_map`.
    Returns None if any writer does not match uniquely (caller falls back to full `save_pretrained` merge)."""
    from sparrow.models.generic import WRITER_PATHS

    text_keys = [k for k in bmap if not k.startswith(_NON_TEXT_PREFIXES)]
    matched: dict[tuple[int, str], str] = {}
    for layer, kind in writers:
        paths = WRITER_PATHS.get(kind)
        if not paths:
            return None
        if kind == "attn":
            paths = (*paths, "self_attn.o_b_proj", "attn.wo_b")
        elif kind == "mlp":
            paths = (*paths, "mlp.fc2_latent_proj", "ffn.shared_experts.w2")
        exacts = tuple(f"{stem}.{layer}.{p}.weight" for stem in ("layers", "h") for p in paths)
        suffixes = tuple(f".{e}" for e in exacts)
        hits = [k for k in text_keys if k in exacts or k.endswith(suffixes)]
        if len(hits) != 1:
            return None
        matched[(layer, kind)] = hits[0]
    return matched


_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MAX_INV = 1.0 / _FP8_E4M3_MAX
_E8M0_MIN_EXP = -126  # byte 1 -> 2^-126 (avoids subnormal 0 and NaN 255)
_E8M0_MAX_EXP = 127   # byte 254 -> 2^127 (byte 255 is NaN in OCP E8M0)


def _scale_key_for(bmap: Mapping[str, str], weight_key: str) -> str | None:
    """Return the companion scale tensor name for a quantized `.weight` key, if present."""
    if not weight_key.endswith(".weight"):
        return None
    stem = weight_key[:-7]
    for suffix in (".scale", ".weight_scale_inv"):
        cand = stem + suffix
        if cand in bmap:
            return cand
    return None


def _e8m0_to_float32(scale: Tensor) -> Tensor:
    """Decode `float8_e8m0fnu` (or raw uint8 E8M0 exponent bytes) to exact float32 powers of two."""
    u8 = scale.detach().cpu().view(torch.uint8)
    if bool((u8 == 255).any()):
        raise ValueError("NaN E8M0 scale byte (255) encountered")
    e = u8.to(torch.int32)
    # IEEE-754 float32: exponent field `e` in 1..254 with zero mantissa is exactly 2^(e - 127); e==0 -> 2^-127.
    normal = (e.clamp_min(1) << 23).view(torch.float32)
    return torch.where(e == 0, torch.full_like(normal, 2.0**-127), normal)


def dequantize_fp8_block(weight: Tensor, scale: Tensor) -> Tensor:
    """Dequantize a 2D block-scaled `float8_e4m3fn` weight with `float8_e8m0fnu` or `float32` block scales.

    Matches DeepSeek-V4.1 (`inference/kernel.py`) and `transformers` FineGrainedFP8.
    """
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f"expected 2D FP8 weight and 2D block scale, got {tuple(weight.shape)} and {tuple(scale.shape)}")
    rows, cols = weight.shape
    s_rows, s_cols = scale.shape
    bm = (rows + s_rows - 1) // s_rows
    bk = (cols + s_cols - 1) // s_cols
    is_e8m0 = hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu
    s_f32 = _e8m0_to_float32(scale) if is_e8m0 else scale.detach().cpu().float()
    s_exp = s_f32.repeat_interleave(bm, dim=0)[:rows].repeat_interleave(bk, dim=1)[:, :cols]
    return weight.detach().cpu().float() * s_exp


def quantize_fp8_ue8m0_block(
    weight_f32: Tensor,
    block_size: tuple[int, int] = (32, 32),
    *,
    orig_weight: Tensor | None = None,
    orig_scale: Tensor | None = None,
    modified_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Quantize a 2D float32 weight to DeepSeek-V4.1 `float8_e4m3fn` + `float8_e8m0fnu` 2D block scales.

    Uses DeepSeek's exact IEEE-754 `fast_round_scale` (`2^ceil(log2(amax / 448))`), clamps E8M0 exponents to
    `[-126, 127]` (bytes `1..254`, never NaN `255`), and preserves untouched blocks bit-for-bit when
    `orig_weight`/`orig_scale`/`modified_mask` are supplied.
    """
    if not hasattr(torch, "float8_e8m0fnu"):
        raise RuntimeError("UE8M0 FP8 export requires PyTorch >= 2.7 (`torch.float8_e8m0fnu`)")
    if weight_f32.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got {tuple(weight_f32.shape)}")
    bm, bk = block_size
    rows, cols = weight_f32.shape
    s_rows = (rows + bm - 1) // bm
    s_cols = (cols + bk - 1) // bk
    pad_r = s_rows * bm - rows
    pad_c = s_cols * bk - cols
    w = weight_f32.detach().cpu().float()
    if pad_r or pad_c:
        w = torch.nn.functional.pad(w, (0, pad_c, 0, pad_r))
    blocks = w.reshape(s_rows, bm, s_cols, bk).permute(0, 2, 1, 3)  # [s_rows, s_cols, bm, bk]

    amax = blocks.abs().amax(dim=(-2, -1)).clamp_min(_FP8_E4M3_MAX * (2.0**_E8M0_MIN_EXP))
    # Exact fast_round_scale from DeepSeek-V4.1 inference/kernel.py: 2^ceil(log2(amax * (1/448))) via IEEE-754 bits.
    prod = (amax * _FP8_E4M3_MAX_INV).contiguous()
    bits = prod.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(_E8M0_MIN_EXP, _E8M0_MAX_EXP)
    scale_u8 = (exp + 127).to(torch.uint8)
    scale_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)

    scaled = (blocks / scale_f32[..., None, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    q_blocks = scaled.to(torch.float8_e4m3fn)
    q_full = q_blocks.permute(0, 2, 1, 3).reshape(s_rows * bm, s_cols * bk)[:rows, :cols].contiguous()
    scale_e8m0 = scale_u8.view(torch.float8_e8m0fnu).contiguous()

    if orig_weight is not None and orig_scale is not None and modified_mask is not None:
        m = modified_mask.detach().cpu().bool()
        if m.shape != (s_rows, s_cols):
            raise ValueError(f"modified_mask shape {tuple(m.shape)} != {(s_rows, s_cols)}")
        if not bool(m.all()):
            orig_u8 = orig_scale.detach().cpu().view(torch.uint8)
            scale_e8m0 = torch.where(m, scale_u8, orig_u8).view(torch.float8_e8m0fnu).contiguous()
            elem_m = m.repeat_interleave(bm, dim=0)[:rows].repeat_interleave(bk, dim=1)[:, :cols]
            q_full = torch.where(elem_m, q_full, orig_weight.detach().cpu()).contiguous()
    return q_full, scale_e8m0


def _quantize_fp8_f32_block(weight_f32: Tensor, block_size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Quantize a 2D float32 weight to `float8_e4m3fn` + `float32` 2D block scales."""
    bm, bk = block_size
    rows, cols = weight_f32.shape
    s_rows = (rows + bm - 1) // bm
    s_cols = (cols + bk - 1) // bk
    pad_r = s_rows * bm - rows
    pad_c = s_cols * bk - cols
    w = weight_f32.detach().cpu().float()
    if pad_r or pad_c:
        w = torch.nn.functional.pad(w, (0, pad_c, 0, pad_r))
    blocks = w.reshape(s_rows, bm, s_cols, bk).permute(0, 2, 1, 3)
    scale = (blocks.abs().amax(dim=(-2, -1)) * _FP8_E4M3_MAX_INV).clamp_min(1e-12)
    q = (blocks / scale[..., None, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    q_full = q.permute(0, 2, 1, 3).reshape(s_rows * bm, s_cols * bk)[:rows, :cols].contiguous()
    return q_full, scale.contiguous()


def _truncate_rank(dW: Tensor, rank: int | None) -> Tensor:
    """Rank-r SVD truncation in float32 (matches `ModelAdapter.write` + `merge_and_unload`)."""
    t = dW.detach().cpu().float()
    if rank is None or rank <= 0 or rank >= min(t.shape):
        return t
    U, Sv, Vh = torch.linalg.svd(t, full_matrices=False)
    return (U[:, :rank] * Sv[:rank]) @ Vh[:rank]


def _copy_or_link(src: Path, dst: Path, hardlink: bool) -> None:
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def patch_safetensors_export(
    base: Path,
    out: Path,
    dWs: Mapping[tuple[int, str], Tensor],
    *,
    lora_rank: int | None = None,
    hardlink_untouched: bool = False,
) -> bool:
    """Fast, exact safetensors patch export directly from a local base checkpoint (no GPU / full model load).

    Untouched shards (vision tower, MTP, n-gram/Engram embeddings, unedited layers) are copied verbatim (or
    hardlinked when `hardlink_untouched=True`); only shards holding edited writers are rewritten:
    - BF16/FP16/FP32 writers: `(W0.float() + dW_r).to(W0.dtype)`.
    - FP8 (`float8_e4m3fn`) writers with companion `.scale` / `.weight_scale_inv` (`float8_e8m0fnu` or `float32`):
      block-dequantized -> `+ dW_r` -> re-quantized on the exact DeepSeek E4M3FN + UE8M0 (or FP32) block grid,
      preserving any zero-delta blocks bit-for-bit.

    Preserves exact base tensor names and shard layout. Returns False if `base` is not a compatible safetensors folder.
    """
    if base.resolve() == out.resolve():
        raise ValueError(f"export output directory must differ from base checkpoint directory: {out}")
    bmap = weight_map(base)
    if not bmap:
        return False
    matched = match_writer_keys(bmap, list(dWs))
    if matched is None:
        return False

    # Validate shapes and precompute patched tensors (supports both dense and block-FP8 weights, same or cross shard).
    patched_tensors: dict[str, Tensor] = {}
    touched_shards: set[str] = set()
    for wkey, tname in matched.items():
        w_shard = bmap[tname]
        with safe_open(base / w_shard, framework="pt", device="cpu") as f:
            shp = tuple(f.get_slice(tname).get_shape())
            if shp != tuple(dWs[wkey].shape):
                log.warning("patch export shape mismatch for %s (%s): base %s vs dW %s; falling back",
                            wkey, tname, shp, tuple(dWs[wkey].shape))
                return False
            w0 = f.get_tensor(tname)
        delta = _truncate_rank(dWs[wkey], lora_rank)
        scale_key = _scale_key_for(bmap, tname)
        if w0.dtype == torch.float8_e4m3fn:
            if scale_key is None:
                log.warning("patch export: FP8 weight %s has no companion scale tensor; falling back", tname)
                return False
            s_shard = bmap[scale_key]
            with safe_open(base / s_shard, framework="pt", device="cpu") as sf:
                s0 = sf.get_tensor(scale_key)
            w_f32 = dequantize_fp8_block(w0, s0)
            bm = (w0.shape[0] + s0.shape[0] - 1) // s0.shape[0]
            bk = (w0.shape[1] + s0.shape[1] - 1) // s0.shape[1]
            if hasattr(torch, "float8_e8m0fnu") and s0.dtype == torch.float8_e8m0fnu:
                pad_r = s0.shape[0] * bm - w0.shape[0]
                pad_c = s0.shape[1] * bk - w0.shape[1]
                d_pad = torch.nn.functional.pad(delta, (0, pad_c, 0, pad_r)) if (pad_r or pad_c) else delta
                mod_mask = d_pad.reshape(s0.shape[0], bm, s0.shape[1], bk).ne(0).any(dim=(1, 3))
                w_new, s_new = quantize_fp8_ue8m0_block(
                    w_f32 + delta, (bm, bk), orig_weight=w0, orig_scale=s0, modified_mask=mod_mask
                )
            else:
                w_new, s_new = _quantize_fp8_f32_block(w_f32 + delta, (bm, bk))
                s_new = s_new.to(s0.dtype)
            patched_tensors[tname] = w_new
            patched_tensors[scale_key] = s_new
            touched_shards.add(w_shard)
            touched_shards.add(s_shard)
        else:
            patched_tensors[tname] = (w0.float() + delta).to(w0.dtype)
            touched_shards.add(w_shard)

    out.mkdir(parents=True, exist_ok=True)
    for stale in (*out.glob("*.safetensors"), out / INDEX):
        if stale.exists():
            stale.unlink()

    all_shards = sorted(set(bmap.values()))
    for shard in all_shards:
        src = (base / shard).resolve()
        dst = out / shard
        if shard not in touched_shards:
            _copy_or_link(src, dst, hardlink_untouched)
            continue
        with safe_open(src, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            meta.setdefault("format", "pt")
            tensors = {k: patched_tensors[k] if k in patched_tensors else f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        save_file(tensors, dst, metadata=meta)

    if (base / INDEX).exists():
        shutil.copy2((base / INDEX).resolve(), out / INDEX)
    files = restore_base_files(base, out)
    log.info("patch export %s: patched %d/%d shards (%d writers), copied %d base files",
             out, len(touched_shards), len(all_shards), len(matched), len(files))
    return True
