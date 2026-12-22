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
_NON_TEXT_PREFIXES = ("mtp.", "model.visual.", "visual.", "vision_tower.", "vision_model.", "multi_modal_projector.")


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
        if kind == "mlp":
            paths = (*paths, "mlp.fc2_latent_proj")
        suffixes = tuple(f".{stem}.{layer}.{p}.weight" for stem in ("layers", "h") for p in paths)
        hits = [k for k in text_keys if k.endswith(suffixes)]
        if len(hits) != 1:
            return None
        matched[(layer, kind)] = hits[0]
    return matched


def _truncate_rank(dW: Tensor, rank: int | None) -> Tensor:
    """Rank-r SVD truncation in float32 (matches `ModelAdapter.write` + `merge_and_unload`)."""
    t = dW.detach().cpu().float()
    if rank is None or rank <= 0 or rank >= min(t.shape):
        return t
    U, Sv, Vh = torch.linalg.svd(t, full_matrices=False)
    return (U[:, :rank] * Sv[:rank]) @ Vh[:rank]


def patch_safetensors_export(
    base: Path,
    out: Path,
    dWs: Mapping[tuple[int, str], Tensor],
    *,
    lora_rank: int | None = None,
) -> bool:
    """Fast, exact safetensors patch export directly from a local base checkpoint (no GPU / full model load).

    Untouched shards (vision tower, MTP, n-gram embeddings, unedited layers) are copied verbatim; only shards
    holding edited writers are rewritten with `(W0.float() + dW_r).to(W0.dtype)`. Preserves exact base tensor names
    (e.g. `model.language_model.*`) and shard layout. Returns False if `base` is not a compatible safetensors folder.
    """
    if base.resolve() == out.resolve():
        raise ValueError(f"export output directory must differ from base checkpoint directory: {out}")
    bmap = weight_map(base)
    if not bmap:
        return False
    matched = match_writer_keys(bmap, list(dWs))
    if matched is None:
        return False

    # Validate shapes before touching `out`
    by_shard: dict[str, dict[str, Tensor]] = {}
    for wkey, tname in matched.items():
        shard = bmap[tname]
        with safe_open(base / shard, "pt") as f:
            shp = tuple(f.get_slice(tname).get_shape())
        if shp != tuple(dWs[wkey].shape):
            log.warning("patch export shape mismatch for %s (%s): base %s vs dW %s; falling back",
                        wkey, tname, shp, tuple(dWs[wkey].shape))
            return False
        by_shard.setdefault(shard, {})[tname] = dWs[wkey]

    out.mkdir(parents=True, exist_ok=True)
    for stale in (*out.glob("*.safetensors"), out / INDEX):
        if stale.exists():
            stale.unlink()

    all_shards = sorted(set(bmap.values()))
    for shard in all_shards:
        src = (base / shard).resolve()
        dst = out / shard
        edits = by_shard.get(shard)
        if not edits:
            shutil.copy2(src, dst)
            continue
        with safe_open(src, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            meta.setdefault("format", "pt")
            tensors = {}
            for k in f.keys():  # noqa: SIM118
                t = f.get_tensor(k)
                if k in edits:
                    t = (t.float() + _truncate_rank(edits[k], lora_rank)).to(t.dtype)
                tensors[k] = t
        save_file(tensors, dst, metadata=meta)

    if (base / INDEX).exists():
        shutil.copy2((base / INDEX).resolve(), out / INDEX)
    files = restore_base_files(base, out)
    log.info("patch export %s: patched %d/%d shards (%d writers), copied %d base files",
             out, len(by_shard), len(all_shards), len(matched), len(files))
    return True
