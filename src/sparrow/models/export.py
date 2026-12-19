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
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
SKIP_NAMES = {INDEX, ".gitattributes", "README.md", ".cache", ".eval_results", ".git", ".huggingface"}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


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
            shutil.copy2(p.resolve(), dst)
        copied.append(p.name)
    for name in ("tokenizer.json", "chat_template.jinja"):
        if not (base / name).exists() and (out / name).exists():
            (out / name).unlink()
    return copied
