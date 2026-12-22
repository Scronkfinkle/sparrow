# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Tests for direct safetensors patch export (`patch_safetensors_export` / `match_writer_keys`)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sparrow.models.export import match_writer_keys, patch_safetensors_export, weight_map


def test_patch_safetensors_export_preserves_vlm_and_mtp(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    out = tmp_path / "out"

    # Two shards: shard 1 has vision + mtp (must stay untouched), shard 2 has language_model layers
    vis = torch.randn(4, 4, dtype=torch.bfloat16)
    mtp = torch.randn(4, 4, dtype=torch.bfloat16)
    w0 = torch.randn(4, 6, dtype=torch.bfloat16)
    w1 = torch.randn(4, 6, dtype=torch.bfloat16)
    save_file({"model.visual.patch.weight": vis, "mtp.layers.0.self_attn.o_proj.weight": mtp},
              base / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
    save_file({
        "model.language_model.layers.0.linear_attn.out_proj.weight": w0,
        "model.language_model.layers.1.self_attn.o_proj.weight": w1,
    }, base / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
    idx = {
        "metadata": {"total_size": 123},
        "weight_map": {
            "model.visual.patch.weight": "model-00001-of-00002.safetensors",
            "mtp.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
            "model.language_model.layers.0.linear_attn.out_proj.weight": "model-00002-of-00002.safetensors",
            "model.language_model.layers.1.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
        },
    }
    (base / "model.safetensors.index.json").write_text(json.dumps(idx))
    (base / "config.json").write_text('{"model_type": "qwen4_moe"}')

    # Verify match_writer_keys ignores mtp.layers.0.* and maps uniquely to language_model
    bmap = weight_map(base)
    m = match_writer_keys(bmap, [(0, "attn"), (1, "attn")])
    assert m == {
        (0, "attn"): "model.language_model.layers.0.linear_attn.out_proj.weight",
        (1, "attn"): "model.language_model.layers.1.self_attn.o_proj.weight",
    }

    dW0 = torch.full((4, 6), 0.25, dtype=torch.float32)
    assert patch_safetensors_export(base, out, {(0, "attn"): dW0}, lora_rank=128)
    # Re-exporting over read-only copied base files (e.g. HF 0444 blobs like tiktoken.model) must succeed
    (out / "config.json").chmod(0o444)
    assert patch_safetensors_export(base, out, {(0, "attn"): dW0}, lora_rank=128)
    assert weight_map(out) == bmap
    assert (out / "config.json").read_text() == '{"model_type": "qwen4_moe"}'

    with safe_open(out / "model-00001-of-00002.safetensors", "pt") as f:
        assert torch.equal(f.get_tensor("model.visual.patch.weight"), vis)
        assert torch.equal(f.get_tensor("mtp.layers.0.self_attn.o_proj.weight"), mtp)
    with safe_open(out / "model-00002-of-00002.safetensors", "pt") as f:
        got0 = f.get_tensor("model.language_model.layers.0.linear_attn.out_proj.weight")
        got1 = f.get_tensor("model.language_model.layers.1.self_attn.o_proj.weight")
        assert torch.equal(got0, (w0.float() + dW0).to(torch.bfloat16))
        assert torch.equal(got1, w1)
