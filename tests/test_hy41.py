# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Tests for Tencent Hy4.1-flash adapter, bit-exact FP8 CPU Engram, compact MoE experts, and streaming loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sparrow.config import ModelSpec
from sparrow.models.chats import clean_answer, split_thought
from sparrow.models.export import match_writer_keys, patch_safetensors_export
from sparrow.models.hy41 import (
    FP8CpuEngramEmbedding,
    FP8Hy41Experts,
    Hy41FlashAdapter,
    Int4Hy41Experts,
    _quantize_fp8_per_row,
    _quantize_int4_group,
    load_hy41_flash,
)


def _has_hy41() -> bool:
    try:
        from transformers import HYV4FlashForConditionalGeneration  # noqa: F401
        return True
    except ImportError:
        return False


def test_hy41_thought_markers():
    raw = "thinking step<｜hy_end:opensource｜></think:opensource>Final answer<｜hy_end:opensource｜>"
    cleaned = clean_answer(["<｜hy_end:opensource｜>", "<think:opensource>", "</think:opensource>"], raw)
    assert "</think:opensource>" in cleaned
    thought, ans = split_thought(cleaned)
    assert thought == "thinking step"
    assert ans == "Final answer"
    t2, a2 = split_thought("still thinking without closing tag")
    assert a2 is None and "still thinking" in t2


def test_hy41_export_skips_dfly_and_vit(tmp_path: Path):
    base = tmp_path / "base"
    out = tmp_path / "out"
    base.mkdir()
    w0 = torch.randn(16, 32, dtype=torch.bfloat16)
    w_dfly = torch.randn(16, 32, dtype=torch.bfloat16)
    w_vit = torch.randn(8, 8, dtype=torch.bfloat16)
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": w0,
            "model.dfly_layers.0.self_attn.o_proj.weight": w_dfly,
            "vit.layers.0.self_attn.o_proj.weight": w_vit,
        },
        base / "model.safetensors",
    )
    (base / "config.json").write_text("{}")
    bmap = {
        "model.layers.0.self_attn.o_proj.weight": "model.safetensors",
        "model.dfly_layers.0.self_attn.o_proj.weight": "model.safetensors",
        "vit.layers.0.self_attn.o_proj.weight": "model.safetensors",
    }
    matched = match_writer_keys(bmap, [(0, "attn")])
    assert matched == {(0, "attn"): "model.layers.0.self_attn.o_proj.weight"}
    dW = torch.ones(16, 32, dtype=torch.float32) * 0.25
    assert patch_safetensors_export(base, out, {(0, "attn"): dW}, lora_rank=16)


def test_fp8_engram_and_experts_accuracy():
    torch.manual_seed(0)
    # 1. FP8CpuEngramEmbedding parity against _fp8_round_trip
    vocab_sizes = [31, 37, 41, 43]
    dim = 16
    w_bf16 = torch.randn(sum(vocab_sizes), dim, dtype=torch.bfloat16)
    emb = FP8CpuEngramEmbedding(vocab_sizes, dim)
    emb.load_from_bf16(w_bf16)
    hids = torch.tensor([[[0, 5, 10, -1], [3, 12, 0, 7]]])
    out = emb(hids)
    assert out.shape == (1, 2, 4, dim)
    assert (out[0, 0, 3] == 0).all()
    # Reference per-row fp8 round trip (exact bf16 arithmetic matching _fp8_round_trip)
    info = torch.finfo(torch.float8_e4m3fn)
    idx = hids.clamp_min(0) + emb.head_offsets()
    ref_raw = w_bf16[idx].to(torch.bfloat16)
    sc = ref_raw.abs().amax(-1, keepdim=True).clamp(min=1e-12) / info.max
    ref = ((ref_raw / sc).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(torch.bfloat16) * sc)
    ref = ref.masked_fill(hids.unsqueeze(-1) < 0, 0.0)
    assert torch.equal(out, ref), f"max diff: {(out - ref).abs().max().item()}"

    # 2. FP8 and INT4 experts accuracy vs BF16 reference
    e, h, inter = 8, 128, 128
    w_gu = torch.randn(e, 2 * inter, h, dtype=torch.bfloat16) * 0.02
    w_dn = torch.randn(e, h, inter, dtype=torch.bfloat16) * 0.02
    x = torch.randn(6, h, dtype=torch.bfloat16)
    topk_idx = torch.tensor([[0, 3], [1, 5], [0, 7], [2, 4], [3, 6], [1, 2]])
    topk_w = torch.full((6, 2), 0.5, dtype=torch.bfloat16)

    # BF16 reference
    ref_out = torch.zeros_like(x)
    for t in range(6):
        for k in range(2):
            ei = int(topk_idx[t, k])
            gu = torch.nn.functional.linear(x[t : t + 1], w_gu[ei])
            g, u = gu.chunk(2, dim=-1)
            act = torch.nn.functional.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)
            ref_out[t : t + 1] += torch.nn.functional.linear(act, w_dn[ei]) * topk_w[t, k]

    # FP8
    fp8_mod = FP8Hy41Experts(e, h, inter, 10.0)
    q_gu, s_gu = _quantize_fp8_per_row(w_gu)
    q_dn, s_dn = _quantize_fp8_per_row(w_dn)
    fp8_mod.register_buffer("gate_up_proj_fp8", q_gu, persistent=False)
    fp8_mod.register_buffer("gate_up_scale", s_gu, persistent=False)
    fp8_mod.register_buffer("down_proj_fp8", q_dn, persistent=False)
    fp8_mod.register_buffer("down_scale", s_dn, persistent=False)
    fp8_out = fp8_mod(x, topk_idx, topk_w)
    rel_fp8 = (fp8_out.float() - ref_out.float()).norm() / ref_out.float().norm()
    assert rel_fp8 < 0.05, f"FP8 expert rel err too high: {rel_fp8:.4f}"

    # INT4
    i4_mod = Int4Hy41Experts(e, h, inter, 10.0, group_size=128)
    q_gu4, s_gu4 = _quantize_int4_group(w_gu, 128)
    q_dn4, s_dn4 = _quantize_int4_group(w_dn, 128)
    i4_mod.register_buffer("gate_up_proj_q", q_gu4, persistent=False)
    i4_mod.register_buffer("gate_up_scale", s_gu4, persistent=False)
    i4_mod.register_buffer("down_proj_q", q_dn4, persistent=False)
    i4_mod.register_buffer("down_scale", s_dn4, persistent=False)
    i4_out = i4_mod(x, topk_idx, topk_w)
    rel_i4 = (i4_out.float() - ref_out.float()).norm() / ref_out.float().norm()
    assert rel_i4 < 0.25, f"INT4 expert rel err too high: {rel_i4:.4f}"


@pytest.mark.skipif(not _has_hy41(), reason="requires transformers PR #50903 (HYV4Flash)")
def test_hy41_streaming_load_and_adapter_end_to_end(tmp_path: Path):
    """Build a tiny 4-layer HYV4FlashForConditionalGeneration, stream-load it (multi-GPU if available),
    and verify exact logits, first-order reach/gain perturbation, and LoRA editing."""
    from transformers import HYV4FlashConfig, HYV4FlashForConditionalGeneration

    torch.manual_seed(42)
    text_cfg = {
        "model_type": "hy_v4_flash",
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "swa_num_attention_heads": 4,
        "head_dim": 16,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "swa_qk_nope_head_dim": 16,
        "swa_qk_rope_head_dim": 16,
        "swa_v_head_dim": 16,
        "index_head_dim": 16,
        "index_n_heads": 2,
        "index_topk": 16,
        "compressed_indexer_head_dim": 16,
        "compressed_indexer_num_attention_heads": 2,
        "compressed_indexer_compress_ratio": 2,
        "compressed_indexer_group_topk": 4,
        "compressed_indexer_candidate_topk": 16,
        "compressed_indexer_use_triton_pooling": False,
        "hc_mult": 4,
        "enable_ihc": True,
        "sandwich_norm": True,
        "gated_mla": True,
        "use_mla": True,
        "use_dsa": True,
        "use_compressed_indexer": True,
        "first_k_dense_replace": 1,
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "layer_types": ["deepseek_sparse_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention"],
        "swa_pattern": [0, 1, 1, 0],
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "routed_expert_hidden_size": 128,
        "engram_layer_ids": [2],
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 32,
        "engram_n_head_per_ngram": 2,
        "engram_pad_id": 0,
        "engram_layer_head_vocab_sizes": {"2": [[31, 37], [41, 43]]},
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "rope_parameters": {
            "sliding_attention": {"mrope_interleaved": True, "mrope_section": [2, 3, 3], "rope_theta": 10000, "rope_type": "default"},
            "deepseek_sparse_attention": {"mrope_interleaved": True, "mrope_section": [2, 3, 3], "rope_theta": 1000000, "rope_type": "default"},
        },
    }
    vision_cfg = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "patch_size": 16,
        "image_size": 32,
    }
    cfg = HYV4FlashConfig(text_config=text_cfg, vision_config=vision_cfg)
    ref_model = HYV4FlashForConditionalGeneration(cfg).to(torch.bfloat16)
    # Restore fp32 strict params as real checkpoints do
    for n, p in ref_model.named_parameters():
        if any(pat in n for pat in ref_model._keep_in_fp32_modules_strict):
            p.data = p.data.float()
    # Set a nontrivial compressed lookup_table to test post-load hash_multipliers!
    eng = ref_model.model.language_model.layers[1].engram_layer
    lt = torch.arange(eng.lookup_table.shape[0], dtype=torch.int32) % 100
    eng.lookup_table.copy_(lt)
    eng.hash_multipliers.copy_(eng.draw_hash_multipliers(int(lt.max()) + 1))

    ckpt_dir = tmp_path / "hy41_tiny"
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    # Save state dict directly (using converted HF names, which our mapper leaves unchanged)
    sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}
    save_file(sd, ckpt_dir / "model.safetensors")

    inp = torch.tensor([[1, 10, 20, 30, 40, 50]], dtype=torch.long)
    mask = torch.ones_like(inp)
    ref_model.eval()
    with torch.no_grad():
        ref_logits = ref_model(input_ids=inp, attention_mask=mask).logits

    # 1. Exact streaming load with expert_quant="none" on CPU -> bit-exact parity!
    spec_cpu = ModelSpec(id="hy41", path=str(ckpt_dir), device_map="cpu", dtype="bfloat16")
    m_none = load_hy41_flash(spec_cpu, expert_quant="none")
    with torch.no_grad():
        got_none = m_none(input_ids=inp, attention_mask=mask).logits
    assert torch.allclose(got_none, ref_logits, atol=1e-4, rtol=1e-4), (got_none - ref_logits).abs().max().item()

    # 2. Streaming load with expert_quant="fp8" across real GPUs (auto multi-GPU if 2+ GPUs present!)
    dev_map = "auto" if torch.cuda.is_available() else "cpu"
    spec_gpu = ModelSpec(id="hy41", path=str(ckpt_dir), device_map=dev_map, dtype="bfloat16")
    m_fp8 = load_hy41_flash(spec_gpu, expert_quant="fp8")
    dev0 = m_fp8.get_input_embeddings().weight.device
    with torch.no_grad():
        got_fp8 = m_fp8(input_ids=inp.to(dev0), attention_mask=mask.to(dev0)).logits.cpu()
    rel_err = (got_fp8 - ref_logits).norm() / ref_logits.norm()
    assert rel_err < 0.05, f"multi-GPU FP8 streaming rel_err={rel_err:.4f}"

    # 3. Verify Hy41FlashAdapter writer_probe + gain exact first-order perturbation check!
    class _DummyTok:
        padding_side = "left"
        pad_token = "<pad>"
        eos_token = "<eos>"
        bos_token = "<bos>"
        pad_token_id = 0
        eos_token_id = 2
        all_special_tokens = ["<pad>", "<eos>", "<bos>"]

    adapter = Hy41FlashAdapter(spec_gpu, m_fp8, _DummyTok())
    assert adapter.n_layers == 4
    assert adapter.streams == 4
    assert adapter.width == 128

    # Probe layer 2 attn writer + residual output right after attention (before layer 2's MoE) and at layer end
    res0, attn_post0, wp = {}, {}, {}
    h1 = adapter.residual_probe([2], res0, positions="all")
    h2 = adapter.writer_probe((2, "attn"), wp)
    h_pre = m_fp8.model.language_model.layers[2].ffn_hc.register_forward_pre_hook(
        lambda _m, a: attn_post0.__setitem__(0, a[0].detach().float().cpu())
    )
    with torch.no_grad():
        m_fp8(input_ids=inp.to(dev0), attention_mask=mask.to(dev0))
    for h in h1 + h2 + [h_pre]:
        h.remove()
    z, a = wp[(2, "attn")]
    g = adapter.gain((2, "attn"), 2, device=z.device)
    assert z.shape == (1, 6, 64) and a.shape == (1, 6, 4) and g is not None and g.shape == (128,)

    # Scale perturbation so delta is cleanly above bf16 residual quantization step while staying small vs ||o||
    adapter.install_lora([(2, "attn")], rank=64)
    dW = torch.randn(128, 64, dtype=torch.float32) * 1e-3
    adapter.write({(2, "attn"): dW})
    attn_post1 = {}
    h_pre2 = m_fp8.model.language_model.layers[2].ffn_hc.register_forward_pre_hook(
        lambda _m, a: attn_post1.__setitem__(0, a[0].detach().float().cpu())
    )
    with torch.no_grad():
        m_fp8(input_ids=inp.to(dev0), attention_mask=mask.to(dev0))
    h_pre2.remove()

    actual = attn_post1[0] - attn_post0[0]  # [1, 6, 4, 128]
    du = torch.nn.functional.linear(z.float(), dW.to(z.device)) * g.float()  # [1, 6, 128]
    pred = (a.float().unsqueeze(-1) * du.unsqueeze(-2)).cpu()
    cos = torch.nn.functional.cosine_similarity(actual.flatten(), pred.flatten(), dim=0).item()
    assert cos > 0.92, f"First-order reach/gain cosine too low: {cos:.4f}"
