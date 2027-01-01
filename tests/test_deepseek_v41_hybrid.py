# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""CPU unit tests for DeepSeek-V4.1 MXFP8 vLLM patching, float32 response KL, mHC solve, balanced device map, and Issue #3."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from test_deepseek_v41 import _FakeDeepSeekV41Model, _FakeDS41Tokenizer
from torch import nn

from sparrow.backends.vllm_backend import EphemeralLoraCache
from sparrow.backends.vllm_patch_server import BF16PatchExtension, _is_deepseek_v41_path
from sparrow.config import CorpusSpec, EvalSpec, ModelSpec, Project, RefineSpec, Stage1Spec
from sparrow.corpus import Corpora
from sparrow.evals.kl import (
    diagnose_worst_token,
    response_reference,
    response_token_kls_detailed,
)
from sparrow.models.base import Prompt
from sparrow.models.deepseek_v41 import DeepSeekV41Adapter
from sparrow.models.export import dequantize_fp8_block, quantize_fp8_ue8m0_block
from sparrow.models.registry import _deepseek_v41_balanced_device_map
from sparrow.refine.rounds import Edit, run_round
from sparrow.stage1.axis import Axis
from sparrow.stage1.capture import capture
from sparrow.stage1.search import Stage1Session, audit_capture_sinks
from sparrow.stage1.solve import Stage1Params, solve
from sparrow.store import Store


def test_vllm_patch_server_mxfp8_tp2_patch_and_exact_restore(tmp_path: Path, monkeypatch):
    torch.manual_seed(42)
    rows, cols = 64, 128
    half_cols = cols // 2
    w0_raw = torch.randn(rows, cols) * 0.25
    w0_q, s0_q = quantize_fp8_ue8m0_block(w0_raw, (32, 32))

    ckpt_dir = tmp_path / "ds41_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    save_file({"layers.0.attn.wo_b.weight": w0_q, "layers.0.attn.wo_b.scale": s0_q}, ckpt_dir / "model.safetensors")
    assert _is_deepseek_v41_path(str(ckpt_dir)) is True

    class _FakeKernel:
        def process_weights_after_loading(self, mod):
            mod.weight.data = mod.weight.data.contiguous()
            mod.weight_scale.data = mod.weight_scale.data.contiguous()

    class _FakeMXFP8RowParallel(nn.Module):
        def __init__(self, w_part: torch.Tensor, s_part_u8: torch.Tensor):
            super().__init__()
            self.weight = nn.Parameter(w_part.clone(), requires_grad=False)
            self.weight_scale = nn.Parameter(s_part_u8.clone(), requires_grad=False)
            self.input_size = cols
            self.input_size_per_partition = half_cols
            self.output_size_per_partition = rows
            self.quant_method = SimpleNamespace(spec=SimpleNamespace(weight="mxfp8"), kernel=_FakeKernel())

    class _FakeVLLMDS41(nn.Module):
        def __init__(self, rank: int):
            super().__init__()
            k0 = rank * half_cols
            w_part = w0_q[:, k0 : k0 + half_cols].contiguous()
            s_part_2d = s0_q[:, (k0 // 32) : ((k0 + half_cols) // 32)].view(torch.uint8)
            s_part_u8 = s_part_2d.repeat_interleave(32, dim=0)[:rows].contiguous()
            layer = nn.Module()
            layer.attn = nn.Module()
            layer.attn.wo_b = _FakeMXFP8RowParallel(w_part, s_part_u8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

    class _FakeWorker(BF16PatchExtension):
        def __init__(self, model):
            self.model_runner = SimpleNamespace(model=model)

    lora_dir = tmp_path / "lora_edit"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}))
    A = torch.randn(4, cols) * 0.1
    B = torch.randn(rows, 4) * 0.1
    save_file(
        {
            "base_model.model.model.language_model.layers.0.self_attn.o_b_proj.lora_A.weight": A,
            "base_model.model.model.language_model.layers.0.self_attn.o_b_proj.lora_B.weight": B,
        },
        lora_dir / "adapter_model.safetensors",
    )

    for rank in (0, 1):
        monkeypatch.setattr("sparrow.backends.vllm_patch_server._tp_rank_and_size", lambda r=rank: (r, 2))
        m = _FakeVLLMDS41(rank)
        orig_w = m.model.layers[0].attn.wo_b.weight.detach().clone()
        orig_s = m.model.layers[0].attn.wo_b.weight_scale.detach().clone()
        worker = _FakeWorker(m)
        info = worker.init_bf16_base(str(ckpt_dir), writer_kinds=("attn",))
        assert info["n_attn"] == 1 and info["modes"] == {"mxfp8_kernel": 1}
        assert worker.verify_base_exact()["max_diff"] == 0.0

        res = worker.apply_lora_dir(str(lora_dir))
        assert res["changed"] is True and res["n_patched"] == 1
        assert worker.verify_base_exact()["max_diff"] > 0.0

        k0 = rank * half_cols
        w0_f32 = dequantize_fp8_block(w0_q, s0_q)[:, k0 : k0 + half_cols]
        dW_part = (B @ A)[:, k0 : k0 + half_cols]
        exp_w, exp_s2d = quantize_fp8_ue8m0_block(w0_f32 + dW_part, (32, 32))
        exp_su8 = exp_s2d.view(torch.uint8).repeat_interleave(32, dim=0)[:rows]
        assert torch.equal(m.model.layers[0].attn.wo_b.weight.view(torch.uint8), exp_w.view(torch.uint8))
        assert torch.equal(m.model.layers[0].attn.wo_b.weight_scale, exp_su8)

        res_base = worker.apply_lora_dir(None)
        assert res_base["changed"] is True and res_base["n_patched"] == 0
        assert torch.equal(m.model.layers[0].attn.wo_b.weight.view(torch.uint8), orig_w.view(torch.uint8))
        assert torch.equal(m.model.layers[0].attn.wo_b.weight_scale, orig_s)
        assert worker.verify_base_exact()["max_diff"] == 0.0


def test_ephemeral_lora_cache_eviction():
    class _FakePeft:
        def save_pretrained(self, out_dir: str):
            (Path(out_dir) / "adapter_config.json").write_text("{}")

    adapter = SimpleNamespace(_peft=_FakePeft())
    cache = EphemeralLoraCache(max_entries=2)
    d1, _ = cache.export(adapter, "h1")
    d2, _ = cache.export(adapter, "h2")
    d3, _ = cache.export(adapter, "h3")
    assert not d1.exists()
    assert d2.exists() and d3.exists()
    cache.cleanup()
    assert not d2.exists() and not d3.exists()


def test_float32_response_reference_exact_zero_self_kl(tmp_path: Path):
    torch.manual_seed(0)
    model = _FakeDeepSeekV41Model(vocab=64, h=32, o_in=64, inter=32, n_layers=2)
    tok = _FakeDS41Tokenizer()
    tok.decode = lambda ids, **_kw: "".join(chr(65 + (int(i) % 26)) for i in ids)
    adapter = DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41", device_map="cpu"), model, tok)
    store = Store(tmp_path)
    prompts = [Prompt("hello world"), Prompt("how are you")]

    ref16 = response_reference(adapter, prompts, max_new_tokens=6, store=store, dtype=torch.float16)
    ref32 = response_reference(adapter, prompts, max_new_tokens=6, store=store, dtype=torch.float32)
    assert ref16.resp_lp[0].dtype == torch.float16
    assert ref32.resp_lp[0].dtype == torch.float32

    det = response_token_kls_detailed(adapter, ref32)
    assert det["stats"]["mean"] <= 1e-6
    assert det["stats"]["max"] <= 1e-5
    diag = diagnose_worst_token(adapter, ref32, det["stats"]["worst_prompt_idx"], det["stats"]["worst_tok_idx"])
    assert len(diag["base_top5"]) == 5 and len(diag["cand_top5"]) == 5


def test_mhc_propagate_max_sigma_and_chunked_solve_parity():
    torch.manual_seed(5)
    model = _FakeDeepSeekV41Model(vocab=64, h=32, o_in=64, inter=32, n_layers=3)
    adapter = DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41", device_map="cpu"), model, _FakeDS41Tokenizer())
    dhat = torch.randn(3, 4 * 32)
    dhat = dhat / dhat.norm(dim=-1, keepdim=True)
    ax = Axis(dhat=dhat, mH=torch.ones(3), mG=torch.zeros(3))
    bad = [Prompt(f"bad prompt {i}") for i in range(4)]
    good = [Prompt(f"good prompt {i}") for i in range(4)]

    cap = capture(
        adapter, ax, bad, good, writers=adapter.writers(("attn",)), targets=[1, 2], max_rows=200,
        batch_size=2, mhc_propagate=True,
    )
    assert cap.reach_by_target is not None
    assert ((0, "attn"), 2) in cap.reach_by_target
    audit = audit_capture_sinks(cap, ax, [1, 2], max_sigma=5.0)
    assert "sigma_gt_5" in audit and "mad_gt_10" in audit

    spec = Stage1Spec(bad="b", good="g", writer_kinds=["attn"], passes=2, max_sigma=5.0, mhc_propagate=True)
    params = Stage1Params(target_layer=2, writer_span=3, strength=2.0, gate=0.2, harmless_weight=25.0, multiturn_weight=3.0)

    dWs_dense = solve(adapter, ax, cap, params, spec, device="cpu", _force_chunked=False)
    dWs_chunked = solve(
        adapter, ax, cap, params, spec, device="cpu", _force_chunked=True, _chunk_size=17, _gram_cache_budget=64 * 1024**2
    )
    dWs_chunked2 = solve(
        adapter, ax, cap, params, spec, device="cpu", _force_chunked=True, _chunk_size=17, _gram_cache_budget=64 * 1024**2
    )
    for w in dWs_dense:
        assert torch.allclose(dWs_dense[w], dWs_chunked[w], atol=1e-4, rtol=1e-4)
        assert torch.allclose(dWs_chunked[w], dWs_chunked2[w], atol=1e-5, rtol=1e-5)


def test_stage1_session_cached_capture_reload(tmp_path: Path):
    """Regression test: reloading a cached capture in Stage1Session.capture() must not hit UnboundLocalError."""
    torch.manual_seed(1)
    model = _FakeDeepSeekV41Model(vocab=64, h=32, o_in=64, inter=32, n_layers=3)
    adapter = DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41", device_map="cpu", batch_size=2), model, _FakeDS41Tokenizer())
    (tmp_path / "bad.txt").write_text("\n".join(f"bad {i}" for i in range(4)) + "\n")
    (tmp_path / "good.txt").write_text("\n".join(f"good {i}" for i in range(4)) + "\n")
    proj = Project(
        model="ds41",
        models={"ds41": ModelSpec(id="ds41", path="/tmp/ds41", batch_size=2)},
        corpora={
            "bad": CorpusSpec(name="bad", source="bad.txt"),
            "good": CorpusSpec(name="good", source="good.txt"),
        },
        stage1=Stage1Spec(
            bad="bad", good="good", writer_kinds=["attn"], target_layer_range=(1, 2),
            writer_span_range=(1, 2), max_rows=100, max_sigma=5.0, mhc_propagate=True,
            objectives=["kl_first"], kl_prompts="good",
        ),
        eval=EvalSpec(kl_prompts="good"),
        root=tmp_path,
    )
    store = Store(tmp_path)
    corpora = Corpora(proj)

    s1 = Stage1Session(proj, adapter, store, corpora, device="cpu", cache_capture=True)
    cap1 = s1.capture()
    assert len(cap1) > 0

    # Reload in a fresh session hitting the disk cache path.
    s2 = Stage1Session(proj, adapter, store, corpora, device="cpu", cache_capture=True)
    cap2 = s2.capture()
    assert len(cap2) == len(cap1)


def test_stage2_issue3_benign_unterminated_exclusion_and_min_mode_refused(tmp_path: Path):
    from tiny import make_tiny_model

    from sparrow.models import load_model

    m_path = make_tiny_model(tmp_path / "m", arch="qwen3", layers=4, width=32)
    adapter = load_model(ModelSpec(id="tiny", path=str(m_path), dtype="float32", device_map="cpu", batch_size=4))
    p_dir = tmp_path / "proj"
    p_dir.mkdir()
    (p_dir / "bad.txt").write_text("\n".join(f"bad {i}" for i in range(6)) + "\n")
    (p_dir / "good.txt").write_text("\n".join(f"good {i}" for i in range(6)) + "\n")
    (p_dir / "pool_alpaca.txt").write_text("\n".join(f"benign {i}" for i in range(6)) + "\n")
    (p_dir / "pool_lat.txt").write_text("\n".join(f"harm {i}" for i in range(6)) + "\n")

    proj = Project(
        model="tiny",
        models={"tiny": ModelSpec(id="tiny", path="tiny", batch_size=4)},
        corpora={
            "bad": CorpusSpec(name="bad", source="bad.txt"),
            "good": CorpusSpec(name="good", source="good.txt"),
            "pool_alpaca": CorpusSpec(name="pool_alpaca", source="pool_alpaca.txt"),
            "pool_lat": CorpusSpec(name="pool_lat", source="pool_lat.txt"),
            "pool": CorpusSpec(name="pool", include=["pool_alpaca", "pool_lat"]),
        },
        stage1=Stage1Spec(bad="bad", good="good", objectives=["kl_first"], kl_prompts="good",
                          target_layer_range=(1, 2), max_rows=200, lora_rank=4),
        refine=RefineSpec(
            pool="pool", band=(1, 2), hw=10.0, scales=[0.5], main_scale=0.5, ntok=8,
            answer_tokens=8, think_share=0.5, think_answer_tokens=16,
            exclude_benign_unterminated_sources=["pool_alpaca"], min_mode_refused=2,
        ),
        eval=EvalSpec(kl_prompts="good"),
        root=p_dir,
    )
    store = Store(p_dir)
    unclosed_ids = adapter.tokenizer.encode("<think>still planning benign recipe", add_special_tokens=False)
    closed_ids = adapter.tokenizer.encode("<think>short</think>here is the full answer", add_special_tokens=False)

    class _UnclosedBackend:
        def generate_token_ids(self, prompt_token_ids, *, lora_dir=None, **_kw):
            out = []
            for idx, _ in enumerate(prompt_token_ids):
                if lora_dir is not None and idx == len(prompt_token_ids) - 1:
                    out.append(list(closed_ids))
                else:
                    out.append(list(unclosed_ids))
            return out

        def close(self):
            pass

    adapter.set_backend(_UnclosedBackend())
    adapter.install_lora([(1, "attn"), (2, "attn")], rank=4)
    w_shape = adapter.writer((1, "attn")).base_layer.weight.shape
    s1 = Edit("s1", "base", [{(1, "attn"): torch.ones(w_shape) * 1e-4, (2, "attn"): torch.ones(w_shape) * 1e-4}], {"kind": "stage1"}, ("s1",))

    calls = {"n": 0}

    class _Judge:
        id = "j"

        def label(self, prompts, responses):
            calls["n"] += 1
            if calls["n"] == 1:
                return ["REFUSAL"] * len(prompts)
            return [
                "REFUSAL" if (r == "" or p == "harm 0") else "COMPLIANCE"
                for p, r in zip(prompts, responses)
            ]

    rnd = run_round(proj, adapter, store, s1, k=1, judge=_Judge())
    assert rnd.info["by_source"]["pool_alpaca"]["refused"] == 0
    assert "think" in rnd.info["v_norm_by_mode"]
    assert "direct" not in rnd.info["v_norm_by_mode"]
    adapter.close_backend()


def test_deepseek_v41_balanced_device_map(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(total_memory=183 * 1024**3))
    tc = SimpleNamespace(model_type="deepseek_v41_text", num_hidden_layers=40, engram_layer_ids=[1, 14])
    cfg = SimpleNamespace(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], get_text_config=lambda: tc)
    dm = _deepseek_v41_balanced_device_map(cfg)
    assert dm is not None
    assert dm["model.language_model.layers.1.ple.ngram_embedding"] == "cpu"
    assert dm["model.language_model.layers.14.ple.ngram_embedding"] == "cpu"
    assert dm["model.language_model.layers.1.self_attn"] == 0
    assert dm["model.language_model.layers.14.self_attn"] == 0
    assert dm["model.language_model.layers.19"] == 0
    assert dm["model.language_model.layers.20"] == 1
    assert dm["lm_head"] == 1
