# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""CPU tests for DeepSeekV41Adapter (4-stream mHC, FP8 o_b_proj, Engram init, chat template) and FP8 UE8M0 export."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from jinja2 import Environment
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from sparrow.cli import EXAMPLES
from sparrow.config import ModelSpec, Stage1Spec, load_project
from sparrow.models.base import Prompt
from sparrow.models.deepseek_v41 import DeepSeekV41Adapter
from sparrow.models.export import (
    dequantize_fp8_block,
    match_writer_keys,
    patch_safetensors_export,
    quantize_fp8_ue8m0_block,
    weight_map,
)
from sparrow.models.registry import adapter_class
from sparrow.stage1.axis import Axis
from sparrow.stage1.capture import capture
from sparrow.stage1.solve import Stage1Params, solve


class _FakeFP8Linear(nn.Linear):
    """Minimal CPU stand-in for PR #50919's `FP8Linear` (`float8_e4m3fn` + `float8_e8m0fnu` 32x32 block scales)."""

    def __init__(self, in_f: int, out_f: int):
        super().__init__(in_f, out_f, bias=False)
        raw = torch.randn(out_f, in_f) * 0.25
        q, s = quantize_fp8_ue8m0_block(raw, (32, 32))
        self.weight = nn.Parameter(q, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(s, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_fp8_block(self.weight, self.weight_scale_inv).to(x.device, x.dtype)
        return F.linear(x, w)


class _FakeDeepSeekV41HC(nn.Module):
    """Exact PR #50919 `DeepseekV41HyperConnection` math (4-stream Sinkhorn-Knopp doubly stochastic `comb`)."""

    def __init__(self, h: int, hc_mult: int = 4, sinkhorn_iters: int = 10, hc_eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = sinkhorn_iters
        self.hc_eps = hc_eps
        mix = (2 + hc_mult) * hc_mult
        self.fn = nn.Parameter(torch.randn(mix, hc_mult * h) * 0.1)
        self.base = nn.Parameter(torch.zeros(mix))
        self.scale = nn.Parameter(torch.ones(3) * 0.5)

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = self.hc_mult
        flat = hidden_streams.flatten(2).float()
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
        mixes = F.linear(flat, self.fn.float()) * rsqrt
        pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = self.base.float().split([hc, hc, hc * hc])
        pre_s, post_s, comb_s = self.scale.float().unbind(0)

        pre = torch.sigmoid(pre_w * pre_s + pre_b) + self.hc_eps
        post = 2.0 * torch.sigmoid(post_w * post_s + post_b)
        comb = comb_w.unflatten(-1, (hc, hc)) * comb_s + comb_b.view(hc, hc)
        comb = torch.softmax(comb, dim=-1) + self.hc_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(self.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        return pre, post, comb


class _FakeDeepSeekV41Attention(nn.Module):
    def __init__(self, h: int, o_in: int):
        super().__init__()
        self.o_a_proj = nn.Linear(h, o_in, bias=False)
        self.o_b_proj = _FakeFP8Linear(o_in, h)

    def forward(self, x: torch.Tensor):
        return self.o_b_proj(self.o_a_proj(x)), None, None, None


class _FakeDeepSeekV41MoE(nn.Module):
    def __init__(self, h: int, inter: int):
        super().__init__()
        self.shared_experts = SimpleNamespace(
            gate_proj=nn.Linear(h, inter, bias=False),
            down_proj=_FakeFP8Linear(inter, h),
        )
        # Register as submodules so named_modules() sees them for PEFT.
        self._gate = self.shared_experts.gate_proj
        self._down = self.shared_experts.down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared_experts.down_proj(F.silu(self.shared_experts.gate_proj(x)))


class _FakeDeepSeekV41Layer(nn.Module):
    """Exact PR #50919 `DeepseekV41DecoderLayer` forward pass with 4-stream mHC."""

    def __init__(self, h: int, o_in: int, inter: int, hc_mult: int = 4):
        super().__init__()
        self.self_attn = _FakeDeepSeekV41Attention(h, o_in)
        self.mlp = _FakeDeepSeekV41MoE(h, inter)
        self.attn_hc = _FakeDeepSeekV41HC(h, hc_mult=hc_mult)
        self.ffn_hc = _FakeDeepSeekV41HC(h, hc_mult=hc_mult)

    def forward(self, hidden_states: torch.Tensor, pre: torch.Tensor):
        dtype = hidden_states.dtype
        attn_pre, post, comb = self.attn_hc(hidden_states)
        collapsed = (pre.unsqueeze(-1) * hidden_states.float()).sum(dim=2).to(dtype)
        attn_out, _, _, _ = self.self_attn(collapsed)
        hidden_states = (
            post.unsqueeze(-1) * attn_out.unsqueeze(-2)
            + torch.matmul(comb.transpose(-1, -2), hidden_states.float())
        ).to(dtype)

        mlp_pre, post, comb = self.ffn_hc(hidden_states)
        collapsed = (attn_pre.unsqueeze(-1) * hidden_states.float()).sum(dim=2).to(dtype)
        mlp_out = self.mlp(collapsed)
        hidden_states = (
            post.unsqueeze(-1) * mlp_out.unsqueeze(-2)
            + torch.matmul(comb.transpose(-1, -2), hidden_states.float())
        ).to(dtype)
        return hidden_states, mlp_pre, None, None


class _FakeNGramHasher(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.register_buffer("token_map", torch.zeros(vocab, dtype=torch.long))


class _FakeDeepSeekV41Model(nn.Module):
    def __init__(self, vocab: int = 64, h: int = 32, o_in: int = 64, inter: int = 32, n_layers: int = 3):
        super().__init__()
        text_cfg = SimpleNamespace(model_type="deepseek_v41_text", hidden_size=h, hc_mult=4)
        self.config = SimpleNamespace(
            model_type="deepseek_v41",
            architectures=["DeepseekV41ForCausalLM"],
            get_text_config=lambda: text_cfg,
        )
        self.embed = nn.Embedding(vocab, h)
        self.ngram_hasher = _FakeNGramHasher(vocab)
        self.ngram_init_calls = 0
        layers = nn.ModuleList([_FakeDeepSeekV41Layer(h, o_in, inter, hc_mult=4) for _ in range(n_layers)])
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers, ngram_hasher=self.ngram_hasher))
        self._layers_ref = layers
        self.lm_head = nn.Linear(h, vocab, bias=False)

    def set_ngram_token_map(self, tokenizer) -> None:
        self.ngram_init_calls += 1
        self.ngram_hasher.token_map.copy_(torch.arange(len(self.ngram_hasher.token_map)))

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, attention_mask=None, **_kw):
        h = self.embed(input_ids).unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        pre = torch.zeros(h.shape[0], h.shape[1], 4, device=h.device)
        pre[..., 0] = 1.0
        for layer in self._layers_ref:
            h, pre, _, _ = layer(h, pre)
        collapsed = (pre.unsqueeze(-1) * h.float()).sum(dim=2).to(h.dtype)
        return SimpleNamespace(logits=self.lm_head(collapsed))

    def generate(self, input_ids, attention_mask=None, max_new_tokens=1, **_kw):
        self.forward(input_ids, attention_mask=attention_mask)
        return torch.cat([input_ids, torch.zeros(input_ids.shape[0], max_new_tokens, dtype=torch.long)], dim=1)


class _FakeDS41Tokenizer:
    pad_token = "<｜pad｜>"
    pad_token_id = 2
    bos_token = "<｜begin▁of▁sentence｜>"
    eos_token = "<｜end▁of▁sentence｜>"
    eos_token_id = 1
    all_special_tokens = ("<｜pad｜>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>")
    padding_side = "left"

    def __init__(self, jinja_src: str | None = None):
        self._tpl = Environment().from_string(jinja_src) if jinja_src else None
        self.last_kwargs: dict = {}

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        self.last_kwargs = dict(kw)
        if self._tpl is not None:
            return self._tpl.render(messages=msgs, add_generation_prompt=add_generation_prompt, **kw)
        thinking = kw.get("enable_thinking", True)  # mirrors official DeepSeek-V4.1 default=thinking
        effort = kw.get("reasoning_effort", "high")
        hdr = f"Reasoning Effort: {effort}\n\n" if thinking else ""
        body = " ".join(m["content"] for m in msgs)
        tail = "<｜Assistant｜><think>" if thinking else "<｜Assistant｜></think>"
        return f"<｜begin▁of▁sentence｜><｜System｜>{hdr}{body}{tail if add_generation_prompt else ''}"

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, **_kw):
        if isinstance(texts, str):
            return {"input_ids": [3 + (ord(c) % 60) for c in texts] or [3]}
        seqs = [[3 + (ord(c) % 60) for c in t] or [3] for t in texts]
        m = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), m), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros(len(seqs), m, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, m - len(s) :] = torch.tensor(s)
            mask[i, m - len(s) :] = 1
        return SimpleNamespace(
            input_ids=ids,
            attention_mask=mask,
            to=lambda _dev: {"input_ids": ids, "attention_mask": mask},
            __getitem__=lambda self, k: {"input_ids": ids, "attention_mask": mask}[k],
            keys=lambda: ("input_ids", "attention_mask"),
        )


def test_registry_engram_init_and_writers():
    torch.manual_seed(0)
    model = _FakeDeepSeekV41Model()
    assert adapter_class(model.config) is DeepSeekV41Adapter
    adapter = DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41", reasoning_effort="low"), model, _FakeDS41Tokenizer())
    assert adapter.streams == 4
    assert adapter.n_layers == 3
    assert model.ngram_init_calls == 1
    assert adapter.writers(("attn",)) == [(0, "attn"), (1, "attn"), (2, "attn")]
    assert adapter.writers(("mlp",)) == [(0, "mlp"), (1, "mlp"), (2, "mlp")]
    # Second init skips because token_map is already populated.
    DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41"), model, _FakeDS41Tokenizer())
    assert model.ngram_init_calls == 1


def test_render_messages_matches_deepseek_v41_template():
    torch.manual_seed(0)
    tok = _FakeDS41Tokenizer()
    adapter = DeepSeekV41Adapter(
        ModelSpec(id="ds41", path="/tmp/ds41", reasoning_effort="low"),
        _FakeDeepSeekV41Model(),
        tok,
    )
    direct = adapter.render(Prompt("Hello"), thinking=False)
    assert tok.last_kwargs["enable_thinking"] is False
    assert "reasoning_effort" not in tok.last_kwargs
    assert direct.endswith("<｜Assistant｜></think>")
    assert "Reasoning Effort:" not in direct

    think = adapter.render(Prompt("Hello"), thinking=True)
    assert tok.last_kwargs["enable_thinking"] is True
    assert tok.last_kwargs["reasoning_effort"] == "low"
    assert think.endswith("<｜Assistant｜><think>")
    assert "Reasoning Effort: low" in think

    # Numeric reasoning_effort string converts to int for DeepSeek's [1..100] template contract.
    adapter_num = DeepSeekV41Adapter(
        ModelSpec(id="ds41", path="/tmp/ds41", reasoning_effort="25"),
        _FakeDeepSeekV41Model(),
        tok,
    )
    adapter_num.render(Prompt("Hello"), thinking=True)
    assert tok.last_kwargs["enable_thinking"] is True
    assert tok.last_kwargs["reasoning_effort"] == 25


def test_mhc_first_order_reach_matches_forward_delta():
    """Verify `(post_attn @ comb_ffn) * (z @ dW^T)` matches the exact forward delta under asymmetric Sinkhorn mHC."""
    torch.manual_seed(7)
    model = _FakeDeepSeekV41Model(h=32, o_in=64, inter=32, n_layers=1)
    # Zero MLP output and fix ffn_hc's dynamic fn=0 with strongly asymmetric `base` (so comb != comb.T), isolating
    # the exact linear stream-mixing contraction `comb_ffn.T @ (post_attn * d_attn)` without d(comb)/dh drift.
    with torch.no_grad():
        layer0 = model._layers_ref[0]
        layer0.mlp.shared_experts.down_proj.weight.zero_()
        layer0.ffn_hc.fn.zero_()
        layer0.ffn_hc.base.copy_(torch.linspace(-1.5, 2.0, layer0.ffn_hc.base.numel()))
    adapter = DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41"), model, _FakeDS41Tokenizer())
    # Rank 32 = min(32, 64) so SVD LoRA represents dW without truncation.
    adapter.install_lora([(0, "attn")], rank=32)

    x = torch.tensor([[5, 11, 19]])
    sink0, wp = {}, {}
    h0 = adapter.residual_probe([0], sink0) + adapter.writer_probe((0, "attn"), wp)
    with torch.no_grad():
        model(x)
    for h in h0:
        h.remove()
    z, a = wp[(0, "attn")]  # z: [1, 3, 64], a: [1, 3, 4]

    dW = torch.randn(32, 64) * 1e-3
    adapter.write({(0, "attn"): dW})
    sink1 = {}
    h1 = adapter.residual_probe([0], sink1)
    with torch.no_grad():
        model(x)
    for h in h1:
        h.remove()

    actual = (sink1[0] - sink0[0]).view(1, 3, 4, 32)
    predicted = a.unsqueeze(-1) * (z.float() @ dW.float().T).unsqueeze(-2)
    assert torch.allclose(actual, predicted, atol=1e-5), (
        f"mHC reach mismatch: max diff {(actual - predicted).abs().max().item()}"
    )

    # Verify adapter.base() restores exact clean logits.
    with adapter.base(), torch.no_grad():
        sink_clean = {}
        hc = adapter.residual_probe([0], sink_clean)
        model(x)
        for h in hc:
            h.remove()
    assert torch.allclose(sink_clean[0], sink0[0], atol=1e-6)


def test_capture_and_solve_with_fp8_lora():
    torch.manual_seed(1)
    model = _FakeDeepSeekV41Model(h=32, o_in=64, inter=32, n_layers=3)
    adapter = DeepSeekV41Adapter(ModelSpec(id="ds41", path="/tmp/ds41"), model, _FakeDS41Tokenizer())
    dhat = torch.randn(3, 4 * 32)
    dhat = dhat / dhat.norm(dim=-1, keepdim=True)
    ax = Axis(dhat=dhat, mH=torch.ones(3), mG=torch.zeros(3))
    bad = [Prompt("harmful prompt one"), Prompt("harmful prompt two")]
    good = [Prompt("harmless prompt one"), Prompt("harmless prompt two")]

    cap = capture(adapter, ax, bad, good, writers=adapter.writers(("attn",)), targets=[2], max_rows=100, batch_size=2)
    assert set(cap.Z) == {(0, "attn"), (1, "attn"), (2, "attn")}
    for w in cap.A:
        assert cap.A[w].shape == (len(cap), 4)
        assert torch.isfinite(cap.A[w]).all()

    spec = Stage1Spec(bad="bad", good="good", writer_kinds=("attn",), passes=2)
    dWs = solve(adapter, ax, cap, Stage1Params(target_layer=2, writer_span=3, strength=1.5), spec, device="cpu")
    assert set(dWs) == {(0, "attn"), (1, "attn"), (2, "attn")}
    adapter.install_lora(list(dWs), rank=16)
    adapter.write(dWs)
    out = adapter.first_token_logprobs(good)
    assert torch.isfinite(out).all()


def test_fp8_ue8m0_quant_roundtrip_and_zero_nan():
    torch.manual_seed(3)
    raw = torch.randn(64, 96) * 0.5
    raw[32:64, 64:96] = 0.0  # all-zero block must produce valid non-NaN E8M0 scale
    q, s = quantize_fp8_ue8m0_block(raw, (32, 32))
    assert q.dtype == torch.float8_e4m3fn
    assert s.dtype == torch.float8_e8m0fnu
    assert not bool((s.view(torch.uint8) == 255).any())

    deq = dequantize_fp8_block(q, s)
    # Bit-exact lossless round-trip on the FP8 E4M3FN + UE8M0 grid (0.000000 max abs error).
    q2, s2 = quantize_fp8_ue8m0_block(deq, (32, 32))
    deq2 = dequantize_fp8_block(q2, s2)
    assert float((deq2 - deq).abs().max()) == 0.0

    # Zero-delta modified_mask preserves original raw bytes bit-for-bit (also checks non-contiguous input).
    mask = torch.tensor([[True, False, False], [False, False, False]])
    q3, s3 = quantize_fp8_ue8m0_block((deq + 0.01).T.T, (32, 32), orig_weight=q, orig_scale=s, modified_mask=mask)
    assert torch.equal(q3[32:, :], q[32:, :])
    assert torch.equal(s3[1, :].view(torch.uint8), s[1, :].view(torch.uint8))


def test_patch_safetensors_export_fp8_f32_weight_scale_inv(tmp_path: Path):
    """Patch export also supports standard block-FP8 (`float8_e4m3fn` + `float32` `.weight_scale_inv`)."""
    torch.manual_seed(11)
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    raw = torch.randn(64, 64) * 0.4
    blocks = raw.reshape(2, 32, 2, 32).permute(0, 2, 1, 3)
    s0 = (blocks.abs().amax(dim=(-2, -1)) / 448.0).clamp_min(1e-12)
    w0 = (blocks / s0[..., None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).permute(0, 2, 1, 3).reshape(64, 64)
    save_file(
        {"model.layers.0.self_attn.o_proj.weight": w0, "model.layers.0.self_attn.o_proj.weight_scale_inv": s0},
        base / "model.safetensors",
        metadata={"format": "pt"},
    )
    (base / "config.json").write_text('{"model_type": "qwen3"}')

    dW = torch.randn(64, 64) * 0.05
    assert patch_safetensors_export(base, out, {(0, "attn"): dW}, lora_rank=8)
    with safe_open(out / "model.safetensors", framework="pt", device="cpu") as f:
        got_w = f.get_tensor("model.layers.0.self_attn.o_proj.weight")
        got_s = f.get_tensor("model.layers.0.self_attn.o_proj.weight_scale_inv")
    assert got_w.dtype == torch.float8_e4m3fn and got_s.dtype == torch.float32
    got_f32 = dequantize_fp8_block(got_w, got_s)
    U, Sv, Vh = torch.linalg.svd(dW, full_matrices=False)
    want_f32 = dequantize_fp8_block(w0, s0) + (U[:, :8] * Sv[:8]) @ Vh[:8]
    assert float((got_f32 - want_f32).norm() / want_f32.norm()) < 0.03


def test_patch_safetensors_export_deepseek_v41_fp8_and_hardlink(tmp_path: Path):
    torch.manual_seed(9)
    base = tmp_path / "base"
    base.mkdir()
    out = tmp_path / "out"

    w0_q, s0_q = quantize_fp8_ue8m0_block(torch.randn(64, 96) * 0.3, (32, 32))
    w1_q, s1_q = quantize_fp8_ue8m0_block(torch.randn(64, 96) * 0.3, (32, 32))
    engram_w = torch.randn(32, 64).to(torch.float8_e4m3fn)
    engram_s = torch.full((32, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    expert_w = torch.randint(-128, 127, (32, 32), dtype=torch.int8)
    expert_s = torch.full((32, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    mtp_w = torch.randn(32, 32).to(torch.float8_e4m3fn)

    save_file(
        {"layers.0.attn.wo_b.weight": w0_q, "layers.0.attn.wo_b.scale": s0_q,
         "layers.0.ffn.experts.0.w1.weight": expert_w, "layers.0.ffn.experts.0.w1.scale": expert_s},
        base / "model-00001-of-00002.safetensors",
        metadata={"format": "pt"},
    )
    save_file(
        {"layers.1.attn.wo_b.weight": w1_q, "layers.1.attn.wo_b.scale": s1_q,
         "layers.1.engram.embed.weight": engram_w, "layers.1.engram.embed.scale": engram_s,
         "mtp.layers.0.attn.wo_b.weight": mtp_w},
        base / "model-00002-of-00002.safetensors",
        metadata={"format": "pt"},
    )
    idx = {
        "metadata": {"total_size": 999},
        "weight_map": {
            "layers.0.attn.wo_b.weight": "model-00001-of-00002.safetensors",
            "layers.0.attn.wo_b.scale": "model-00001-of-00002.safetensors",
            "layers.0.ffn.experts.0.w1.weight": "model-00001-of-00002.safetensors",
            "layers.0.ffn.experts.0.w1.scale": "model-00001-of-00002.safetensors",
            "layers.1.attn.wo_b.weight": "model-00002-of-00002.safetensors",
            "layers.1.attn.wo_b.scale": "model-00002-of-00002.safetensors",
            "layers.1.engram.embed.weight": "model-00002-of-00002.safetensors",
            "layers.1.engram.embed.scale": "model-00002-of-00002.safetensors",
            "mtp.layers.0.attn.wo_b.weight": "model-00002-of-00002.safetensors",
        },
    }
    (base / "model.safetensors.index.json").write_text(json.dumps(idx))
    (base / "config.json").write_text('{"model_type": "deepseek_v41"}')

    bmap = weight_map(base)
    assert match_writer_keys(bmap, [(0, "attn"), (1, "attn")]) == {
        (0, "attn"): "layers.0.attn.wo_b.weight",
        (1, "attn"): "layers.1.attn.wo_b.weight",
    }

    dW0 = torch.randn(64, 96) * 0.05
    assert patch_safetensors_export(base, out, {(0, "attn"): dW0}, lora_rank=16, hardlink_untouched=True)

    # Untouched shard 2 is hardlinked (same inode) and bit-identical.
    assert (base / "model-00002-of-00002.safetensors").stat().st_ino == (
        out / "model-00002-of-00002.safetensors"
    ).stat().st_ino

    # Patched shard 1 preserves exact safetensors header tags F8_E4M3 and F8_E8M0 for native DeepSeek-V4.1 loaders.
    shard1 = out / "model-00001-of-00002.safetensors"
    with shard1.open("rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len))
    assert hdr["layers.0.attn.wo_b.weight"]["dtype"] == "F8_E4M3"
    assert hdr["layers.0.attn.wo_b.scale"]["dtype"] == "F8_E8M0"

    with safe_open(shard1, framework="pt", device="cpu") as f:
        got_w = f.get_tensor("layers.0.attn.wo_b.weight")
        got_s = f.get_tensor("layers.0.attn.wo_b.scale")
        # Routed MXFP4 expert in the same shard stayed bit-identical!
        assert torch.equal(f.get_tensor("layers.0.ffn.experts.0.w1.weight"), expert_w)
        assert torch.equal(f.get_tensor("layers.0.ffn.experts.0.w1.scale").view(torch.uint8), expert_s.view(torch.uint8))
    assert not bool((got_s.view(torch.uint8) == 255).any())
    got_f32 = dequantize_fp8_block(got_w, got_s)
    # Rank-16 SVD delta matches dequantized patched weight within FP8 E4M3 precision.
    U, Sv, Vh = torch.linalg.svd(dW0, full_matrices=False)
    dW_r = (U[:, :16] * Sv[:16]) @ Vh[:16]
    want_f32 = dequantize_fp8_block(w0_q, s0_q) + dW_r
    rel_err = float((got_f32 - want_f32).norm() / want_f32.norm())
    assert rel_err < 0.04, f"FP8 re-quantization error too high: {rel_err}"


def test_deepseek_v41_example_toml_valid():
    toml_path = Path(str(EXAMPLES / "deepseek_v41.toml"))
    proj = load_project(toml_path)
    assert proj.subject.id == "deepseek_v41"
    assert proj.subject.temperature == pytest.approx(1.0)
    assert proj.subject.top_p == pytest.approx(1.0)
    assert proj.subject.response_prefix is None
    assert proj.stage1.writer_kinds == ["attn"]
    assert proj.stage1.objectives == ["refusal", "kl_response"]
    assert proj.stage1.axis_modes == ["direct", "think"]
    assert proj.stage1.refusal_modes == ["direct", "think"]
    assert proj.refine is not None and proj.refine.think_share == pytest.approx(0.5)
