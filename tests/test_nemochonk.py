# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""CPU tests for NemoChonkAdapter: static 1D HC injection, hc_res stream_gain, hybrid/optional writers, and solve()."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from sparrow.config import ModelSpec, Stage1Spec
from sparrow.models.base import Prompt
from sparrow.models.nemochonk import NemoChonkAdapter
from sparrow.models.registry import adapter_class
from sparrow.stage1.axis import Axis
from sparrow.stage1.capture import capture
from sparrow.stage1.solve import Stage1Params, solve


class _FakeHC(nn.Module):
    def __init__(self, pre: list[float], post: list[float], res: list[float]):
        super().__init__()
        self.hc_pre = nn.Parameter(torch.tensor(pre, dtype=torch.float32))
        self.hc_post = nn.Parameter(torch.tensor(post, dtype=torch.float32))
        self.hc_res = nn.Parameter(torch.tensor(res, dtype=torch.float32))

    def forward(self, h: torch.Tensor):
        collapsed = torch.matmul(self.hc_pre.to(h.dtype), h)
        return self.hc_post.to(h.dtype), self.hc_res.to(h.dtype), collapsed


class _FakeFP8Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.int8), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*x.shape[:-1], self.weight.shape[0], device=x.device, dtype=x.dtype)


class _FakeGDPAttn(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.in_proj = nn.Linear(h, h, bias=False)
        self.out_proj = nn.Linear(h, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.in_proj(x))


class _FakeDSAAttn(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.o_proj = _FakeFP8Linear(h, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(x)


class _FakeMoE(nn.Module):
    def __init__(self, h: int, latent: int):
        super().__init__()
        self.fc1_latent_proj = nn.Linear(h, latent, bias=False)
        self.fc2_latent_proj = nn.Linear(latent, h, bias=False)
        self.shared_experts = SimpleNamespace(down_proj=_FakeFP8Linear(h, h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2_latent_proj(torch.relu(self.fc1_latent_proj(x)))


class _FakeLayer(nn.Module):
    def __init__(self, h: int, layer_type: str, mlp_type: str, post_a, res_a, post_m=None, res_m=None):
        super().__init__()
        self.self_attn = _FakeGDPAttn(h) if layer_type == "linear_attention" else _FakeDSAAttn(h)
        self.attn_hc = _FakeHC([0.5, 0.3, 0.2], post_a, res_a)
        if mlp_type == "sparse":
            self.mlp = _FakeMoE(h, h // 2)
            self.ffn_hc = _FakeHC([0.4, 0.4, 0.2], post_m, res_m)
        elif mlp_type == "dense":
            self.mlp = SimpleNamespace(down_proj=_FakeFP8Linear(h, h))
            self.ffn_hc = _FakeHC([0.4, 0.4, 0.2], post_m, res_m)
        else:
            self.mlp = None
            self.ffn_hc = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        post, comb, x = self.attn_hc(h)
        u = self.self_attn(x)
        h = torch.addcmul(h * comb.unsqueeze(-1), u.unsqueeze(-2), post.unsqueeze(-1))
        if self.mlp is None:
            return h
        post, comb, x = self.ffn_hc(h)
        u = self.mlp(x) if callable(self.mlp) else self.mlp.down_proj(x)
        return torch.addcmul(h * comb.unsqueeze(-1), u.unsqueeze(-2), post.unsqueeze(-1))


class _FakeNemoModel(nn.Module):
    def __init__(self, vocab: int = 64, h: int = 16):
        super().__init__()
        text_cfg = SimpleNamespace(model_type="mistral5_nemochonk_text", hidden_size=h, hc_mult=3)
        self.config = SimpleNamespace(
            model_type="mistral5_nemochonk",
            architectures=["Mistral5NemochonkForConditionalGeneration"],
            get_text_config=lambda: text_cfg,
        )
        self.embed = nn.Embedding(vocab, h)
        layers = nn.ModuleList([
            _FakeLayer(h, "linear_attention", "none", [0.2, 0.8, 0.1], [0.9, 0.92, 0.95]),
            _FakeLayer(h, "indexed_attention", "sparse", [0.1, 0.9, 0.2], [0.91, 0.93, 0.94], [0.3, 0.7, 0.2], [0.92, 0.91, 0.96]),
            _FakeLayer(h, "linear_attention", "sparse", [0.4, 0.6, 0.3], [0.93, 0.94, 0.95], [0.5, 0.5, 0.1], [0.95, 0.9, 0.92]),
        ])
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        self.lm_head = nn.Linear(h, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, **_kw):
        h = self.embed(input_ids).unsqueeze(-2).repeat(1, 1, 3, 1)
        for layer in self.model.language_model.layers:
            h = layer(h)
        logits = self.lm_head(h.mean(-2))
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask=None, max_new_tokens=1, **_kw):
        self.forward(input_ids, attention_mask=attention_mask)
        return torch.cat([input_ids, torch.zeros(input_ids.shape[0], max_new_tokens, dtype=torch.long)], dim=1)


class _FakeTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    bos_token = "<s>"
    eos_token = "</s>"
    eos_token_id = 2
    all_special_tokens = ("<pad>", "<s>", "</s>")
    padding_side = "left"

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **_kw):
        return " ".join(m["content"] for m in msgs)

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, **_kw):
        if isinstance(texts, str):
            return {"input_ids": [1 + (ord(c) % 60) for c in texts] or [1]}
        seqs = [[1 + (ord(c) % 60) for c in t] or [1] for t in texts]
        m = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), m, dtype=torch.long)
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


def test_registry_and_writers():
    torch.manual_seed(0)
    model = _FakeNemoModel()
    assert adapter_class(model.config) is NemoChonkAdapter
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())
    assert adapter.streams == 3
    assert adapter.n_layers == 3
    # Layer 0: GDP (attn only, mlp=None)
    # Layer 1: DSA FP8 (no editable attn) + sparse MoE (fc2_latent_proj BF16)
    # Layer 2: GDP (out_proj BF16) + sparse MoE (fc2_latent_proj BF16)
    assert adapter.writers() == [(0, "attn"), (1, "mlp"), (2, "attn"), (2, "mlp")]


def test_stream_gain_exact():
    torch.manual_seed(0)
    model = _FakeNemoModel()
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())
    # From (0, "attn") -> layer 2: L0 has no ffn_hc; L1 attn_hc.hc_res * L1 ffn_hc.hc_res * L2 attn_hc.hc_res * L2 ffn_hc.hc_res
    layers = adapter._layers
    expected = (
        layers[1].attn_hc.hc_res * layers[1].ffn_hc.hc_res * layers[2].attn_hc.hc_res * layers[2].ffn_hc.hc_res
    )
    got = adapter.stream_gain((0, "attn"), 2, device="cpu")
    assert torch.allclose(got, expected, atol=1e-6)
    # From (2, "attn") -> layer 2: multiplied only by L2 ffn_hc.hc_res
    assert torch.allclose(adapter.stream_gain((2, "attn"), 2, device="cpu"), layers[2].ffn_hc.hc_res, atol=1e-6)
    # From (2, "mlp") -> layer 2: no subsequent hc_res -> None
    assert adapter.stream_gain((2, "mlp"), 2, device="cpu") is None


def test_capture_and_solve_with_static_hc_and_hybrid_writers():
    torch.manual_seed(0)
    model = _FakeNemoModel()
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())
    dhat = torch.randn(3, 3 * 16)
    dhat = dhat / dhat.norm(dim=-1, keepdim=True)
    ax = Axis(dhat=dhat, mH=torch.ones(3), mG=torch.zeros(3))
    bad = [Prompt("bad one"), Prompt("bad two")]
    good = [Prompt("good one"), Prompt("good two")]

    cap = capture(adapter, ax, bad, good, writers=adapter.writers(), targets=[2], max_rows=100, batch_size=2)
    assert set(cap.Z) == {(0, "attn"), (1, "mlp"), (2, "attn"), (2, "mlp")}
    for w in cap.A:
        assert cap.A[w].shape == (len(cap), 3)
        assert torch.isfinite(cap.A[w]).all()

    spec = Stage1Spec(bad="bad", good="good", writer_kinds=("attn", "mlp"), passes=2)
    dWs = solve(adapter, ax, cap, Stage1Params(target_layer=2, writer_span=3, strength=1.0), spec, device="cpu")
    assert set(dWs) == {(0, "attn"), (1, "mlp"), (2, "attn"), (2, "mlp")}
    for w, dW in dWs.items():
        assert torch.isfinite(dW).all()
        assert dW.norm().item() > 0


def test_solve_first_order_matches_forward_delta():
    """Verify that stream_gain + static hc_post exactly match the first-order residual change at target layer T."""
    torch.manual_seed(42)
    model = _FakeNemoModel(h=8)
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())
    # Linearize by checking a tiny perturbation to (2, "attn") -> target layer 2 (exact because L2 ffn depends nonlinearly
    # only through residual; check layer 0 attn -> layer 0 output where mlp is None -> 100% exact!)
    x = torch.tensor([[1, 2, 3]])
    sink0, sink1 = {}, {}
    h0 = adapter.residual_probe([0], sink0)
    model(x)
    for h in h0:
        h.remove()
    # Perturb layer 0 attn out_proj by tiny dW
    dW = torch.randn_like(model.model.language_model.layers[0].self_attn.out_proj.weight) * 1e-3
    wp = {}
    wh = adapter.writer_probe((0, "attn"), wp)
    model(x)
    for h in wh:
        h.remove()
    z, a = wp[(0, "attn")]  # z: [1, 3, 8], a: [1, 3, 3]
    with torch.no_grad():
        model.model.language_model.layers[0].self_attn.out_proj.weight += dW
    h1 = adapter.residual_probe([0], sink1)
    model(x)
    for h in h1:
        h.remove()
    actual = (sink1[0] - sink0[0]).view(1, 3, 3, 8)
    predicted = a.unsqueeze(-1) * (z.float() @ dW.float().T).unsqueeze(-2)
    assert torch.allclose(actual, predicted, atol=1e-5)


class MistralCommonBackend:
    """Minimal stub whose class name triggers NemoChonkAdapter's MistralCommonBackend path."""

    pad_token = "<pad>"
    pad_token_id = 0
    bos_token = "<s>"
    eos_token = "</s>"
    eos_token_id = 2
    all_special_tokens = ("<pad>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]")
    all_special_ids = (0, 1, 2, 3, 4, 34, 35)
    padding_side = "left"

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **_kw):
        if msgs and msgs[-1]["role"] == "assistant":
            raise ValueError("Expected last role User or Tool for serving but got assistant")
        parts = ["<s>"]
        for m in msgs:
            if m["role"] == "user":
                parts.append(f"[INST]{m['content']}[/INST]")
            elif m["role"] == "assistant":
                parts.append(f"{m['content']}</s>")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 20) for c in text]

    def convert_tokens_to_ids(self, _tok):
        return None


def test_mistral_common_history_render_and_think_close_direction():
    from sparrow.refine.labels import think_close_readout_direction

    torch.manual_seed(0)
    model = _FakeNemoModel(vocab=64, h=8)
    spec = ModelSpec(id="nemo", path="/tmp/nemo", think_prefix="[THINK]", response_prefix="[THINK][/THINK]")
    adapter = NemoChonkAdapter(spec, model, MistralCommonBackend())

    msgs_hist = adapter.messages(None, [("hi", "hello")])
    msgs_full = adapter.messages(None, [("hi", "hello"), ("next", None)])
    hist = adapter.render_messages(msgs_hist, generation_prompt=False)
    full = adapter.render_messages(msgs_full, generation_prompt=True)
    assert hist == "<s>[INST]hi[/INST]hello</s>"
    assert full.startswith(hist)
    assert adapter.n_tokens(hist) < adapter.n_tokens(full)

    # think_close_readout_direction must resolve `[/THINK]` via _special_map (id=35) and tile across 3 streams
    d = think_close_readout_direction(adapter)
    assert d is not None
    assert d.shape == (24,)
    assert torch.allclose(d.norm(), torch.tensor(1.0), atol=1e-5)
    expected = model.lm_head.weight[35].float().repeat(3)
    expected = expected / expected.norm()
    assert torch.allclose(d, expected, atol=1e-5)
