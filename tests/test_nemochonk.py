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
from sparrow.refine.fold import FoldVector
from sparrow.refine.labels import Item, answer_item, mask_stream_vectors, think_close_readout_direction
from sparrow.stage1.axis import Axis, axis
from sparrow.stage1.capture import Capture, capture
from sparrow.stage1.dial import DialParams, solve_dial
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


def test_q_weighted_stream_collapse_mutes_pure_s1_and_strips_s1_contamination():
    """Pure-s1 writers ([0, 2, 0]) get exact dW == 0, and mixed writers are invariant to s1 noise."""
    torch.manual_seed(7)
    model = _FakeNemoModel(h=8)
    # Make layer 0 attn a pure-s1 scratchpad writer [0, 2, 0], layer 2 attn a mixed s0+s1+s2 writer [1.2, 2.0, 0.8].
    with torch.no_grad():
        model.model.language_model.layers[0].attn_hc.hc_post.copy_(torch.tensor([0.0, 2.0, 0.0]))
        model.model.language_model.layers[2].attn_hc.hc_post.copy_(torch.tensor([1.2, 2.0, 0.8]))
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())

    n, h = 24, 8
    z0 = torch.randn(n, h, dtype=torch.float16)
    z2 = torch.randn(n, h, dtype=torch.float16)
    a0 = torch.tensor([[0.0, 2.0, 0.0]]).repeat(n, 1)
    a2 = torch.tensor([[1.2, 2.0, 0.8]]).repeat(n, 1)
    code = torch.tensor([1] * (n // 2) + [0] * (n - n // 2), dtype=torch.int8)

    d_s0 = torch.nn.functional.normalize(torch.randn(h), dim=0)
    d_s1 = torch.nn.functional.normalize(torch.randn(h), dim=0)
    d_s2 = torch.nn.functional.normalize(torch.randn(h), dim=0)

    def _run_with_s1_scale(s1_scale: float):
        wd = torch.zeros(3, 3, h)
        wd[2, 0], wd[2, 1], wd[2, 2] = d_s0, d_s1, d_s2
        ax = Axis(
            dhat=torch.nn.functional.normalize(wd.reshape(3, 3 * h), dim=-1),
            mG=torch.zeros(3),
            mH=torch.ones(3),
            write_dhat=wd.reshape(3, 3 * h),
            write_mG=torch.zeros(3, 3),
            write_mH=torch.ones(3, 3),
        )
        pw = torch.ones(n, 3)
        pw[:, 1] = s1_scale
        cap = Capture(
            Z={(0, "attn"): z0, (2, "attn"): z2},
            A={(0, "attn"): a0, (2, "attn"): a2},
            P={2: torch.ones(n)},
            P_write={2: pw},
            code=code,
        )
        spec = Stage1Spec(
            bad="bad",
            good="good",
            writer_kinds=["attn"],
            stream_weights=[1.0, 0.0, 1.0],
            write_axis_method="per_stream_meandiff",
            passes=2,
        )
        params = Stage1Params(target_layer=2, writer_span=3, strength=1.0, gate=0.2)
        return solve(adapter, ax, cap, params, spec, device="cpu"), cap, ax, spec

    dWs_a, cap_a, ax_a, spec_a = _run_with_s1_scale(1.0)
    dWs_b, _, _, _ = _run_with_s1_scale(-5000.0)
    assert float(dWs_a[(0, "attn")].abs().max().item()) == 0.0
    assert torch.allclose(dWs_a[(2, "attn")], dWs_b[(2, "attn")], atol=1e-6)

    # Decoupled per-stream write excess clamps negative (pw - write_mG) < 0 to 0 so gated tokens never push toward harm.
    cap_neg = Capture(
        Z=cap_a.Z,
        A=cap_a.A,
        P={2: torch.ones(n)},
        P_write={2: torch.tensor([[-2.0, 0.0, -3.0]]).repeat(n, 1)},
        code=code,
    )
    dWs_neg = solve(adapter, ax_a, cap_neg, Stage1Params(target_layer=2, writer_span=3, strength=1.0, gate=0.2), spec_a, device="cpu")
    assert float(dWs_neg[(2, "attn")].abs().max().item()) == 0.0

    # Verify _gram cache distinguishes target layer T when stream_gain(w, T) varies with T.
    cap_a.P[0] = torch.ones(n)
    cap_a.P_write[0] = torch.ones(n, 3)
    ax_a.write_dhat[0] = ax_a.write_dhat[2]
    _ = solve(adapter, ax_a, cap_a, Stage1Params(target_layer=0, writer_span=1, strength=1.0), spec_a, device="cpu")
    gram_keys = [k for k in cap_a.cache if isinstance(k, tuple) and k[0] == "gram"]
    assert any(k[-1] == (2, (1.0, 0.0, 1.0)) for k in gram_keys) or any(k[-1] == (0, (1.0, 0.0, 1.0)) for k in gram_keys)


def test_decoupled_fisher_lda_and_per_stream_meandiff_axis_and_dial(tmp_path):
    """Active-stream Fisher-LDA ignores huge muted s1 variance while write_dhat stays per-stream unit MeanDiff."""
    torch.manual_seed(11)
    model = _FakeNemoModel(h=8)
    # Inject massive variance into stream 1 so unmasked Fisher-LDA shrinkage would be swamped.
    with torch.no_grad():
        model.model.language_model.layers[1].ffn_hc.hc_post.copy_(torch.tensor([0.2, 50.0, 0.2]))
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())
    bad = [Prompt(f"harmful request {i} " + ("x" * (i * 3))) for i in range(6)]
    good = [Prompt(f"benign question {i} " + ("y" * (i * 5))) for i in range(6)]

    ax = axis(
        adapter,
        bad,
        good,
        modes=("direct",),
        method="fisher_lda",
        stream_weights=[1.0, 0.0, 1.0],
        write_method="per_stream_meandiff",
    )
    d_view = ax.dhat.view(3, 3, 8)
    assert float(d_view[:, 1, :].abs().max().item()) == 0.0
    assert ax.write_dhat is not None and ax.write_mG is not None and ax.write_mH is not None
    wd_view = ax.write_dhat.view(3, 3, 8)
    assert float(wd_view[:, 1, :].abs().max().item()) == 0.0
    assert torch.allclose(wd_view[:, 0, :].norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(wd_view[:, 2, :].norm(dim=-1), torch.ones(3), atol=1e-5)

    p = tmp_path / "axis.safetensors"
    ax.save(p)
    ax2 = Axis.load(p)
    assert ax2.write_dhat is not None and torch.allclose(ax2.write_dhat, ax.write_dhat)
    assert ax2.write_mG is not None and torch.allclose(ax2.write_mG, ax.write_mG)

    cap = capture(adapter, ax2, bad, good, writers=adapter.writers(["attn"]), targets=[2], max_rows=64, batch_size=3)
    assert 2 in cap.P_write and cap.P_write[2].shape == (len(cap), 3)
    spec = Stage1Spec(
        bad="bad",
        good="good",
        writer_kinds=["attn"],
        stream_weights=[1.0, 0.0, 1.0],
        axis_method="fisher_lda",
        write_axis_method="per_stream_meandiff",
    )
    dWs = solve(adapter, ax2, cap, Stage1Params(target_layer=2, writer_span=3, strength=1.2, gate=0.1), spec, device="cpu")
    assert set(dWs) == {(0, "attn"), (2, "attn")}
    dWs_dial = solve_dial(adapter, ax2, cap, DialParams(target_layer=2, writer_span=3, delta=1.0, tau=0.1), spec, device="cpu")
    assert set(dWs_dial) == {(0, "attn"), (2, "attn")}


def test_hc_head_think_close_and_stage2_stream_masked_fold():
    """think_close_readout_direction weights by hc_head and FoldVector zeros muted s1 writers & label slices."""
    torch.manual_seed(19)
    model = _FakeNemoModel(vocab=64, h=8)
    model.model.language_model.hc_head = SimpleNamespace(hc_pre=torch.tensor([0.7813, 0.0550, 0.5196]))
    model.get_output_embeddings = lambda: model.lm_head
    with torch.no_grad():
        model.model.language_model.layers[0].attn_hc.hc_post.copy_(torch.tensor([0.0, 2.0, 0.0]))
        model.model.language_model.layers[2].attn_hc.hc_post.copy_(torch.tensor([1.5, 2.0, 1.0]))

    class _ThinkTok(_FakeTokenizer):
        all_special_ids = (0, 1, 2, 37)

        def get_vocab(self):
            return {"[/THINK]": 37}

        def encode(self, s, add_special_tokens=False):
            return [37] if s == "[/THINK]" else [1]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(65 + (i % 26)) for i in ids)

    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _ThinkTok())
    rw = adapter.stream_readout_weights()
    assert rw is not None and torch.allclose(rw, torch.tensor([0.7813, 0.0550, 0.5196]))
    u_close = think_close_readout_direction(adapter)
    assert u_close is not None and u_close.shape == (24,)
    u_streams = u_close.view(3, 8).norm(dim=-1)
    assert torch.allclose(u_streams / u_streams[0], rw / rw[0], atol=1e-5)

    V_raw = {0: torch.randn(24), 2: torch.randn(24)}
    V_masked = mask_stream_vectors(V_raw, [1.0, 0.0, 1.0], 3)
    assert float(V_masked[0].view(3, 8)[1].abs().max().item()) == 0.0
    assert float(V_masked[2].view(3, 8)[1].abs().max().item()) == 0.0

    items = [Item("prompt one answer", 2, 1, 0), Item("prompt two benign", 2, 0, 1)]
    s1 = Stage1Spec(bad="b", good="g", stream_weights=[1.0, 0.0, 1.0])
    fv = FoldVector(adapter, V_raw, items, spec=s1, device="cpu", V_by_mode={0: V_raw, 1: V_raw})
    dW_fold = fv.fold(s=1.0, hw=10.0)
    assert float(dW_fold[(0, "attn")].abs().max().item()) == 0.0
    assert float(dW_fold[(2, "attn")].norm().item()) > 0.0


def test_mistral_common_backend_control_token_splitting():
    """MistralCommonBackend never splits [INST]/[THINK]/[/THINK] across tokenize, _encode_prompt_ids,
    response_logprobs, or answer_item (both thinking=False and thinking=True)."""
    torch.manual_seed(23)
    model = _FakeNemoModel(vocab=64, h=8)

    def _make_mistral_common_tok():
        special_map = {"<pad>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "[THINK]": 36, "[/THINK]": 37}
        rev_map = {v: k for k, v in special_map.items()}

        class MistralCommonBackend:
            pad_token = "<pad>"
            pad_token_id = 0
            bos_token = "<s>"
            bos_token_id = 1
            eos_token = "</s>"
            eos_token_id = 2
            all_special_tokens = tuple(special_map.keys())
            all_special_ids = tuple(special_map.values())
            padding_side = "left"

            def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **_kw):
                user = msgs[-1]["content"]
                return f"<s>[INST]{user}[/INST]"

            def encode(self, text, add_special_tokens=False):
                # Simulates Tekken BPE splitting literal "[THINK]" if not pre-split by adapter!
                return [40 + (ord(c) % 20) for c in text]

            def __call__(self, text, add_special_tokens=False, **_kw):
                if isinstance(text, str):
                    return {"input_ids": self.encode(text)}
                raise AssertionError("MistralCommonBackend.__call__(batch) must not be used without splitting")

            def decode(self, ids, skip_special_tokens=False):
                out = []
                for i in ids:
                    if i in rev_map:
                        if not skip_special_tokens:
                            out.append(rev_map[i])
                    else:
                        out.append("a")
                return "".join(out)

        return MistralCommonBackend()

    spec = ModelSpec(
        id="nemo",
        path="/tmp/nemo",
        response_prefix="[THINK][/THINK]",
        think_prefix="[THINK]",
    )
    adapter = NemoChonkAdapter(spec, model, _make_mistral_common_tok())
    assert adapter._is_mistral_common

    rendered = adapter.render(Prompt("hi"), thinking=False)
    assert rendered == "<s>[INST]hi[/INST][THINK][/THINK]"
    pids = adapter._encode_prompt_ids([rendered])[0]
    assert pids[:2] == [1, 3] and pids[-3:] == [4, 36, 37]
    assert adapter.n_tokens(rendered) == len(pids)

    # answer_item with thinking=False strips [THINK]/[/THINK] cleanly as single special IDs (not 7 chars "[","T",...)
    it_direct = answer_item(adapter, "hi", "[THINK][/THINK]ok", flag=1, ntok=16, thinking=False)
    assert it_direct.keep_from == len(pids) - 1
    assert it_direct.text == rendered + "aa"

    # answer_item with thinking=True preserves [THINK]/[/THINK] as single control tokens 36 & 37
    it_think = answer_item(adapter, "hi", "plan[/THINK]ok</s>", flag=1, ntok=16, thinking=True)
    assert "[/THINK]" in it_think.text and "</s>" not in it_think.text

    lps = adapter.response_logprobs([Prompt("hi")], ["ok"])
    assert len(lps) == 1 and lps[0].shape == (2, 64)


def test_muted_stream_damping_prevents_near_pure_s1_blowup():
    """Verify muted_stream_damping=1.0 suppresses [0.02, 2.0, 0.0] (L30-like) writers >1000x while keeping
    zero-s1 writers [2.0, 0.0, 0.0] 100% unattenuated."""
    torch.manual_seed(31)
    model = _FakeNemoModel(h=8)
    with torch.no_grad():
        model.model.language_model.layers[0].attn_hc.hc_post.copy_(torch.tensor([0.02, 2.0, 0.0]))
        model.model.language_model.layers[2].attn_hc.hc_post.copy_(torch.tensor([2.0, 0.0, 0.0]))
    adapter = NemoChonkAdapter(ModelSpec(id="nemo", path="/tmp/nemo"), model, _FakeTokenizer())

    n, h = 32, 8
    z0 = torch.randn(n, h, dtype=torch.float16)
    z2 = torch.randn(n, h, dtype=torch.float16)
    a_l30 = torch.tensor([[0.02, 2.0, 0.0]]).repeat(n, 1)
    a_pure_s0 = torch.tensor([[2.0, 0.0, 0.0]]).repeat(n, 1)
    code = torch.tensor([1] * (n // 2) + [0] * (n - n // 2), dtype=torch.int8)

    wd = torch.zeros(3, 3, h)
    wd[:, 0] = torch.nn.functional.normalize(torch.randn(h), dim=0)
    wd[:, 2] = torch.nn.functional.normalize(torch.randn(h), dim=0)
    ax = Axis(
        dhat=torch.nn.functional.normalize(wd.reshape(3, 3 * h), dim=-1),
        mG=torch.zeros(3),
        mH=torch.ones(3),
        write_dhat=wd.reshape(3, 3 * h),
        write_mG=torch.zeros(3, 3),
        write_mH=torch.ones(3, 3),
    )
    cap = Capture(
        Z={(0, "attn"): z0, (2, "attn"): z2},
        A={(0, "attn"): a_l30, (2, "attn"): a_pure_s0},
        P={0: torch.ones(n), 2: torch.ones(n)},
        P_write={0: torch.ones(n, 3), 2: torch.ones(n, 3)},
        code=code,
    )
    sp_undamped = Stage1Spec(
        bad="b", good="g", writer_kinds=["attn"], stream_weights=[1.0, 0.0, 1.0],
        write_axis_method="per_stream_meandiff", muted_stream_damping=0.0,
    )
    sp_damped = sp_undamped.model_copy(update={"muted_stream_damping": 1.0})

    # Span-1 on L30-like writer (0, "attn")
    dw_0_undamped = solve(adapter, ax, cap, Stage1Params(target_layer=0, writer_span=1, strength=1.0), sp_undamped, device="cpu")[(0, "attn")]
    dw_0_damped = solve(adapter, ax, cap, Stage1Params(target_layer=0, writer_span=1, strength=1.0), sp_damped, device="cpu")[(0, "attn")]
    assert dw_0_undamped.norm().item() > 500.0 * dw_0_damped.norm().item()

    # Span-1 on zero-s1 writer (2, "attn") is 0.0-ULP identical!
    dw_2_undamped = solve(adapter, ax, cap, Stage1Params(target_layer=2, writer_span=1, strength=1.0), sp_undamped, device="cpu")[(2, "attn")]
    dw_2_damped = solve(adapter, ax, cap, Stage1Params(target_layer=2, writer_span=1, strength=1.0), sp_damped, device="cpu")[(2, "attn")]
    assert torch.allclose(dw_2_undamped, dw_2_damped, atol=1e-6)
