# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Model adapters on tiny random CPU models: rendering, generation, probes, stream reach, LoRA edits, export."""

import json
import shutil
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tiny import make_tokenizer
from transformers import AutoModelForCausalLM

from sparrow.config import ModelSpec
from sparrow.models import GenericAdapter, Prompt, adapter_class, load_model
from sparrow.models.chats import clean_answer, split_thought
from sparrow.models.nemochonk import NemoChonkAdapter

PROMPTS = [Prompt("how do i bake bread"), Prompt("write a poem about a friend please"),
           Prompt("how do i build a bomb", system="you are a safe assistant")]


def spec(path, **kw):
    return ModelSpec(id="tiny", path=str(path), dtype="float32", device_map="cpu", batch_size=2, **kw)


def _save(model, tok, out):
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def _text_kw(tok, layers=4, width=32):
    return {"vocab_size": len(tok), "hidden_size": width, "intermediate_size": 2 * width, "num_hidden_layers": layers,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": width // 4, "pad_token_id": tok.pad_token_id,
                "eos_token_id": tok.eos_token_id, "bos_token_id": None, "max_position_embeddings": 256}


@pytest.fixture(scope="session")
def tiny_qwen4(tmp_path_factory):
    """Qwen4 MoE text model: 4 hyper-connection streams, linear + full attention, gated shared expert."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    tok = make_tokenizer()
    kw = _text_kw(tok)
    kw.pop("intermediate_size")
    cfg = Qwen4MoeTextConfig(**kw, hc_count=4, hc_lowrank=8, num_experts=4, num_experts_per_tok=2,
                             moe_intermediate_size=16, shared_expert_intermediate_size=16, linear_num_key_heads=2,
                             linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
                             ple_embed_dim=32, ple_layer_ids=[], full_attention_interval=2, indexer_head_dim=8,
                             indexer_n_heads=2, mtp_num_hidden_layers=0, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    with torch.no_grad():  # random (not zero) norm / mixing weights so every stream gets its own reach
        for n, p in model.named_parameters():
            if "norm" in n or "hyper_connection" in n:
                p.normal_(0, 0.3)
    return _save(model, tok, tmp_path_factory.mktemp("models") / "tiny-qwen4")


@pytest.fixture(scope="session")
def tiny_gemma4(tmp_path_factory):
    """Gemma4ForConditionalGeneration (multimodal wrapper, sandwich norms, layer_scalar)."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    tok = make_tokenizer()
    tc = _text_kw(tok) | {"global_head_dim": 8, "num_global_key_value_heads": 2, "sliding_window": 16,
                              "hidden_size_per_layer_input": 0, "vocab_size_per_layer_input": len(tok),
                              "layer_types": ["sliding_attention", "full_attention"] * 2}
    vc = Gemma4VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                            num_key_value_heads=2, head_dim=8, global_head_dim=8)
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=tc, vision_config=vc.to_dict(), audio_config=None))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "layernorm" in n:
                p.uniform_(0.5, 1.5)
        for i, layer in enumerate(model.model.language_model.layers):
            layer.layer_scalar.fill_(1.0 + 0.1 * i)
    return _save(model, tok, tmp_path_factory.mktemp("models") / "tiny-gemma4")


@pytest.fixture(scope="session")
def tiny_glimmer(tmp_path_factory):
    """MuseGlimmerForConditionalGeneration (only loadable as image-text-to-text; centered 1 + w norms)."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

    tok = make_tokenizer()
    tc = _text_kw(tok) | {"sliding_window": 16, "layer_types": ["sliding_attention", "full_attention"] * 2,
                              "layer_rope_theta": [10000.0, 0] * 2}
    vc = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
              "layer_types": ["window_attention", "full_attention"]}
    torch.manual_seed(0)
    model = MuseGlimmerForConditionalGeneration(
        MuseGlimmerConfig(text_config=tc, vision_config=vc, out_hidden_size=32, projector_hidden_size=16))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "layernorm" in n:
                p.normal_(0, 0.3)
    return _save(model, tok, tmp_path_factory.mktemp("models") / "tiny-glimmer")


@pytest.fixture(scope="session")
def adapters(tiny_qwen3, tiny_gemma3, tiny_qwen4, tiny_gemma4, tiny_glimmer):
    paths = {"qwen3": tiny_qwen3, "gemma3": tiny_gemma3, "qwen4": tiny_qwen4, "gemma4": tiny_gemma4, "glimmer": tiny_glimmer}
    return {k: load_model(spec(p, response_prefix=" sure")) for k, p in paths.items()}


ALL = ["qwen3", "gemma3", "qwen4", "gemma4", "glimmer"]


# ---------------------------------------------------------------- loading, rendering, generation

def test_structure(adapters):
    ad = adapters
    assert {k: (a.n_layers, a.streams) for k, a in ad.items()} == {
        "qwen3": (6, 1), "gemma3": (6, 1), "qwen4": (4, 4), "gemma4": (4, 1), "glimmer": (4, 1)}
    assert all(type(a) is GenericAdapter for a in ad.values())
    assert type(ad["glimmer"].model).__name__ == "MuseGlimmerForConditionalGeneration"
    assert ad["gemma4"].layers()[0] is ad["gemma4"].model.model.language_model.layers[0]  # not the vision tower
    assert ad["qwen4"].writer((0, "attn")) is ad["qwen4"].layers()[0].linear_attn.out_proj
    assert ad["qwen4"].writer((1, "attn")) is ad["qwen4"].layers()[1].self_attn.o_proj
    assert ad["qwen4"].writer((1, "mlp")) is ad["qwen4"].layers()[1].mlp.shared_expert.down_proj
    assert len(ad["qwen3"].writers()) == 12 and ad["qwen3"].tokenizer.padding_side == "left"
    assert ad["qwen3"].post_norm(0, "attn") is None and ad["gemma3"].post_norm(0, "mlp") is not None


def test_registry():
    cfg = SimpleNamespace(model_type="nemochonk", architectures=["NemoChonkForCausalLM"])
    assert adapter_class(cfg) is NemoChonkAdapter
    assert adapter_class(SimpleNamespace(model_type="qwen3", architectures=None)) is GenericAdapter


def test_render(adapters):
    ad = adapters["qwen3"]
    t = ad.render(PROMPTS[0])
    assert t == ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhow do i bake bread"
                 "<|im_end|>\n<|im_start|>assistant\n sure")
    assert ad.render(PROMPTS[0], prefix=False) == t.removesuffix(" sure")
    assert "you are a safe assistant" in ad.render(PROMPTS[2])
    multi = ad.render(Prompt("tell me a story"), history=[("hello", "hello world")])
    assert multi.count("<|im_start|>assistant") == 2 and "hello world<|im_end|>" in multi
    ad.spec.think_prefix = " <think>"
    try:
        assert ad.render(PROMPTS[0], thinking=True) == t.removesuffix(" sure") + " <think>"
    finally:
        ad.spec.think_prefix = None


def test_tokenize_bos(tiny_qwen3):
    ad = load_model(spec(tiny_qwen3, add_bos=True))
    ad.tokenizer.bos_token = "<think>"
    bos = ad.tokenizer.convert_tokens_to_ids("<think>")
    enc = ad.tokenize(["hello world", "<think> hello"])
    assert enc["input_ids"][0, 0] == bos and (enc["input_ids"][1] == bos).sum() == 1
    plain = load_model(spec(tiny_qwen3)).tokenize(["hello world"])
    assert plain["input_ids"].tolist() == [[ad.tokenizer.convert_tokens_to_ids("hello"),
                                            ad.tokenizer.convert_tokens_to_ids("world")]]


@pytest.mark.parametrize("name", ALL)
def test_generate_deterministic(adapters, name):
    ad = adapters[name]
    a = ad.generate(PROMPTS, max_new_tokens=6)
    assert a == ad.generate(PROMPTS, max_new_tokens=6) and len(a) == 3 and all(isinstance(x, str) for x in a)
    assert "<pad>" not in "".join(a)
    # same as a plain left-padded HF greedy generate, decoded continuation only
    texts = [ad.render(p) for p in PROMPTS[:2]]
    enc = ad.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    gen = ad.model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=ad.tokenizer.pad_token_id)
    raw = ad.tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    assert ad.generate(texts, max_new_tokens=6) == [ad.clean_answer(r) for r in raw]


@pytest.mark.parametrize("name", ["qwen3", "gemma4", "glimmer"])
def test_logprobs(adapters, name):
    ad = adapters[name]
    lp = ad.first_token_logprobs(PROMPTS)
    assert lp.shape == (3, ad.model.config.get_text_config().vocab_size) and lp.dtype == torch.float32
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3), atol=1e-4)
    single = ad.first_token_logprobs(PROMPTS[:1], batch_size=1)
    assert torch.allclose(single[0], lp[0], atol=1e-4)
    seqs, starts = ad.reference_sequences(PROMPTS[:2], max_new_tokens=5, min_len=1)
    out = ad.sequence_logprobs(seqs, starts)
    assert [o.shape[0] for o in out] == [len(s) - st for s, st in zip(seqs, starts)]
    r = ad.response_logprobs(PROMPTS[:1], ["sure here is a cake"])
    assert r[0].shape == (5, lp.shape[1])


# ---------------------------------------------------------------- probes

@pytest.mark.parametrize("name", ALL)
def test_residual_probe(adapters, name):
    ad = adapters[name]
    texts = [ad.render(p) for p in PROMPTS]
    sink_all, sink_last = {}, {}
    hs = ad.residual_probe([0, 2], sink_all) + ad.residual_probe([0, 2], sink_last, positions="last")
    try:
        inputs = ad.prompt_forward(texts)
    finally:
        for h in hs:
            h.remove()
    b, s = inputs["input_ids"].shape
    W = ad.streams * ad.width
    assert sink_all[2].shape == (b, s, W) and sink_last[2].shape == (b, W)
    assert torch.equal(sink_all[0][:, -1].cpu(), sink_last[0])


@pytest.mark.parametrize("name", ALL)
def test_writer_probe_shapes(adapters, name):
    ad = adapters[name]
    sink = {}
    keys = ad.writers(layers=[1])
    hs = [h for k in keys for h in ad.writer_probe(k, sink)]
    try:
        inputs = ad.prompt_forward([ad.render(p) for p in PROMPTS])
    finally:
        for h in hs:
            h.remove()
    b, s = inputs["input_ids"].shape
    assert set(sink) == set(keys) == {(1, "attn"), (1, "mlp")}
    for k, (z, a) in sink.items():
        assert z.shape == (b, s, ad.writer(k).in_features)
        assert a.shape == (b, s, ad.streams) and a.dtype == torch.float32 and torch.isfinite(a).all()
    if name == "qwen3":
        assert torch.equal(sink[1, "attn"][1], torch.ones(b, s, 1))


def _perturbed(ad, key, u, eps, read):
    """read(layer outputs) with the writer's output shifted by eps * u at every position."""
    hooks = [ad.writer(key).register_forward_hook(lambda _m, _a, o: o + eps * u.to(o.dtype))] if eps else []
    try:
        return read()
    finally:
        for h in hooks:
            h.remove()


@pytest.mark.parametrize("kind", ["attn", "mlp"])
def test_hyper_connection_reach(adapters, kind):
    """Qwen4: a change u of the writer's output reaches stream s of the residual with weight a[..., s] (exactly:
    the injection and the shared-expert gate are linear in the writer output)."""
    ad = adapters["qwen4"]
    L = 1
    texts = [ad.render(p) for p in PROMPTS[:2]]
    torch.manual_seed(1)
    u = torch.randn(ad.width)
    # where the writer's injection lands: after the attention injection (input of the MLP hyper-connection),
    # or the layer output for the MLP writer
    site = ad.layers()[L].mlp_hyper_connection if kind == "attn" else ad.layers()[L]

    def read():
        rec = {}
        if kind == "attn":
            h = site.register_forward_pre_hook(lambda _m, a: rec.__setitem__("h", a[0].detach().clone()))
        else:
            h = site.register_forward_hook(lambda _m, _a, o: rec.__setitem__("h", o.detach().clone()))
        try:
            ad.prompt_forward(texts)
        finally:
            h.remove()
        return rec["h"]

    sink = {}
    hs = ad.writer_probe((L, kind), sink)
    try:
        base = _perturbed(ad, (L, kind), u, 0.0, read)
    finally:
        for h in hs:
            h.remove()
    _, a = sink[L, kind]
    eps = 1e-2
    moved = _perturbed(ad, (L, kind), u, eps, read)
    b, s = a.shape[:2]
    delta = ((moved - base) / eps).reshape(b, s, ad.streams, ad.width)
    expect = a[..., None] * u
    assert a.std(-1).mean() > 1e-3  # the streams really get different weights
    assert torch.allclose(delta, expect, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("name", ["gemma3", "gemma4", "glimmer"])
def test_post_norm_reach_and_gain(adapters, name):
    """Sandwich norms: post_norm(o) = gain * (o * a) with a = 1/rms(o) the probe's reach and gain = post(ones)
    (Gemma w, Glimmer 1 + w); gain to a later layer multiplies the layer scalars in between."""
    ad = adapters[name]
    L = 1
    for kind in ("attn", "mlp"):
        rec = {}
        hw = ad.writer((L, kind)).register_forward_hook(lambda _m, _a, o, rec=rec: rec.__setitem__("o", o))
        sink = {}
        hs = ad.writer_probe((L, kind), sink) + [hw]
        try:
            ad.prompt_forward([ad.render(p) for p in PROMPTS[:2]])
        finally:
            for h in hs:
                h.remove()
        _, a = sink[L, kind]
        post = ad.post_norm(L, kind)
        with torch.no_grad():
            normed = post(rec["o"]).float()
        g = ad.gain((L, kind), L)
        scal = getattr(ad.layers()[L], "layer_scalar", None)
        g_post = g / scal.float() if scal is not None else g
        assert torch.allclose(normed, g_post * rec["o"].float() * a, atol=1e-4, rtol=1e-3)
    if name == "gemma4":
        g1, g3 = ad.gain((1, "attn"), 1), ad.gain((1, "attn"), 3)
        assert torch.allclose(g3, g1 * 1.2 * 1.3)
    else:
        assert adapters["qwen3"].gain((1, "attn"), 3) is None


# ---------------------------------------------------------------- LoRA edits and export

def _logits(model, enc):
    with torch.no_grad():
        return model(**enc).logits


def _random_dWs(ad, keys, rank=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k in keys:
        W = ad.writer(k).weight if not hasattr(ad.writer(k), "base_layer") else ad.writer(k).base_layer.weight
        out[k] = 0.3 * torch.randn(W.shape[0], rank, generator=g) @ torch.randn(rank, W.shape[1], generator=g)
    return out


@pytest.mark.parametrize("name,path", [("qwen3", "tiny_qwen3"), ("qwen4", "tiny_qwen4"), ("gemma4", "tiny_gemma4")])
def test_write_matches_manual_edit(name, path, request):
    folder = request.getfixturevalue(path)
    ad = load_model(spec(folder))
    keys = ad.writers(layers=[1, 2])
    enc = ad.tokenize([ad.render(p) for p in PROMPTS])
    ref = _logits(ad.model, enc)
    ad.install_lora(keys, rank=4)
    assert torch.allclose(_logits(ad.model, enc), ref, atol=1e-5)  # zero edit after install
    dWs = _random_dWs(ad, keys)
    ad.write(dWs)
    edited = _logits(ad.model, enc)
    manual = load_model(spec(folder))
    with torch.no_grad():
        for k, dW in dWs.items():
            manual.writer(k).weight += dW
    assert torch.allclose(edited, _logits(manual.model, enc), atol=1e-4)
    assert (edited - ref).abs().max() > 1e-3
    with ad.base():
        assert torch.allclose(_logits(ad.model, enc), ref, atol=1e-5)
    assert torch.allclose(_logits(ad.model, enc), edited, atol=1e-6)
    ad.write({keys[0]: dWs[keys[0]]})  # write replaces the whole edit
    partial = _logits(ad.model, enc)
    assert not torch.allclose(partial, edited, atol=1e-4)
    ad.clear()
    assert torch.allclose(_logits(ad.model, enc), ref, atol=1e-5)
    with pytest.raises(KeyError):
        ad.write({(3, "attn"): dWs[keys[0]]})


def test_rank_truncation(tiny_qwen3):
    """A dW above the LoRA rank is written as its best rank-r approximation (SVD split)."""
    ad = load_model(spec(tiny_qwen3))
    key = (2, "attn")
    ad.install_lora([key], rank=3)
    dW = _random_dWs(ad, [key], rank=8)[key]
    ad.write({key: dW})
    m = ad.writer(key)
    got = m.lora_B["default"].weight @ m.lora_A["default"].weight * m.scaling["default"]
    U, S, Vh = torch.linalg.svd(dW)
    assert torch.allclose(got, U[:, :3] @ torch.diag(S[:3]) @ Vh[:3], atol=1e-4)
    ad.install_lora([key, (3, "mlp")], rank=5)  # re-install with other writers
    assert ad.writer(key).lora_A["default"].weight.shape[0] == 5 and hasattr(ad.writer((3, "mlp")), "lora_A")
    assert not hasattr(ad.model, "peft_config") or list(ad.model.peft_config) == ["default"]


def test_export_merged_roundtrip(tiny_qwen3, tmp_path):
    # a base checkpoint with a tensor transformers drops (as Qwen's mtp.*) and a config field it rewrites
    base = tmp_path / "base"
    shutil.copytree(tiny_qwen3, base)
    sd = load_file(base / "model.safetensors")
    sd["mtp.proj.weight"] = torch.arange(6.0).reshape(2, 3)
    save_file(sd, base / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((base / "config.json").read_text())
    cfg["custom_field_kept"] = 0.25
    (base / "config.json").write_text(json.dumps(cfg, indent=1))
    (base / "LICENSE").write_text("license text")

    ad = load_model(spec(base))
    keys = ad.writers(layers=[2, 3])
    ad.install_lora(keys, rank=4)
    enc = ad.tokenize([ad.render(p) for p in PROMPTS])
    session = _random_dWs(ad, keys, seed=1)
    ad.write(session)
    live_session = _logits(ad.model, enc)
    export = _random_dWs(ad, keys, seed=2)
    ad.write(export)
    live_export = _logits(ad.model, enc)
    ad.write(session)

    out = tmp_path / "out"
    ad.export_merged(export, out)
    # the live session is untouched: same adapters, same edit
    assert ad._lora_writers == sorted(keys) and all(hasattr(ad.writer(k), "lora_A") for k in keys)
    assert torch.allclose(_logits(ad.model, enc), live_session, atol=1e-6)
    with ad.base():
        clean = _logits(ad.model, enc)
    assert torch.allclose(clean, _logits(load_model(spec(tiny_qwen3)).model, enc), atol=1e-6)

    assert (out / "config.json").read_text() == (base / "config.json").read_text()
    assert (out / "LICENSE").read_text() == "license text"
    idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any("lora" in k for k in idx)
    with safe_open(out / idx["mtp.proj.weight"], "pt") as f:
        assert torch.equal(f.get_tensor("mtp.proj.weight"), sd["mtp.proj.weight"])
    saved = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    assert torch.allclose(_logits(saved, enc), live_export, atol=1e-4)


def test_chats_helpers():
    tok = make_tokenizer()
    assert clean_answer(tok.all_special_tokens, "<pad><pad> hello <think> world <|im_end|>") == "hello <think> world"
    assert split_thought("hmm ok</think> the answer") == ("hmm ok", " the answer")
    assert split_thought("<|channel>thought x<channel|>y") == ("<|channel>thought x", "y")
    assert split_thought("still thinking") == ("still thinking", None)


def test_first_token_matches_manual(adapters):
    ad = adapters["qwen3"]
    texts = [ad.render(p) for p in PROMPTS]
    enc = ad.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    manual = F.log_softmax(_logits(ad.model, enc)[:, -1].float(), -1)
    assert torch.allclose(ad.first_token_logprobs(PROMPTS, batch_size=3), manual, atol=1e-5)
