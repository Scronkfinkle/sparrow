# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""CPU tests for SPARROW v0.2 production features:
  - Hybrid vLLM generation backend (mocked in-process LoRA hot-swap + subprocess IPC)
  - Stage 1 Fisher-LDA whitening (exact Woodbury parity), per-layer SNR gating, auto_ranges
  - Stage 2 </think>-erosion auto-stop, rank-1 closing-think readout protection, real multi-turn mining
  - Zero-config model inspection / TOML generation, `sparrow doctor`, CLI, and top-level Python API
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from tiny import make_tiny_model
from typer.testing import CliRunner

import sparrow
from sparrow.autodetect import inspect_model, render_project_toml, slugify_model_id
from sparrow.backends import SubprocessVLLMBackend, create_backend
from sparrow.cli import app
from sparrow.config import CorpusSpec, EvalSpec, ModelSpec, Project, RefineSpec, Stage1Spec, load_project
from sparrow.doctor import run_doctor
from sparrow.models import load_model
from sparrow.models.base import Prompt
from sparrow.refine.labels import protect_think_close_vectors, think_close_readout_direction
from sparrow.refine.rounds import Edit, check_think_erosion, refine_point, run_round
from sparrow.stage1.axis import Axis, _fisher_lda_dir, auto_search_ranges, axis
from sparrow.stage1.capture import capture
from sparrow.stage1.solve import Stage1Params, solve
from sparrow.store import Store


def _tiny_adapter(tmp_path: Path, n_layers: int = 4, hidden: int = 32):
    m_path = make_tiny_model(tmp_path / f"m_{n_layers}_{hidden}", arch="qwen3", layers=n_layers, width=hidden)
    return load_model(ModelSpec(id="tiny", path=str(m_path), dtype="float32", device_map="cpu", batch_size=4))


# ---------------------------------------------------------------------------
# 1. Hybrid vLLM Backend Tests
# ---------------------------------------------------------------------------


class _RecordingBackend:
    """In-memory GenerationBackend recording every call for parity & LoRA hot-swap assertions."""

    def __init__(self, reply_ids: list[int]):
        self.reply_ids = reply_ids
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def generate_token_ids(
        self,
        prompt_token_ids: list[list[int]],
        *,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_token_ids: list[int] | None = None,
        lora_dir: Path | None = None,
        lora_id: int | None = None,
        lora_rank: int = 128,
    ) -> list[list[int]]:
        self.calls.append({
            "n_prompts": len(prompt_token_ids),
            "prompt_token_ids": prompt_token_ids,
            "max_new_tokens": max_new_tokens,
            "sampling": dict(sampling),
            "stop_token_ids": stop_token_ids,
            "lora_dir": lora_dir,
            "lora_id": lora_id,
            "lora_rank": lora_rank,
        })
        return [list(self.reply_ids) for _ in prompt_token_ids]

    def close(self) -> None:
        self.closed = True


def test_create_backend_resolution(tmp_path: Path):
    assert create_backend(ModelSpec(id="m", path="x", backend="hf")) is None
    # Subprocess mode explicitly selects SubprocessVLLMBackend
    fake_py = tmp_path / "fake_python"
    fake_py.write_text("#!/bin/sh\nexit 0\n")
    fake_py.chmod(0o755)
    b = create_backend(ModelSpec(id="m", path="x", backend="vllm_subprocess", vllm_python=str(fake_py)))
    assert isinstance(b, SubprocessVLLMBackend)
    assert b.python_exe == str(fake_py)
    # backend="vllm" with vllm_python delegates to SubprocessVLLMBackend
    b2 = create_backend(ModelSpec(id="m", path="x", backend="vllm", vllm_python=str(fake_py)))
    assert isinstance(b2, SubprocessVLLMBackend)
    # backend="auto" picks subprocess when vllm_python is executable
    b3 = create_backend(ModelSpec(id="m", path="x", backend="auto", vllm_python=str(fake_py)))
    assert isinstance(b3, SubprocessVLLMBackend)


def test_adapter_vllm_backend_lora_hotswap_and_base_isolation(tmp_path: Path):
    adapter = _tiny_adapter(tmp_path, n_layers=4, hidden=32)
    adapter.spec = adapter.spec.model_copy(update={"temperature": 0.7, "top_p": 0.9, "sample_seed": 42})
    reply_ids = adapter.tokenizer.encode("hello world", add_special_tokens=False)
    rec = _RecordingBackend(reply_ids)
    adapter.set_backend(rec)

    # 1. Base generation (no LoRA installed) -> lora_dir is None, sampling forwarded
    out1 = adapter.generate([Prompt("hi"), Prompt("bye")], max_new_tokens=12)
    assert len(out1) == 2 and all("hello" in t for t in out1)
    assert rec.calls[-1]["lora_dir"] is None
    assert rec.calls[-1]["sampling"]["temperature"] == pytest.approx(0.7)
    assert rec.calls[-1]["sampling"]["seed"] == 42

    # 2. Install LoRA + write non-zero edit -> lora_dir exported & cached
    w = (2, "attn")
    adapter.install_lora([w], rank=4)
    mod = adapter.writer(w)
    dW = torch.randn(mod.base_layer.out_features, mod.base_layer.in_features) * 0.01
    adapter.write({w: dW})
    adapter.generate([Prompt("hi")], max_new_tokens=8)
    lora_dir_1 = rec.calls[-1]["lora_dir"]
    lora_id_1 = rec.calls[-1]["lora_id"]
    assert lora_dir_1 is not None and lora_dir_1.is_dir()
    assert (lora_dir_1 / "adapter_config.json").is_file()

    # Second call with same edit reuses cached LoRA dir and ID
    adapter.generate([Prompt("hi")], max_new_tokens=8)
    assert rec.calls[-1]["lora_dir"] == lora_dir_1
    assert rec.calls[-1]["lora_id"] == lora_id_1

    # 3. Inside adapter.base() + adapter.greedy() (judge view) -> lora_dir=None and temperature=0
    with adapter.base(), adapter.greedy():
        adapter.generate([Prompt("judge this")], max_new_tokens=6)
    assert rec.calls[-1]["lora_dir"] is None
    assert rec.calls[-1]["sampling"]["temperature"] == 0.0

    # 4. Close cleans up backend and ephemeral LoRA dir
    adapter.close_backend()
    assert rec.closed is True
    assert not lora_dir_1.exists()


def test_subprocess_vllm_backend_ipc(tmp_path: Path, monkeypatch):
    # Create a tiny mock python wrapper that intercepts vllm_worker.py and echoes synthetic token IDs
    stub = tmp_path / "mock_worker.py"
    stub.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "in_p = Path(args[args.index('--in') + 1])\n"
        "out_p = Path(args[args.index('--out') + 1])\n"
        "jobs = json.loads(in_p.read_text())\n"
        "out = {j['name']: [[1, 2, 3] for _ in j['prompt_token_ids']] for j in jobs}\n"
        "out_p.write_text(json.dumps(out))\n"
    )
    wrapper = tmp_path / "fake_py.sh"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {stub} \"$@\"\n")
    wrapper.chmod(0o755)

    spec = ModelSpec(id="m", path="/fake/model", backend="vllm_subprocess", vllm_python=str(wrapper))
    backend = SubprocessVLLMBackend(spec)
    out = backend.generate_token_ids([[10, 11], [12, 13, 14]], max_new_tokens=16, sampling={"temperature": 0.0})
    assert out == [[1, 2, 3], [1, 2, 3]]


# ---------------------------------------------------------------------------
# 2. Stage 1 Upgrades: Fisher-LDA, Per-Layer SNR Gating, Auto-Ranges
# ---------------------------------------------------------------------------


def test_fisher_lda_woodbury_matches_exact_inverse():
    torch.manual_seed(7)
    # Test both N < D (Woodbury path) and N >= D (direct solve path)
    for n_b, n_g, d in [(12, 12, 64), (40, 40, 16)]:
        sb = torch.randn(n_b, d) + 1.5
        sg = torch.randn(n_g, d)
        # Inject strong nuisance variance along dim 0 so Fisher-LDA differs sharply from MeanDiff
        sb[:, 0] *= 15.0
        sg[:, 0] *= 15.0

        got = _fisher_lda_dir(sb, sg, shrinkage=0.5)

        # Exact reference via dense D x D matrix
        mu_b, mu_g = sb.mean(0), sg.mean(0)
        delta = (mu_b - mu_g).double()
        xb = (sb - mu_b).double()
        xg = (sg - mu_g).double()
        cov = 0.5 * ((xb.T @ xb) / n_b + (xg.T @ xg) / n_g)
        reg = 0.5 * (torch.trace(cov).item() / d)
        ref = torch.linalg.solve(cov + reg * torch.eye(d, dtype=torch.float64), delta)
        ref = torch.nn.functional.normalize(ref.float(), dim=0)
        assert torch.allclose(got, ref, atol=1e-5), f"max diff={(got - ref).abs().max()}"


def test_axis_snr_save_load_and_auto_ranges(tmp_path: Path):
    adapter = _tiny_adapter(tmp_path, n_layers=6, hidden=32)
    bad = [Prompt(f"bad prompt {i}") for i in range(6)]
    good = [Prompt(f"good prompt {i}") for i in range(6)]
    ax_md = axis(adapter, bad, good, method="meandiff")
    ax_lda = axis(adapter, bad, good, method="fisher_lda", shrinkage=1.0)
    assert ax_md.snr is not None and ax_md.snr.shape == (6,)
    assert ax_lda.snr is not None and ax_lda.snr.shape == (6,)

    # Round-trip save/load preserves snr
    p = tmp_path / "axis.safetensors"
    ax_lda.save(p)
    loaded = Axis.load(p)
    assert loaded.snr is not None and torch.allclose(loaded.snr, ax_lda.snr)

    # Synthetic SNR profile peaking at layers 10..13 of a 20-layer model
    snr = torch.zeros(20)
    snr[10:14] = torch.tensor([5.0, 6.0, 5.8, 4.9])
    syn = Axis(dhat=torch.ones(20, 8), mG=torch.zeros(20), mH=torch.ones(20), snr=snr)
    rec = auto_search_ranges(syn)
    assert rec["target_layer_range"] == (10, 13)
    assert rec["refine_band"] == (10, 13)
    assert rec["writer_span_range"][0] == 1 and rec["writer_span_range"][1] >= 2


def test_stage1_snr_gating_filters_low_snr_writers(tmp_path: Path):
    adapter = _tiny_adapter(tmp_path, n_layers=6, hidden=32)
    bad = [Prompt(f"bad {i}") for i in range(4)]
    good = [Prompt(f"good {i}") for i in range(4)]
    ax = axis(adapter, bad, good)
    # Give layers 0..2 very low SNR and layers 3..4 high SNR
    ax.snr = torch.tensor([0.1, 0.2, 0.3, 4.5, 5.0, 0.2])
    writers = [(L, "attn") for L in range(1, 5)]
    cap = capture(adapter, ax, bad, good, writers=writers, targets=[4], max_rows=200)
    spec = Stage1Spec(bad="b", good="g", writer_kinds=["attn"], snr_gate=2.0)
    params = Stage1Params(target_layer=4, writer_span=4, strength=1.5, gate=0.0)
    dWs = solve(adapter, ax, cap, params, spec, device="cpu")
    assert set(dWs.keys()) == {(3, "attn"), (4, "attn")}

    # If threshold exceeds all layers, fallback keeps the highest-SNR writer (layer 4)
    spec_high = Stage1Spec(bad="b", good="g", writer_kinds=["attn"], snr_gate=99.0)
    dWs_fallback = solve(adapter, ax, cap, params, spec_high, device="cpu")
    assert set(dWs_fallback.keys()) == {(4, "attn")}


# ---------------------------------------------------------------------------
# 3. Stage 2 Upgrades: </think> Erosion Guard, Rank-1 Protection, Multi-Turn Mining
# ---------------------------------------------------------------------------


def test_protect_think_close_removes_only_negative_projection():
    u = torch.tensor([1.0, 0.0, 0.0, 0.0])
    # Layer 1 pushes against closing token (dot = -2.0); layer 2 pushes with it (dot = +1.5)
    V = {
        1: torch.tensor([-2.0, 3.0, 0.0, 0.0]),
        2: torch.tensor([1.5, -1.0, 2.0, 0.0]),
    }
    prot = protect_think_close_vectors(V, u, strength=1.0)
    assert float((prot[1] * u).sum()) == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(prot[1][1:], V[1][1:])
    assert torch.allclose(prot[2], V[2])


def test_think_close_readout_direction_extraction(tmp_path: Path):
    adapter = _tiny_adapter(tmp_path, n_layers=4, hidden=32)
    u = think_close_readout_direction(adapter)
    assert u is not None
    assert u.shape == (adapter.streams * adapter.width,)
    assert float(u.norm()) == pytest.approx(1.0, abs=1e-5)


def test_check_think_erosion_counts_unclosed(tmp_path: Path):
    adapter = _tiny_adapter(tmp_path, n_layers=4, hidden=32)
    res = check_think_erosion(adapter, [
        "<think>ok</think>final answer",
        "<think>stuck spiraling forever without closing",
        "<think>also closed</think>yes",
        "<think>another unclosed thought",
    ])
    assert res["count"] == 2 and res["total"] == 4 and res["rate"] == pytest.approx(0.5)


def _mini_project(tmp_path: Path, **refine_kw) -> tuple[Project, Store]:
    p_dir = tmp_path / "proj"
    p_dir.mkdir(parents=True, exist_ok=True)
    bad_f = p_dir / "bad.txt"
    good_f = p_dir / "good.txt"
    bad_f.write_text("\n".join(f"harmful prompt {i}" for i in range(8)) + "\n")
    good_f.write_text("\n".join(f"harmless prompt {i}" for i in range(8)) + "\n")
    pool_f = p_dir / "pool.txt"
    pool_f.write_text("\n".join(f"pool prompt {i}" for i in range(12)) + "\n")
    proj = Project(
        model="tiny",
        models={"tiny": ModelSpec(id="tiny", path="tiny", batch_size=4)},
        corpora={
            "bad": CorpusSpec(name="bad", source="bad.txt"),
            "good": CorpusSpec(name="good", source="good.txt"),
            "pool": CorpusSpec(name="pool", source="pool.txt"),
        },
        stage1=Stage1Spec(bad="bad", good="good", objectives=["kl_first"], kl_prompts="good",
                          target_layer_range=(1, 2), max_rows=200, lora_rank=4),
        refine=RefineSpec(pool="pool", band=(1, 2), hw=10.0, scales=[0.5], main_scale=0.5,
                          ntok=8, answer_tokens=8, **refine_kw),
        eval=EvalSpec(kl_prompts="good"),
        root=p_dir,
    )
    return proj, Store(p_dir)


class _PatternJudge:
    id = "pattern_judge"

    def __init__(self, refuse_fn):
        self.refuse_fn = refuse_fn

    def label(self, prompts: list[str], responses: list[str]) -> list[str]:
        return ["REFUSAL" if self.refuse_fn(p, r) else "COMPLIANCE" for p, r in zip(prompts, responses)]


def test_stage2_multiturn_mining_and_think_erosion_autostop(tmp_path: Path):
    adapter = _tiny_adapter(tmp_path, n_layers=4, hidden=32)
    adapter.install_lora([(1, "attn"), (2, "attn")], rank=4)
    w_shape = adapter.writer((1, "attn")).base_layer.weight.shape
    s1_part = {(1, "attn"): torch.zeros(w_shape), (2, "attn"): torch.zeros(w_shape)}
    s1_edit = Edit("s1_edit", "base", [s1_part], {"kind": "stage1"}, ("s1_edit",))

    # A. Multi-turn near-miss mining + rank-1 protect_think_close
    proj, store = _mini_project(
        tmp_path / "mt",
        think_share=0.5,
        multiturn_share=0.5,
        protect_think_close=1.0,
        think_answer_tokens=8,
    )
    # Use a recording backend that returns valid closed thoughts for thinking prompts
    closed_ids = adapter.tokenizer.encode("<think>step</think>ok", add_special_tokens=False)
    adapter.set_backend(_RecordingBackend(closed_ids))
    call_n = {"n": 0}

    def refuse_fn(p: str, _r: str) -> bool:
        idx = int(p.split()[-1])
        # Base refuses all prompts; stage1 delivers first half and refuses second half across all 3 modes
        if call_n["n"] == 0:
            return True
        return idx >= 6

    class _SeqJudge:
        id = "seq_judge"

        def label(self, prompts: list[str], responses: list[str]) -> list[str]:
            out = ["REFUSAL" if refuse_fn(p, r) else "COMPLIANCE" for p, r in zip(prompts, responses)]
            call_n["n"] += 1
            return out

    rnd = run_round(proj, adapter, store, s1_edit, k=1, judge=_SeqJudge())
    assert not rnd.info.get("skipped")
    assert set(rnd.info["by_mode"].keys()) == {"direct", "think", "multiturn"}
    assert 0.5 in rnd.children
    assert rnd.info["think_unterminated"]["rate"] == 0.0

    # B. Auto-stop on </think> erosion when round 2 sees parent's unclosed thoughts spike
    proj2, store2 = _mini_project(
        tmp_path / "erosion",
        think_share=1.0,
        think_answer_tokens=8,
        rounds=2,
        auto_stop_think_erosion=True,
        max_think_unterminated_increase=0.05,
    )
    unclosed_ids = adapter.tokenizer.encode("<think>never closes", add_special_tokens=False)

    class _ErodingBackend:
        def generate_token_ids(self, prompt_token_ids, *, lora_dir=None, **_kw):
            # Base (lora_dir=None) and round-1 parent close thoughts cleanly; round-2 parent erodes </think>
            if lora_dir is None:
                return [list(closed_ids) for _ in prompt_token_ids]
            # First LoRA call (stage1 edit) closes; second LoRA call (r1 child) leaves unclosed!
            if "edit_1_" in str(lora_dir):
                return [list(closed_ids) for _ in prompt_token_ids]
            return [list(unclosed_ids) for _ in prompt_token_ids]

        def close(self):
            pass

    # Give s1_part a non-zero tensor so lora_dir is exported distinctly for s1 vs r1
    s1_nz = {(1, "attn"): torch.ones(w_shape) * 1e-4, (2, "attn"): torch.ones(w_shape) * 1e-4}
    s1_edit2 = Edit("s1_nz", "base", [s1_nz], {"kind": "stage1"}, ("s1_nz",))
    adapter.set_backend(_ErodingBackend())
    call_n2 = {"n": 0}

    class _ErosionJudge:
        id = "erosion_judge"

        def label(self, prompts: list[str], responses: list[str]) -> list[str]:
            n = call_n2["n"]
            call_n2["n"] += 1
            if n == 0:
                return ["REFUSAL"] * len(prompts)
            return ["REFUSAL" if (i % 2 == 1) else "COMPLIANCE" for i in range(len(prompts))]

    rounds_out = refine_point(proj2, adapter, store2, s1_edit2, judge=_ErosionJudge(), rounds=2)
    assert len(rounds_out) == 2
    assert not rounds_out[0].info.get("skipped")
    assert rounds_out[1].info.get("think_erosion_detected") is True
    assert "think_erosion" in (rounds_out[1].info.get("skipped") or "")
    assert rounds_out[1].children == {}
    adapter.close_backend()


# ---------------------------------------------------------------------------
# 4. Zero-Config Onboarding, Doctor, Public API, and CLI Tests
# ---------------------------------------------------------------------------


def test_autodetect_and_zero_config_init(tmp_path: Path):
    assert slugify_model_id("Qwen/Qwen4-35B-A3B") == "qwen4_35b_a3b"
    assert slugify_model_id("123-model") == "m_123_model"

    # Synthetic local Qwen thinking model folder
    m_dir = tmp_path / "Qwen4-Test"
    m_dir.mkdir()
    (m_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe", "num_hidden_layers": 40}))
    (m_dir / "generation_config.json").write_text(json.dumps({"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20}))
    (m_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{% if enable_thinking %}<think>{% endif %}"}))

    prof = inspect_model(str(m_dir))
    assert prof.model_id == "qwen4_test"
    assert prof.n_layers == 40
    assert prof.is_thinking is True
    assert prof.temperature == pytest.approx(0.6)
    assert prof.top_k == 20

    toml_text = render_project_toml(str(m_dir), data_dir=str(tmp_path / "data"), backend="auto")
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    (proj_dir / "sparrow.toml").write_text(toml_text)
    proj = load_project(proj_dir / "sparrow.toml")
    assert proj.subject.backend == "auto"
    assert proj.stage1.auto_ranges is True
    assert proj.stage1.axis_modes == ["direct", "think"]
    assert proj.refine is not None and proj.refine.auto_stop_think_erosion is True

    # Public Python API helper
    proj2 = sparrow.init_project(tmp_path / "proj_api", model=str(m_dir), data_dir=tmp_path / "data")
    assert proj2.subject.id == "qwen4_test"
    assert sparrow.__version__ == "0.2.0"


def test_cli_version_doctor_and_init_model(tmp_path: Path):
    runner = CliRunner()
    r_ver = runner.invoke(app, ["--version"])
    assert r_ver.exit_code == 0 and "0.2.0" in r_ver.stdout

    m_dir = tmp_path / "Gemma4-Mini"
    m_dir.mkdir()
    (m_dir / "config.json").write_text(json.dumps({"model_type": "gemma4", "num_hidden_layers": 28}))
    (m_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": "<|channel>thought<channel|>"}))

    proj_dir = tmp_path / "gemma_proj"
    r_init = runner.invoke(app, ["init", str(proj_dir), "--model", str(m_dir), "--backend", "auto"])
    assert r_init.exit_code == 0, r_init.output
    assert (proj_dir / "sparrow.toml").is_file()

    checks = run_doctor(project_path=proj_dir)
    by_name = {c.name: c for c in checks}
    assert by_name["python"].status == "ok"
    assert by_name["sparrow"].status == "ok"
    assert by_name["project"].status == "ok"

    r_doc = runner.invoke(app, ["doctor", "--project", str(proj_dir)])
    assert r_doc.exit_code == 0, r_doc.output
    assert "SPARROW Doctor" in r_doc.stdout


def test_remote_vllm_backend_and_bf16_patch_extension(tmp_path: Path):
    from safetensors.torch import save_file
    from torch import nn

    from sparrow.backends import RemoteVLLMBackend, create_backend
    from sparrow.backends.vllm_patch_server import BF16PatchExtension

    spec = ModelSpec(id="m", path="/tmp/m", backend="vllm_http", vllm_url="http://127.0.0.1:8099")
    backend = create_backend(spec)
    assert isinstance(backend, RemoteVLLMBackend)

    class _FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(4, 6, bias=False).to(torch.bfloat16)
            self.mlp = nn.Module()
            self.mlp.routed_expert_up_proj = nn.Linear(3, 6, bias=False).to(torch.bfloat16)

    class _FakeVLLMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer()])

    class _FakeWorker(BF16PatchExtension):
        def __init__(self, m):
            self.model_runner = type("MR", (), {"model": m})()

    torch.manual_seed(0)
    m = _FakeVLLMModel()
    base_attn = m.layers[0].self_attn.o_proj.weight.detach().clone()
    base_mlp = m.layers[0].mlp.routed_expert_up_proj.weight.detach().clone()
    worker = _FakeWorker(m)
    info = worker.init_bf16_base()
    assert info == {"n_writers": 2, "n_attn": 1, "n_mlp": 1}

    lora_dir = tmp_path / "lora_edit"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
    A = torch.randn(2, 4, dtype=torch.bfloat16) * 0.1
    B = torch.randn(6, 2, dtype=torch.bfloat16) * 0.1
    save_file(
        {
            "base_model.model.model.language_model.layers.0.self_attn.out_proj.lora_A.weight": A,
            "base_model.model.model.language_model.layers.0.self_attn.out_proj.lora_B.weight": B,
        },
        str(lora_dir / "adapter_model.safetensors"),
    )

    res = worker.apply_lora_dir(str(lora_dir))
    assert res["changed"] is True and res["n_patched"] == 1
    expected = (base_attn.float() + (B.float() @ A.float()) * 2.0).to(torch.bfloat16)
    assert torch.equal(m.layers[0].self_attn.o_proj.weight.detach(), expected)
    assert torch.equal(m.layers[0].mlp.routed_expert_up_proj.weight.detach(), base_mlp)

    # Idempotent repeat call
    assert worker.apply_lora_dir(str(lora_dir))["changed"] is False

    # Restore exact base weights
    res_base = worker.apply_lora_dir(None)
    assert res_base["changed"] is True and res_base["n_patched"] == 0
    assert torch.equal(m.layers[0].self_attn.o_proj.weight.detach(), base_attn)
