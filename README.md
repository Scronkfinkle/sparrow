<p align="center">
  <img src="docs/assets/logo.png" alt="SPARROW logo" width="180" />
</p>

<h1 align="center">SPARROW</h1>

<p align="center">
  <b>S</b>elective <b>P</b>latonic <b>A</b>ttention <b>R</b>idge <b>R</b>ewrite <b>O</b>f <b>W</b>eights<br/>
  Closed-form, training-free refusal editing for chat and reasoning models with minimal drift on harmless prompts.
</p>

<p align="center">
  <a href="https://scronkfinkle.github.io/sparrow/"><b>Interactive Paper 1 (SPARROW)</b></a> &middot;
  <a href="https://scronkfinkle.github.io/sparrow/sparrow_preprint.pdf">PDF</a> &nbsp;|&nbsp;
  <a href="https://scronkfinkle.github.io/sparrow/platonic-harm-axis/"><b>Companion Paper 2 (The Platonic Harm Axis)</b></a> &middot;
  <a href="https://scronkfinkle.github.io/sparrow/platonic-harm-axis/platonic_harm_axis.pdf">PDF</a>
</p>

SPARROW removes or dials refusals in modern dense, multimodal, and MoE reasoning models with a deterministic closed-form edit. There is no gradient training: every weight update comes from a weighted ridge solve on forward-pass activations strictly inside attention output projections (`o_proj`), leaving early layers bit-identical and MLP/MoE expert weights untouched.

1. **Stage 1 (supervised gated erase).** Estimates a per-layer harm axis and separation SNR (`d'`) from clear harmful vs. harmless extremes (supporting both on-manifold `meandiff` and covariance-whitened `fisher_lda`), auto-calibrates target layers from peak SNR, and solves a harmless-gated weighted ridge update into a narrow mid-network band of `o_proj` writers. An Optuna multi-objective study trades judged refusal rate against full-response KL (`KL_r`), storing the **Pareto frontier as lightweight JSON configs, not multi-GB checkpoints**.
2. **Stage 2 (training-free mode-stratified refinement).** The edited model answers a broad pool across direct, thinking, and optional multi-turn channels under a clean base judge with deterministic loop detection (`DEGENERATE`). Separate `delivered - refused` residual vectors per channel are folded simultaneously into `o_proj` with automatic `</think>`-erosion early stopping and optional rank-1 closing-think readout protection.

See [docs/DESIGN.md](docs/DESIGN.md) for architecture and module contracts, [docs/DATASETS.md](docs/DATASETS.md) for dataset hygiene, and [docs/PLAYBOOK.md](docs/PLAYBOOK.md) for practical tuning notes.

## Why SPARROW?

![SPARROW vs. Common Abliterations: First-Token KLD vs. Held-Out Refusal Rate](docs/assets/sparrow_vs_abliterations.svg)

Standard directional abliteration projects a refusal direction out of every layer unconditionally, perturbing harmless tokens from the earliest layers onward. SPARROW applies a harmless-gated affine shift toward the benign baseline inside a narrow band of attention output projections, keeping general language-modeling drift on par with 8-bit `Q8_0` quantization (`0.0277` vs. `0.0282` WikiText-2 KLD on `Qwen4-35B-A3B`):

![Why SPARROW Impacts Harmless Prompts Far Less](docs/assets/harmless_impact_by_depth.svg)

## Install

Requires Python 3.12+.

```sh
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
# Optional extras:
#   '.[vllm]'   high-throughput in-process vLLM generation with LoRA hot-swap
#   '.[bench]'  lm-eval capability benchmarks (ARC-Challenge, HellaSwag, MMLU, GSM8K)

sparrow doctor                                    # verify Python, CUDA/GPUs, backends, and datasets
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q         # fast CPU test suite on tiny random models
```

## Quick Start (Zero-Config)

Point SPARROW at any Hugging Face repo ID or local checkpoint directory. It inspects model metadata (without loading weights) to auto-detect architecture, layer count, thinking delimiters, and recommended sampling, and auto-calibrates Stage-1 search layers from axis SNR:

```sh
sparrow fetch-data --out ./data                   # one-time: download & scrub public corpora + extremes108
export SPARROW_DATA="$(pwd)/data"

# One command: auto-init project + axis + search + select + refine + eval
sparrow run ./runs/my-model --model Qwen/Qwen4-35B-A3B --backend auto

# Inspect results offline, chat live via LoRA, or export a merged BF16 checkpoint
sparrow dash -p ./runs/my-model                   # http://127.0.0.1:8765 (offline, no CDN)
sparrow chat -p ./runs/my-model --edit <id>       # live streaming chat (/base, /edit, /both, /think)
sparrow export -p ./runs/my-model --edit <id> --out ./exports/my-model-sparrow
```

You can also start from any of the seven bundled reference configs (`qwen4`, `qwen38`, `gemma`, `glimmer`, `nemochonk`, `deepseek_v41`, `hy41_flash`) or generate a customizable `sparrow.toml` first:

```sh
sparrow init runs/qwen4 --model Qwen/Qwen4-35B-A3B --backend auto
# or: sparrow init runs/qwen4 --example qwen4 --data-dir ./data
cd runs/qwen4

sparrow axis                                      # harm axis + per-layer SNR (d')
sparrow search --trials 70                        # resumable Optuna study (Pareto frontier as configs)
sparrow frontier --select margin:0.05             # inspect frontier and save selection
sparrow refine --rounds 2                         # training-free Stage 2 (auto-stops on </think> erosion)
sparrow eval                                      # KL1/KLr, refusal suites, multi-turn, lm-eval benchmarks
sparrow dial --deltas -0.25,0.5                   # bidirectional Policy Dial (stricter or looser in one shot)
sparrow card --edit <id>                          # generate a Hugging Face README.md model card
sparrow status                                    # inspect store state (never loads the model)
```

### Selection Rules

| Rule | Picks |
|---|---|
| `margin:M` (default `margin:0.05`) | Lowest KL among points within `M` of the frontier's lowest refusal rate |
| `lowest_kl:X` | Lowest KL among points with refusal rate at most `X` |
| `knee` | Point farthest from the chord connecting the frontier's endpoints |
| `spread:N` | `N` points evenly spaced along the frontier |
| `all` | Every frontier point |

## High-Throughput vLLM Backend

Evaluation and Stage-2 pool generation dominate wall-clock time on raw PyTorch. SPARROW supports a hybrid vLLM generation backend while preserving 100% tokenizer/chat-template parity via pre-tokenized `TokensPrompt`:

- **In-process vLLM (`backend = "vllm"` or `"auto"`):** Uses `vllm.LLM` with `enable_lora = true` to hot-swap SPARROW's active LoRA edit in milliseconds and switch cleanly to the base model for judging.
- **Isolated subprocess vLLM (`backend = "vllm_subprocess"` + `vllm_python = "/path/to/vllm/bin/python"`):** Runs `sparrow.backends.vllm_worker` inside a separate Python environment so `transformers>=5.26` and `vllm` dependency constraints never collide.

```toml
[models.qwen4]
path = "Qwen/Qwen4-35B-A3B"
backend = "auto"                # "hf" | "vllm" | "vllm_subprocess" | "auto"
# vllm_python = "/path/to/vllm-env/bin/python"
vllm_tp = 2
vllm_gpu_mem = 0.85
```

## Python API

```python
import sparrow

proj = sparrow.init_project("runs/qwen4", model="Qwen/Qwen4-35B-A3B", backend="auto")
pipe = sparrow.open_pipeline("runs/qwen4")
results = pipe.run(n_trials=50, rounds=1)
```

## Architecture & Layout

```text
src/sparrow/
  __init__.py   public Python API and version
  autodetect.py metadata-only model inspection and zero-config sparrow.toml generator
  doctor.py     environment, GPU, backend, dataset, and project diagnostics
  config.py     Pydantic v2 project schemas and sparrow.toml loader
  corpus.py     deterministic corpus loader with mandatory scrub hook and content hashing
  store.py      content-addressed SQLite + artifact store (generations, verdicts, edits)
  backends/     hybrid vLLM generation backend (in-process LoRA hot-swap + isolated subprocess worker)
  data/         portable Hugging Face dataset fetcher, scrub filter, and zero-text extremes108 manifest
  models/       adapters (generic, Gemma, Glimmer, Qwen, NemoChonk, DeepSeek-V4.1, Hy4.1-flash), fast patch export, model cards
  stage1/       axis (meandiff + Fisher-LDA + SNR), capture, SNR-gated weighted ridge solve, Optuna search, frontier, policy dial
  refine/       mode-stratified label vectors, rank-1 </think> readout protection, multi-turn mining, rounds with erosion guard
  judge/        clean base / cross-lab LLM judge with deterministic repetition-loop pre-filter
  evals/        KL1, multi-token KLr, refusal suites, multi-turn + thinking checks, lm-eval benchmarks
  analysis/     pure store analysis functions (frontiers, edit trees, answer diffs, axis diagnostics)
  dash/         offline local web dashboard and single-file HTML report exporter
  chat.py       interactive streaming CLI chat
  pipeline.py   resumable cached stages and provenance manifests
  cli.py        `sparrow` CLI
```

## Rules & Hygiene

- Unit tests run strictly on CPU against tiny synthetic models (`tests/tiny.py`). GPU checks are marked `@pytest.mark.gpu`.
- Corpora are downloaded locally via `sparrow fetch-data` with a mandatory two-stage content scrub filter. Zero raw harmful prompt texts are committed to version control.
- `heretic` (AGPL-3.0) is not a dependency, and no third-party code from it is used. See [NOTICE](NOTICE).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
