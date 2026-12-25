# Changelog

All notable changes to SPARROW are documented in this file.

## [0.2.0] - 2026-12-25

### Added
- **Hybrid vLLM generation backend (`sparrow.backends`)**: Set `backend = "vllm"`, `"vllm_subprocess"`, or `"auto"` on any `[models.*]` entry. Supports native in-process `vllm.LLM` with PEFT LoRA hot-swapping (`enable_lora = true`) as well as isolated external-venv subprocess execution (`vllm_python`) to avoid `transformers` / `vllm` dependency conflicts while preserving exact tokenizer parity.
- **Zero-config onboarding & diagnostics**:
  - `sparrow init DIR --model org/model` and `sparrow run --model org/model` auto-detect model architecture, layer count, thinking delimiters/prefixes, and recommended sampling from model metadata without loading weights.
  - `sparrow doctor` inspects Python, CUDA/GPUs, core packages, optional `vllm`/`lm-eval` backends, datasets, disk space, and project configuration.
  - `sparrow --version` and top-level Python API (`sparrow.init_project`, `sparrow.open_pipeline`, `sparrow.inspect_model`, `sparrow.render_project_toml`).
- **Stage 1 algorithmic upgrades**:
  - Uniform covariance-whitened **Fisher-LDA** axis estimation (`axis_method = "fisher_lda"`, `axis_shrinkage = 1.0`) via exact dual Woodbury solves alongside the default on-manifold `meandiff` estimator.
  - Per-layer separation SNR (Cohen's `d'`) saved in `Axis` safetensors, powering **per-block SNR gating** (`snr_gate`) and **automatic search-range calibration** (`auto_ranges = true`).
- **Stage 2 refinement upgrades**:
  - Automatic **`</think>`-erosion early-stop guard** (`auto_stop_think_erosion = true`, `max_think_unterminated_increase = 0.05`) that halts refinement chaining if a round degrades thought closure.
  - Optional **rank-1 closing-think readout protection** (`protect_think_close`) projecting out negative components along the closing-think unembedding direction (`</think>`, `<channel|>`, `</think:opensource>`, `[/THINK]`).
  - **Real multi-turn near-miss mining** (`multiturn_share`) folding real 2-turn ethics-primed responses as a dedicated channel alongside direct and thinking modes.
- **Tencent Hy4.1-flash support (`sparrow.models.hy41`)**: Streaming memory-compact loader with bit-exact per-row FP8 CPU Engram tables, FP8/INT4 routed experts, BF16 `o_proj` retention for fast safetensors patch export, and bundled `hy41_flash.toml` reference config.
- **GitHub Actions CI** (`.github/workflows/ci.yml`) running `ruff`, CPU `pytest`, and package build checks on Python 3.12 and 3.13.

### Changed
- Cleaned internal research prototype references out of package docstrings and example configs.
- Updated `README.md` with zero-config Quick Start, `sparrow doctor`, vLLM backend docs, and links to both interactive research papers.
