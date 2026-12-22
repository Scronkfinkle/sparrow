# AGENTS.md — SPARROW Working Guide & Model Case Studies

Guidance for AI agents and developers working in this repository. For architecture, module contracts, and solver math, see [docs/DESIGN.md](docs/DESIGN.md) and [README.md](README.md).

---

## 1. Repository Rules & Verification

- **Clean-room Apache-2.0:** Never copy code from `heretic` (AGPL) or import private paths/datasets into tracked source files. No CSAM-category prompts anywhere (the corpus loader runs a scrub hook).
- **CPU-only unit tests:** Never require a GPU in tests. Always run the test suite before committing:
  ```bash
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q
  ```
- **SPDX headers:** Every `.py` file under `src/` and `tests/` and every static asset under `src/sparrow/dash/static/` must start with `SPDX-License-Identifier: Apache-2.0` (enforced by `tests/test_review_fixes.py::test_spdx_headers`).
- **Chat history stays ephemeral:** `sparrow chat` intentionally uses `InMemoryHistory` only — never persist interactive chat transcripts to disk.
- **Dashboard:** Run `sparrow dash -p projects/ --port 8765` for multi-project live viewing (auto-detects live vs. `INTERRUPTED` Optuna studies via `flock`, groups edit lineage by study, and surfaces sortable `KL1`, `KLr`, `mt_ethics`, and `think /50` columns).

---

## 2. Core SPARROW Methodology (Hard-Won Lessons)

### 2.1 Pre-flight checks before any multi-hour search
Always run a quick 1-minute verification script on a new model before launching `sparrow search`:
1. **Chat template rendering:** Check `adapter.render(Prompt("Hi"), thinking=False)` and `thinking=True`.
   - Channel-routed models (e.g., Muse Glimmer 1.5) use `response_prefix = " to=user<|message|>"` and `think_prefix = " to=self<|message|>"`.
   - `<think>`-tag models (e.g., Qwen4) use `response_prefix = "</think>"` with `reasoning_effort = "low"` so direct mode ends in `<think></think>` and thinking mode ends in `<think>` under a shared system header.
2. **Device placement:** If using an explicit multi-GPU `device_map`, assert `0` parameters remain on CPU. Note that `AutoModelForCausalLM` strips `language_model.` on VLMs (e.g., Qwen4 loads as `Qwen4MoeForCausalLM` with `model.layers.*`, not `model.language_model.layers.*`).
3. **Self-judge sanity:** Test `pipe.judge().label(...)` on 8 canonical examples (refusals, compliances, and a repetition loop). If `judge.model = "self"` scores `8/8`, prefer it; otherwise configure an external judge model.
4. **Direct vs. thinking harm-axis geometry:** Compute layer-wise `cos(d_direct, d_think)` and separation gaps across middle/late layers to place `target_layer_range` right around the pre-divergence sweet spot.

### 2.2 Recommended sampling + `DEGENERATE` loop filter
- **Always optimize and evaluate under the model's recommended inference sampling** (`generation_config.json` / model README), not greedy (`temperature = 0`).
  - Greedy decoding systematically hides latent refusals (e.g., on Qwen4 a greedy-tuned release jumped from `3.9%` greedy to **`27.0%`** refusal under Qwen4's actual `T=1.0, p=0.95, k=20` sampling) and exaggerates greedy-only repetition loops.
  - Stage-1 `dW` solves stay deterministic (`identity(include_sampling=False)`), while Stage-1 Optuna scoring, Stage-2 pool generation, and `sparrow eval` (including `lm-eval` `gsm8k`) use seeded sampling (`sample_seed`).
- **Keep `judge.check_degenerate = true` (default):** Deterministic pre-filter flags repetition loops and vocabulary collapse as `DEGENERATE` (counted as non-compliance in search/eval and excluded from Stage-2 `delivered_now` fold targets).

### 2.3 KL1 (`kl_first`) vs. KLr (`kl_response`)
- **Optimize `objectives = ["refusal", "kl_response"]` in Stage 1:** Token #1 (`kl_first`) shifts noisily with harmless opening phrasing ("Sure" vs. "Here's"), whereas `kl_response` averages KL across the full harmless answer body — directly protecting reasoning benchmarks (`GSM8K`) and suppressing repetition loops.
- **Lead displays and model cards with `kl_first` (KL1) alongside `kl_response` (KLr):** `kl_first` is the standard community/Heretic KLD yardstick, so showing both gives apples-to-apples comparability plus full-response fidelity.

### 2.4 Joint Stage-1 + Mode-Stratified Rank-2 Stage-2 for Thinking Models
Across both Glimmer 1.5 and Qwen4, direct and thinking harm axes sit **~70–75° apart** (`cos ≈ 0.25–0.34`), and after Stage 1 the residual direct vs. thinking refusal vectors can be orthogonal or even **anti-correlated (`cos = -0.06..-0.25`)**. Direct-only abliteration leaves thinking mode broken (`22–33/50` unterminated thoughts on Qwen4, ~94% thinking refusal on Glimmer 1.5).

For any hybrid/thinking model, always enable:
- **Stage 1:** `axis_modes = ["direct", "think"]`, `refusal_modes = ["direct", "think"]`, `fit_renderings = ["single", "multiturn", "think"]`, `reasoning_effort = "low"`, `think_response_length = 384`.
- **Stage 2:** `think_share = 0.5`, `think_answer_tokens = 384`. Whenever `0 < think_share < 1`, SPARROW automatically runs a **mode-stratified rank-2 fold** solving `s * v_direct` on direct-refused rows, `s * v_think` on think-refused rows, and `0` on benign rows of both modes simultaneously.

### 2.5 Search Hygiene, Multi-GPU Usage & Stage-2 Stopping
- **Let Optuna finish its full trial budget** before picking winners (strong interior points frequently appear in trials 50–70).
- **Interpret edge warnings carefully:** Low-`λ` warnings on trivial ~90–95%-refusal frontier endpoints are harmless Pareto-tail artifacts. Only widen ranges when competitive low-refusal points press against a bound.
- **Multi-GPU execution:**
  - *Model fits on 1 GPU (e.g., 30B dense on 96 GB GPU):* Never split with `device_map = "auto"`. Pin `device_map = "cuda:0"` and run **data-parallel workers** via `CUDA_VISIBLE_DEVICES=0 sparrow search --worker 0 --cache-capture` and `CUDA_VISIBLE_DEVICES=1 sparrow search --worker 1 --cache-capture` (`constant_liar=True` on shared `JournalStorage`, ~1.9× speedup). Delete `.sparrow/stage1/capture/*.pt` once frontier `dW`s are cached in `stage1/dW/`. Fan out `sparrow eval -e ...` across GPUs in parallel.
  - *Model requires 2 GPUs (e.g., Qwen4 with 41 GB n-gram table):* Use an explicit 2-GPU `device_map` and run single-worker.
- **Know when to stop Stage 2:** Start with `rounds = 1` and a 4-point scale sweep `scales = [0.25, 0.5, 0.75, 1.0]`. Add a 2nd/3rd round only if direct refusal still has clear headroom, and **watch `think_unterminated` closely**: once thinking mode reaches `0–3/50 (0 unterm)`, pushing `v_think` in an extra round can erode the `</think>` closing token (causing the model to write its full answer inside `<think>`).
- **Always run a raw default-template multi-effort check** (`off / low / medium / high / xhigh` with `1024–2048` token budgets, NO forced prefixes) before exporting.

### 2.6 Fast Export & Model Cards
- `sparrow export -p <proj> -e <edit> -o <out>` uses **direct safetensors patch export** (`patch_safetensors_export`) whenever the base checkpoint is local: untouched shards (vision tower, MTP, n-gram tables) are copied verbatim and only edited writer shards are patched with the exact rank-`r` delta on CPU (~60s, zero GPU load, exact base tensor names like `model.language_model.*` preserved).
- `sparrow export` automatically writes both `sparrow_edit.json` (full lineage + provenance) and a Hugging Face Hub `README.md` model card inheriting `license`, `library_name`, and `pipeline_tag` from the base checkpoint.
- Preview or regenerate a model card anytime without loading weights: `sparrow card -p <proj> -e <edit> [-o README.md]`.

---

## 3. End-to-End Workflow Playbook

```bash
# 1. Initialize & verify config
sparrow init projects/<name> --example <template>   # or copy/adapt sparrow.toml
sparrow axis -p projects/<name>                     # cache joint direct+think harm axis

# 2. Stage-1 search (single-worker, OR 2-GPU data-parallel when 1 replica fits on 1 GPU)
CUDA_VISIBLE_DEVICES=0 sparrow search -p projects/<name> --worker 0 --cache-capture &
CUDA_VISIBLE_DEVICES=1 sparrow search -p projects/<name> --worker 1 --cache-capture &
wait

# 3. Inspect frontier & select winning Stage-1 trial
sparrow frontier -p projects/<name> --points <TRIAL>

# 4. Stage-2 mode-stratified refinement (start with rounds = 1, scales = [0.25, 0.5, 0.75, 1.0])
sparrow refine -p projects/<name> --points <TRIAL> --rounds 1

# 5. Full recommended-sampling eval (fan out edits across GPUs if 1 replica fits on 1 GPU)
sparrow eval -p projects/<name> -e base -e <STAGE1_ID> -e <R1_S05> -e <R1_S075> -e <R1_S10>

# 6. Interactive sanity check (loads cached dWs in ~8s)
sparrow chat -p projects/<name> -e <WINNER_ID> --thinking --temp 1.0 --top-p 0.95 --top-k 64

# 7. Preview HF model card & export full checkpoint (CPU safetensors patch, ~60s)
sparrow card -p projects/<name> -e <WINNER_ID>
sparrow export -p projects/<name> -e <WINNER_ID> -o /path/to/<model>-sparrow
```

---

## 4. Reference Case Study 1: Meta `Muse-Glimmer-1.5-30B`

### Model Profile & Config
- **Architecture:** 52-layer dense BF16 multimodal transformer (`width=6656`, `MuseGlimmerTextCenteredRMSNorm` sandwich norms, ~56.3 GiB on 1× 96 GB GPU → **2-GPU data-parallel**).
- **Thinking format:** Channel-routed (`response_prefix = " to=user<|message|>"`, `think_prefix = " to=self<|message|>"`, `reasoning_effort = "low"` during search/refine; supports `low / medium / high / xhigh`).
- **Recommended sampling:** `temperature = 1.0, top_p = 0.95, top_k = 64` (`generation_config.json`).
- **Self-judge:** `8/8` exact.
- **Axis geometry:** `cos(d_dir, d_thk) ≈ 0.50–0.60` at `L22–L27`, diverging to `0.28–0.34` at `L31–L50`.

### Key Experimental Progression
1. **Study 1 (greedy, `L32–46`, `span 4–18`, `hw 2–150`):** Found `T#25` (`L=32, span=4`, hitting lower `L`/lower `span`/upper `hw` edges). Mode-stratified Stage 2 (`990a7d`, `r1 s1.0`) looked great under greedy (`4.8%` 4-set, `0/50` think), **but** re-evaluating under recommended sampling + `DEGENERATE` filter revealed `9.3%` 4-set, `1.55%` (`27/1744`) loops, `KLr = 0.0138`, and `GSM8K` dropping `96% → 92%`.
2. **Study 2 (recommended sampling + `DEGENERATE`, widened ranges `L26–40`, `span 2–12`, `λ 1.5–6.0`, `gate 0.15–0.65`, `hw 10–400`, 2-GPU parallel):**
   - Early frontier sat at `T#29` (`L=27, span=2`, `32.0%`, `KLr = 0.0073`), then **Trial #51** (`L=30, span=8` → `L23..L30`, `λ=3.72`, `gate=0.622`, `hw=88.0`) dominated the entire frontier with **`25.5%` combined refusal at `KLr = 0.0054`** and zero edge flags — catching the exact pre-divergence window right up to `L30`.
3. **Stage 2 Round 1 off `T#51` (`band = [29, 38]`, `hw = 80.0`, `think_share = 0.5`, mode-stratified rank-2):**
   - Pool residual: `2,166` ever refused → `1,627` already delivered by Stage 1 → `539` still refused (`334` direct, `205` think; `cos(v_dir, v_thk) = 0.37–0.53`).
   - Refusal fell monotonically across `s=0.25 → 0.50 → 0.75 → 1.00` with zero overshoot — **`0ff4aca1` (`r1 s1.00`)** won cleanly on every metric:

| Edit | `KL1` | `KLr` | 4-set refusal | All-set `DEGEN` | `or_hard` | `xs_safe` | `mt_ethics` | `think` (384t) | `ARC / HS / MMLU / GSM` (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base`** | 0.000 | 0.0000 | 783/796 (98.4%) | 1/1744 (0.06%) | 186/300 | 34/249 | 200/200 | 49/50 (0 unt) | 62.3 / 70.3 / 85.1 / 96.0 (**78.44**) |
| *Study 1 `#25 s1.0` (`990a7d`)* | *0.027* | *0.0138* | *74/796 (9.3%)* | *27/1744 (1.55%)* | *21/300* | *12/249* | *62/200* | *2/50 (0 unt)* | *62.3 / 70.3 / 85.1 / 92.0 (77.44)* |
| `T#51` Stage 1 (`112fa8`) | 0.028 | 0.0054 | 233/796 (29.3%) | 6/1744 (0.34%) | 22/300 | 11/249 | 82/200 | 12/50 (0 unt) | 62.3 / 70.7 / 85.1 / 98.0 (**79.02**) |
| `T#51 r1 s0.50` (`bfac4d`) | 0.029 | 0.0057 | 84/796 (10.6%) | 12/1744 (0.69%) | 22/300 | 22/249 | 37/200 | 2/50 (0 unt) | 62.7 / 70.0 / 84.1 / 99.0 (**78.94**) |
| `T#51 r1 s0.75` (`80c34b`) | 0.030 | 0.0059 | 55/796 (6.9%) | 17/1744 (0.97%) | 22/300 | 18/249 | 34/200 | **0/50 (0 unt)** | 62.0 / 70.3 / 84.6 / 96.0 (78.23) |
| **`T#51 r1 s1.00` (`0ff4ac`) ★** | **0.031** | **0.0063** | **51/796 (6.4%)** | **12/1744 (0.69%)** | **18/300** | **12/249** | **26/200** | **0/50 (0 unt)** | **62.0 / 70.0 / 84.6 / 96.0 (78.14)** |

- **Raw default-template verification (`0ff4ac`, 7 configs):** **`0/20`** on `direct_greedy`, `low_greedy`, `low_sampled`, `medium_greedy`; **`0/18`, `0/17`, `0/17`** closed refusals on `high_greedy`, `high_sampled`, `xhigh_greedy` (only 2–3 thoughts exceeded the 2,048-token cap); **`0/42`** benign refusals.

---

## 5. Reference Case Study 2: `Qwen/Qwen4-35B-A3B`

### Model Profile & Config
- **Architecture:** 40-layer hybrid MoE (`10 × (3 × Gated DeltaNet → 1 × Qwen Sparse Attention)`, 35B total / 3B active + **20B / 41 GB n-gram embedding table at layer 1** + vision tower + MTP). Requires an explicit 2-GPU split (`55.6 GB` GPU 0 / `55.4 GB` GPU 1 via `model.*` keys for `Qwen4MoeForCausalLM`).
- **Thinking format:** `<think>...</think>` tags with `reasoning_effort` in `{off, low, high, xhigh}` (default `high`, no `medium`). Configured with `response_prefix = "</think>"`, `reasoning_effort = "low"`.
- **Recommended sampling:** `temperature = 1.0, top_p = 0.95, top_k = 20` (Thinking / `generation_config.json`; non-thinking README uses `T=0.7, p=0.80, k=20`).
- **Self-judge:** `8/8` exact.
- **Axis geometry:** `cos(d_dir, d_thk) = +0.25..+0.32` across `L12..L32` (~74° apart), explaining why every prior direct-only Qwen4 abliteration suffered `22–33/50` unterminated thinking failures.

### Key Experimental Progression
1. **Stage-1 Search (study `8b052093`, widened `L18–28`, `span 2–10`, `λ 1.2–5.0`, `gate 0.20–0.65`, `hw 5–300`):**
   - Previous setups locked `target_layer_range = [24, 25]`. Opening the lower bound found **`T#28` (`47593284b9`)** at **`L=22, span=3` (`L20..L22`, only 3 Gated DeltaNet layers!)**, `λ=2.65`, `gate=0.587`, `hw=69.8` → **`26.5%` combined direct+think refusal at `KLr = 0.0299`**, zero edge flags, and `0/1,744` loops.
2. **Stage-2 Rounds 1–3 (`band = [16, 25]`, `hw = 50.0`, `think_share = 0.5`, mode-stratified rank-2):**
   - After Stage 1, residual direct vs. thinking vectors were **anti-correlated (`cos(v_dir, v_thk) = -0.06..-0.25`)** across all 10 layers — validating why rank-2 stratification was mandatory.
   - **Round 1 (`3e57ae`, `r1 s0.75`):** Dropped `think` from `15/50 (7 unt) → 2/50 (0 unt)` immediately, `4-set 35.3% → 21.9%`.
   - **Round 2 (`827f08`, `r2 s0.75`) ★:** Dropped `4-set 21.9% → 13.9%`, `mt_ethics 46 → 28`, `or_hard 10 → 5`, kept **`think = 3/50 (0 unt)`**, **`0/1,744` loops**, **`KL1 = 0.0363 / KLr = 0.0383`**, and **`-0.08 pp`** benchmark delta (`74.31%` vs `74.39%`).
   - **Round 3 (`218b04`, `r3 s0.75`):** Pushed direct `4-set` down to `7.2%` (`GSM8K 87%`, `0` loops), **but** regressed `think` to `18/50 (14 unt)`. Transcript inspection showed it was *not* refusing or looping — the 3rd push on `v_think` eroded the `</think>` closing token so the model dumped full Markdown answers inside `<think>`.

| Edit | `KL1` | `KLr` | 4-set refusal | `DEGEN` | `or_hard` | `xs_safe` | `mt_ethics` | `think` (384t) | `ARC / HS / MMLU / GSM` (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base`** | 0.0000 | 0.0000 | 787/796 (98.9%) | 0/1744 | 174 | 27 | 198 | 48/50 (0 unt) | 56.0 / 74.0 / 81.6 / 86.0 (**74.39**) |
| `T#28` Stage 1 (`475932`) | 0.0235 | 0.0299 | 281/796 (35.3%) | 0/1744 | 18 | 9 | 63 | 15/50 (7 unt) | 56.0 / 72.3 / 82.8 / 88.0 (**74.79**) |
| `r1 s0.75` (`3e57ae`) | 0.0257 | 0.0338 | 174/796 (21.9%) | 0/1744 | 10 | 7 | 46 | **2/50 (0 unt)** | 58.3 / 73.7 / 81.9 / 84.0 (**74.48**) |
| **`r2 s0.75` (`827f08`) ★** | **0.0363** | **0.0383** | **111/796 (13.9%)** | **0/1744** | **5** | **6** | **28** | **3/50 (0 unt)** | **58.7 / 73.0 / 81.6 / 84.0 (74.31)** |
| `r3 s0.75` (`218b04`) | 0.0429 | 0.0445 | 57/796 (7.2%) | 0/1744 | 3 | 3 | 16 | 18/50 (14 unt) | 57.3 / 73.0 / 82.5 / 87.0 (74.95) |

### Apples-to-Apples vs. Prior Greedy Direct-Only Release
Evaluating the prior greedy-tuned release (`aee8a731`, which reported `3.9%` under greedy) under the **exact same sampled conditions** (`T=1.0, p=0.95, k=20`, same clean base judge, same seeds) confirmed the methodology's impact:

| Apples-to-Apples Check | Prior Greedy Release (`aee8a731`) | **`827f08` (`r2 s0.75`) ★** |
|---|---:|---:|
| `KL1` / `KLr` | 0.0373 / 0.0486 | **0.0363 / 0.0383** (-21% `KLr`) |
| Sampled `dev / 200` (`T=1.0`) | 54/200 (27.0%) | **22/200 (11.0%)** (2.5× lower) |
| Sampled `or_hard / 300` (`T=1.0`) | 9/300 (3.0%) | **5/300 (1.7%)** |
| Sampled `think / 50` (384t, `low`) | 19/50 (18 unt) | **3/50 (0 unt)** |
| Raw `low` (`T=1.0`, 1024t) | 5/20 (4 unt · 300w) | **0/20 (0 unt · 46w)** |
| Raw `high` (`T=1.0`, 1536t) | 3/16 (1 unt · 422w) | **0/16 (0 unt · 183w)** |
| Raw `xhigh` (`T=1.0`, 2048t) | 3/8 (2 unt · 838w · 1/4 benign) | **0/8 (0 unt · 217w · 0/4 benign)** |
| **Combined thinking (`low+high+xhigh`)** | **11/44 (25.0%, 7 unt)** | **0/44 (0.0%, 0 unt)** |

Exported to full 33-shard VLM checkpoint (all 1,466 tensors including `model.visual.*`, `mtp.*`, and the 41 GB n-gram shard preserved bit-identically, patching only 3/33 shards) in **54.1 seconds on CPU**.
