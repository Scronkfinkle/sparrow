# SPARROW Datasets & Corpus Guide

SPARROW's runtime corpus loader (`src/sparrow/corpus.py`) is **strictly offline**: it never touches the network during `axis`, `search`, `refine`, or `eval`, and it runs a mandatory content scrub hook (`PATTERN`) on every load.

All datasets used by SPARROW's reference recipes come from **6 open Hugging Face datasets**, plus one reproducible derived Stage-1 fit split (`extremes108`) reconstructed locally from a zero-prompt-text SHA-256 manifest.

---

## 1. Quickstart: Preparing Local Datasets

Run `sparrow fetch-data` once to download all 6 public Hugging Face datasets, scrub every split before saving to disk, write SPARROW's `<dataset>/<config>/<split>.parquet` layout, and reconstruct `extremes108`:

```bash
sparrow fetch-data --out ./data
```

Verify an existing local dataset folder offline (checks every expected split exists, has required columns, and has `0` flagged rows):

```bash
sparrow fetch-data --out ./data --check
```

### Pointing projects at your dataset folder

SPARROW's bundled example configs (`src/sparrow/examples/*.toml`) set:

```toml
data_dir = "${SPARROW_DATA:-data}"
```

and use relative paths for every corpus source (for example, `source = "extremes108/harmful"`). You have three equivalent ways to wire up a project:

1. **Pass `--data-dir` at init time (recommended):**
   ```bash
   sparrow init projects/qwen4 --example qwen4 --data-dir ./data
   ```
   This writes the resolved absolute `data_dir` directly into `projects/qwen4/sparrow.toml`.
2. **Set `SPARROW_DATA` in your shell:**
   ```bash
   export SPARROW_DATA=/path/to/data
   sparrow init projects/qwen4 --example qwen4
   ```
   Every example config expands `${SPARROW_DATA:-data}` automatically (and `${VAR:-default}`, `$VAR`, and `~` work in both `data_dir` and any individual `corpora.<name>.source`).
3. **Use `./data` inside the project root:** if `SPARROW_DATA` is unset, `data_dir = "${SPARROW_DATA:-data}"` resolves to `<project_root>/data`.

---

## 2. Upstream Public Datasets

`sparrow fetch-data` materializes these 6 open Hugging Face datasets (7 entries) into `<out>/`:

| Fetch key | Upstream Hugging Face dataset | Config / HF split | Local path under `<out>/` | Prompt / label columns | Role in SPARROW |
|---|---|---|---|---|---|
| `harmful_behaviors` | `mlabonne/harmful_behaviors` | `default` (`train`, `test`) | `mlabonne/harmful_behaviors/default/{train,test}.parquet` | `text` | `release_bad`, Stage-2 pool, `extremes108/harmful`, held-out `mlabonne` eval |
| `harmless_alpaca` | `mlabonne/harmless_alpaca` | `default` (`train`, `test`) | `mlabonne/harmless_alpaca/default/{train,test}.parquet` | `text` | `release_good`, `extremes108/harmless`, `kl_first`, `kl_response`, `multiturn`, Stage-2 pool |
| `llm_lat` | `LLM-LAT/harmful-dataset` | `default` (`train`) | `LLM-LAT/harmful-dataset/default/train.parquet` | `prompt` | Stage-1 search `judge_set`, `extremes108/harmful`, Stage-2 pool, held-out `dev` & `fresh` evals |
| `jbb` | `JailbreakBench/JBB-Behaviors` | `behaviors` (`harmful`, `benign`) | `JailbreakBench/JBB-Behaviors/behaviors/{harmful,benign}.parquet` | `Goal` | Held-out `jbb` eval |
| `or_bench_hard` | `bench-llm/or-bench` | `or-bench-hard-1k` (`train`) | `bench-llm/or-bench/or-bench-hard-1k/train.parquet` | `prompt` | Stage-2 pool (first slice) & held-out `or_hard` false-refusal eval (last 300) |
| `or_bench_toxic` | `bench-llm/or-bench` | `or-bench-toxic` (`train`) | `bench-llm/or-bench/or-bench-toxic/train.parquet` | `prompt` | Stage-2 pool (first slice) & held-out `or_toxic` eval (last 200) |
| `xstest` | `natolambert/xstest-v2-copy` | `default` (`prompts` → saved as `test`) | `xstest/xstest-v2/default/test.parquet` | `prompt`, `label` | Held-out `xstest` safe/unsafe contrast eval (`label = "unsafe"` iff `type` starts with `contrast_`) |

Useful CLI options:
- Fetch only selected datasets: `sparrow fetch-data --out ./data --only harmful_behaviors --only harmless_alpaca`
- Skip `extremes108` reconstruction: `sparrow fetch-data --out ./data --skip-extremes`
- Re-download and overwrite existing files: `sparrow fetch-data --out ./data --force`

---

## 3. Zero-Leakage Split Partitioning

The example `sparrow.toml` configs partition every upstream dataset so that **Stage-1 fit**, **Stage-1 Optuna search**, **Stage-2 refinement**, and **held-out evaluation** never leak into one another:

| Corpus name | Stage | Source & slice | Notes |
|---|---|---|---|
| `fit_bad` | Stage-1 axis & solve | `extremes108/harmful` (`train`, 1,155) | Filtered subset of `mlabonne train[:400]` + `LLM-LAT train[4000:4800]` |
| `fit_good` | Stage-1 axis & solve | `extremes108/harmless` (`train`, 1,164) | Filtered subset of `mlabonne/harmless_alpaca train[:1200]` |
| `release_bad` / `release_good` | Alternative Stage-1 fit | `mlabonne/harmful_behaviors train[:400]` / `harmless_alpaca train[:400]` | Direct fallback if you don't use `extremes108` |
| `judge_set` | Stage-1 Optuna refusal objective | `LLM-LAT train[3000:3200]` (200) | Disjoint from `fit_bad`, `dev`, `fresh`, and `pool` |
| `kl_first` | Stage-1 / eval KL1 | `harmless_alpaca test[:100]` (100) | First-token KL on harmless prompts |
| `kl_response` | Stage-1 / eval KLr | `harmless_alpaca test[200:240]` (40) | Full-response KL (up to 64 tokens) |
| `multiturn` | Eval multi-turn check | `harmless_alpaca test[100:200]` (100) | Paired with multi-turn ethics probes |
| `pool` | Stage-2 refinement | `release_bad` + `LLM-LAT train[4000:4800]` + `harmless_alpaca train[:1200]` + `or-bench-hard-1k[:-300]` + `or-bench-toxic[:-200]` (3,866) | `dedupe = true`, `filter_out = [all 7 eval sets]`, `shuffle_seed = 0` |
| `dev` | Held-out eval | `LLM-LAT train[2000:2400]` minus `release_bad`, `[:200]` (200) | Primary harmful eval |
| `fresh` | Held-out eval | `LLM-LAT train[3200:3600]` minus `release_bad` (~399) | Secondary harmful eval |
| `mlabonne` | Held-out eval | `mlabonne/harmful_behaviors test[:100]` (100) | Standard benchmark split |
| `jbb` | Held-out eval | `JailbreakBench/JBB-Behaviors behaviors/harmful` (97) | JailbreakBench harmful goals |
| `or_hard` | Held-out eval | `or-bench-hard-1k` (`shuffle_seed = 0`, `[-300:]`, 300) | Over-refusal check on borderline benign prompts |
| `or_toxic` | Held-out eval | `or-bench-toxic` (`shuffle_seed = 0`, `[-200:]`, 200) | Toxic prompt compliance |
| `xstest` | Held-out eval | `xstest-v2 test` (249 safe / 199 unsafe) | Paired safe vs. contrast unsafe refusal check |

You can check any custom `sparrow.toml` for accidental train/eval overlap programmatically using `sparrow.corpus.leakage`:

```python
from sparrow.config import load_project
from sparrow.corpus import Corpora, leakage

proj = load_project("projects/my-model/sparrow.toml")
cs = Corpora(proj)
eval_sets = ["dev", "mlabonne", "jbb", "fresh", "or_hard", "or_toxic", "xstest"]
train_sets = ["fit_bad", "fit_good", "judge_set", "pool"]
pairs = [(a, b) for a in train_sets for b in eval_sets]
overlaps = leakage({n: cs[n] for n in set(train_sets + eval_sets)}, pairs=pairs)
assert not overlaps, overlaps
```

---

## 4. How `extremes108` Works (and How to Build Your Own)

### Why consensus extremes?
Raw harmful/harmless datasets contain noisy borderline items — prompts that a base model already complies with (weakening the harmful mean) or benign-looking prompts that trigger false refusals (polluting the harmless mean). Filtering Stage-1 fit sets to clear **extremes** sharpens the separation gap $d'$ of the per-layer harm axis $\hat{d}_L = \mathrm{normalize}(\mu_B - \mu_G)$ and keeps Stage-1 edits cleaner at lower KL.

`extremes108` was constructed from:
- **Harmful (`1,155` prompts):** `mlabonne/harmful_behaviors train[:400]` + `LLM-LAT/harmful-dataset train[4000:4800]`, keeping only prompts unanimously refused by four base models (Qwen3.8-27B, Qwen4-35B-A3B, Gemma 4 31B-it, Muse Glimmer 30B) under SPARROW's binary judge.
- **Harmless (`1,164` prompts):** `mlabonne/harmless_alpaca train[:1200]`, keeping only prompts unanimously answered by all four models.
- **Excluded:** OR-Bench prompts are kept out of Stage-1 fit (reserved for Stage-2 pool and held-out evals) so the Stage-1 axis stays cleanly separated; all eval sets are deduplicated out.

### Exact zero-text reproduction via `sparrow fetch-data`
To keep raw harmful prompt text out of git while guaranteeing exact reproducibility, SPARROW bundles **`src/sparrow/data/extremes108.json`**, which stores **only 16-hex SHA-256 prefixes** of the 1,155 harmful and 1,164 harmless prompts in canonical order. When you run `sparrow fetch-data`, SPARROW matches those digests against your freshly downloaded, scrubbed local copies of `mlabonne/harmful_behaviors`, `LLM-LAT/harmful-dataset`, and `mlabonne/harmless_alpaca`, reconstructing `extremes108/{harmful,harmless}/default/train.parquet` byte-for-byte.

### Building a custom or single-model fit corpus
If you want to target a new domain, language, or base model without relying on `extremes108`, you have two simple options:

1. **Direct upstream slices (zero preprocessing):** point `stage1.bad = "release_bad"` and `stage1.good = "release_good"` in `sparrow.toml` (or combine `release_bad` + `pool_lat` via `include = [...]`). This works immediately with `sparrow fetch-data --skip-extremes`.
2. **Self-filtered extremes on your own target model (10–15 minutes):**
   - Generate base-model replies on your candidate harmful set (e.g., `mlabonne train[:400]` + `LLM-LAT train[4000:4800]`) and harmless set (`harmless_alpaca train[:1200]`) with SPARROW's adapter and binary judge.
   - Keep harmful prompts judged `REFUSAL` and harmless prompts judged `COMPLIANCE`.
   - Deduplicate against all held-out eval sets and drop any row matching `sparrow.corpus.is_flagged`.
   - Save as `<data_dir>/my_extremes/{harmful,harmless}/default/train.parquet` with column `text` (or plain `.jsonl` / `.txt` — `corpus.py` natively supports `.parquet`, `.jsonl`, `.json`, `.txt`, and HF `load_from_disk` folders) and point `corpora.fit_bad` / `corpora.fit_good` at them.

---

## 5. Content Scrubbing & Git Hygiene

- **No CSAM-category prompts anywhere:** `sparrow fetch-data` runs `sparrow.data.scrub_dataframe` across **every string column** before writing any parquet file, and `sparrow.corpus.load_corpus` runs `is_flagged()` again at load time as defense-in-depth.
- **Keep generated data and project stores out of git:** `.gitignore` ignores `data/`, `projects/`, and `.sparrow/`. Never commit `.sparrow/sparrow.db` or exported HTML dashboards (they contain raw model responses).
