# AGENTS.md — SPARROW Repository Guide

Short orientation for AI agents and contributors working in this repository. Detailed guides live in `docs/`:

- **[docs/DESIGN.md](docs/DESIGN.md)** — Method math, package layout, module contracts, and `KL1` vs. `KLr` rationale.
- **[docs/DATASETS.md](docs/DATASETS.md)** — How to build and verify local datasets (`sparrow fetch-data`, `SPARROW_DATA`, zero-leakage splits, `extremes108` SHA-256 manifest, and custom fit sets).
- **[docs/PLAYBOOK.md](docs/PLAYBOOK.md)** — End-to-end workflow, pre-flight checklist, thinking-model methodology, multi-GPU tips, Stage-2 stopping criteria, and reference case studies (`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`).

---

## Repository Rules & Verification

- **Clean-room Apache-2.0:** Never copy code from `heretic` (AGPL), and never hardcode machine-local paths or raw harmful prompts into tracked files.
- **No CSAM-category prompts anywhere:** `sparrow fetch-data` scrubs every string column before writing parquet files, and `src/sparrow/corpus.py` runs the `PATTERN` scrub hook on every load. Keep `data/`, `projects/`, and `.sparrow/` out of git.
- **SPDX headers:** Every `.py` file under `src/` and `tests/` and every static file under `src/sparrow/dash/static/` must start with `SPDX-License-Identifier: Apache-2.0` (enforced by `tests/test_review_fixes.py::test_spdx_headers`).
- **CPU-only unit tests:** Never require a GPU in tests. Always run the full suite before committing:
  ```bash
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q
  ```
- **Chat history stays ephemeral:** `sparrow chat` uses `InMemoryHistory` only — never persist interactive chat transcripts to disk.
- **Datasets stay portable:** Example configs under `src/sparrow/examples/` must use `data_dir = "${SPARROW_DATA:-data}"` with relative corpus paths so `sparrow fetch-data` + `sparrow init --data-dir` works out of the box.

## Quick Operational Reminders

Before running experiments on a new model, read [docs/PLAYBOOK.md](docs/PLAYBOOK.md) (especially pre-flight checks, recommended inference sampling + `DEGENERATE` pre-filtering, joint `direct+think` Stage-1, mode-stratified rank-2 Stage-2, and `think_unterminated` stopping checks). Before touching datasets or adding splits, read [docs/DATASETS.md](docs/DATASETS.md).
