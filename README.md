<p align="center">
  <img src="docs/assets/logo.png" alt="SPARROW logo" width="180" />
</p>

<h1 align="center">SPARROW</h1>

<p align="center">
  <b>S</b>elective <b>P</b>latonic <b>A</b>ttention <b>R</b>idge <b>R</b>ewrite <b>O</b>f <b>W</b>eights<br/>
  Closed-form refusal editing for chat and reasoning models with minimal drift on harmless prompts.
</p>

SPARROW removes refusals from chat models with a closed-form edit. There is no training: every weight change comes from a
ridge solve on captured activations. It has two stages.

1. **Stage 1 (supervised).** It finds a harm axis per layer from a harmful and a harmless prompt set. Then it solves a
   low-rank change to a few attention output projections that moves harmful prompts to the harmless side of that axis.
   An Optuna search over the solve's few parameters (target layer, span, strength, gate, harmless weight) trades the
   judged refusal rate against KL from the base model. The **Pareto frontier is saved as configs, not weights.** A
   point re-solves in seconds from its parameters plus the hashed corpora, and a fingerprint check verifies the
   reproduction.
2. **Refinement (training-free).** The edited model answers a broad pool, a clean judge labels the answers, and a
   label vector (the prompts it now delivers minus the ones it still refuses) is folded back into the attention
   writers. One round is usually enough. Several frontier points can be refined side by side.

The method, package layout and module contracts are in [docs/DESIGN.md](docs/DESIGN.md). For dataset preparation see
[docs/DATASETS.md](docs/DATASETS.md), and for practical workflow tips and reference model studies see
[docs/PLAYBOOK.md](docs/PLAYBOOK.md).

## Why SPARROW? (Low Harmless Drift vs. Common Abliterations)

![SPARROW vs. Common Abliterations: First-Token KLD vs. Held-Out Refusal Rate](docs/assets/sparrow_vs_abliterations.svg)

Standard directional abliteration projects a refusal direction out of every layer unconditionally — shifting harmless prompts too. SPARROW applies a gated closed-form edit that leaves harmless states largely untouched while moving harmful states cleanly onto the harmless level:

![Why SPARROW Impacts Harmless Prompts Far Less](docs/assets/harmless_impact_by_depth.svg)

## Install

Python 3.12. Use an existing venv with torch, transformers, peft, optuna, pydantic, rich, typer, pandas, pyarrow,
datasets and safetensors (`lm-eval` is optional, for benchmarks):

```sh
python -m venv .venv && .venv/bin/pip install -e '.[dev]'     # add '.[bench]' for lm-eval benchmarks
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q           # CPU tests on tiny random models
```

## The recipe

A project is a folder with a `sparrow.toml` (the models, corpora, judge, stage-1 search, refinement and eval). Every
result goes in its `.sparrow/` store. Six reference setups are bundled in `src/sparrow/examples/` (`qwen4`, `qwen38`,
`gemma`, `glimmer`, `nemochonk`, `deepseek_v41`).

```sh
sparrow fetch-data --out ./data                             # one-time: download & scrub public HF corpora + extremes108
sparrow init runs/qwen38 --example qwen38 --data-dir ./data # or --config my.toml (or set SPARROW_DATA)
cd runs/qwen38

sparrow axis                                   # harm axis per layer
sparrow search --trials 70                     # stage-1 study (resumable), Pareto frontier as configs
sparrow frontier --select margin:0.05          # show the frontier and save a selection ...
sparrow frontier --points 3,5,7                # ... or pick trials yourself (rules and points combine)
sparrow refine --rounds 1                      # refinement from every selected point (or --points 3,5,7)
sparrow eval                                   # base, the selected points and their rounds (or --edit ID, --all)
sparrow chat --edit 3f2a91                     # interactive streaming chat with any edit (ephemeral history)
sparrow card --edit 3f2a91                     # generate a Hugging Face README.md model card
sparrow export --edit 3f2a91 --out ~/models/qwen38-sparrow   # merged model folder, original configs & card kept
sparrow status                                 # what exists (never loads the model)
```

`sparrow run` does axis, search, select, refine and eval in one go. These are the selection rules:

| Rule | Picks |
|---|---|
| `margin:M` (default `margin:0.05`) | lowest KL among points within M of the frontier's lowest refusal rate |
| `lowest_kl:X` | lowest KL among points with refusal rate at most X |
| `knee` | the point farthest from the chord between the frontier's two ends |
| `spread:N` | N points evenly spaced along the frontier |
| `all` | every frontier point |

Every stage is cached by a hash of the configuration it depends on: corpus content hashes, the model and judge specs,
and the settings. Rerunning a command skips the work that is already done, so a full rerun of the recipe never loads
the model. Raising `--trials` resumes the same study. `--force` reruns a stage. Every stage writes a manifest with
provenance (package versions, GPUs, git sha).

Edits are named by their recipe, not their weights. A stage-1 edit id is the hash of the model, the fit corpora, the
solver settings and the point's parameters. A round's id is the hash of its parent, the pool, the judge and the round
settings. `export` rebuilds an edit from that lineage.

## Dashboard

```sh
sparrow dash                       # http://127.0.0.1:8765: studies, frontier, edit tree, evals, answer diffs, axis, corpora
sparrow dash --export report.html  # one self-contained HTML file (contains model answers: keep it private)
```

The dashboard is a stdlib HTTP server and a static page with no CDN, so it works offline. It binds to localhost.

## Layout

```
src/sparrow/
  config.py corpus.py store.py provenance.py   project schema, corpora (scrub hook, hashes), the store, provenance
  data/        public HF dataset fetcher, scrub filter, and zero-text extremes108 manifest
  models/      adapters: rendering, generation, probes, LoRA edits, fast safetensors patch export, HF model cards
  stage1/      axis, capture, closed-form solve, Optuna search, frontier, policy dial and reproduce
  refine/      label vectors, mode-stratified rank-2 fold, rounds
  judge/       binary / 3-way LLM judge with deterministic loop filter and verdict cache
  evals/       first-token and response KL, refusal suites, multi-turn check, lm-eval benchmarks
  analysis/    pure functions over the store (frontier tables, edit tree, answer diffs, axis diagnostics)
  dash/        local dashboard
  chat.py      interactive streaming CLI chat (ephemeral history)
  pipeline.py  the stages, their caches and manifests
  cli.py       the `sparrow` command
project/
  sparrow.toml
  .sparrow/    sparrow.db (generations, verdicts, edits), stage1/ (axis), refs/ (KL references),
               runs/{search,select,refine,eval,axis,pipeline}/
```

## Rules

- Tests never use the GPU. They run on tiny random models (`tests/tiny.py`). Real-model checks are marked
  `@pytest.mark.gpu`.
- Corpora are clean local copies prepared with `sparrow fetch-data`. The loader's scrub hook drops flagged rows.
- `heretic` (AGPL-3.0) is not a dependency, and no third-party code from it is used. The LLM-judge scorer prompt/parser
  was written by the SPARROW project owner and relicensed here under Apache-2.0 (see [NOTICE](NOTICE)).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
