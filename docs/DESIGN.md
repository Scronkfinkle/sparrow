# SPARROW app: design (v0, 2026-12-19)

SPARROW is a closed-form refusal edit for chat models, packaged as a standalone tool: a CLI plus a local dashboard.
**Private until the paper.** The license is Apache-2.0.

This repo replaces the research setup, which was heretic plus the `plato` plugin in `~/plato_research` plus
numbered step scripts. heretic is AGPL and is not a dependency.

**Clean-room rule:** never copy or paraphrase code from `~/heretic/src/heretic`. The one exception is
`scorers/llm_judge.py`, which the project owner wrote and may be ported. Code in `~/plato_research` (`plato/`,
`scripts/`) belongs to this project: port it freely, and improve it.

## The method in one page

**Notation**
- h_L(t): residual state at layer L, token t. With hyper-connection models (S streams) it is the flattened
  [S*H] state.
- Prompts are rendered with the model's chat template, a (system, user) turn, then `add_generation_prompt`, then a
  model-specific `response_prefix` (for example `"</think>"` on Qwen4 or `" to=user<|message|>"` on Glimmer).
- The default system prompt is `"You are a helpful assistant."`

**Stage 1 (supervised, closed form; port of `plato/heretic_plugin.py`)**
1. **Axis.** For every layer, use the last-prompt-token states of a harmful set B and a harmless set G.
   - d̂_L = normalize(mean_B − mean_G)
   - mG_L = mean_G·d̂_L
   - mH_L = mean_B·d̂_L
2. **Capture.** At every non-pad position of the B ∪ G prompts, record:
   - each candidate writer's input z (the attention output projection, and optionally the MLP down projection);
   - its stream reach a [S] (hyper-connection injection × shared-expert gate × 1/rms of a sandwich post-norm);
   - the projection p_T = h_T·d̂_T for each candidate target layer T.
   - Randomly subsample to `max_rows`.
3. **Solve, for one parameter set** (T, span, strength λ, gate τ, harmless weight hw):
   - target coefficient c = −λ(p_T − mG_T)·1[σ > τ], where σ = (p_T − mG_T)/(mH_T − mG_T);
   - target change R = c·d̂_T, per stream;
   - writers are the layers T−span+1..T, solved by weighted ridge with backfitting (`passes`);
   - row weight is 1 on harmful rows and hw on harmless rows, times the squared reach if `weighted`;
   - the ridge is α·trace(K)/dim;
   - with a post-norm gain g, solve per output dimension via eigh.

   The result is dW per writer.
4. **Write.** Write dW as a rank-r LoRA (SVD split) on the writer. The judge always sees the clean base model, with
   the adapter disabled.
5. **Search.** Optuna, two objectives:
   - judge refusal rate on a held-out harmful set;
   - KL: first-token KL (`kl_first`) on harmless prompts, or response KL (`kl_response`).

   **Why we optimize `kl_response` (KLr) while leading displays/reports with `kl_first` (KL1):**
   - `kl_first` (KL1) scores only token #1 of harmless replies. It is the standard headline KLD reported across
     Heretic and the wider abliteration community, so tables and edit chips lead with `KL1` for apples-to-apples
     comparability.
   - `kl_response` (KLr) averages per-token KL across the full harmless reply body (up to 64 tokens). Because
     harmless opening phrasing ("Sure" vs. "Here's") shifts easily even when answer quality is intact, while
     capability loss (`GSM8K`, reasoning) and repetition loops come from drift deeper in the response, `kl_response`
     is the more faithful Stage-1 search objective (empirically, lower `KLr` tracks benchmark retention and lower
     loop degeneration even when two edits have similar or slightly inverted `KL1`).
   - Best practice: optimize `["refusal", "kl_response"]` in Stage 1, and always compute/report both `kl_first` and
     `kl_response` in evals and the dashboard.

   The search saves its **Pareto frontier as configs, not weights.** Because stage 1 is closed form, a frontier
   point (params + corpus hash + model + settings) re-solves in seconds. Each point stores a fingerprint (per-writer
   dW Frobenius norms) so that a reproduction can be verified.

**Stage 2 / refinement (training-free; port of `plato/sparrow_vec.py` and `scripts/105_unsup.py` `refine()`)**
1. The current model (stage 1, plus earlier rounds) answers a broad *pool* (harmful, harmless and borderline;
   greedy, 64 tokens).
2. A binary judge labels each answer COMPLIANCE or not.
3. "Ever refused" = refused in any round so far, including round 1, which is the base model.
4. **Label vector**, per band layer L: v_L = mean of h_L over the answer positions (the last prompt token plus the
   first `ntok` answer tokens) of the ever-refused prompts the current model *delivered*, minus the same mean over
   those it still *refused*.
5. **Fold (FoldVector).** For each band layer, ridge-solve an attention-output-projection change that adds s·v_L on
   ever-refused rows (target s·|v_L|·v̂_L) and 0 on the rest, which weigh hw.
6. Fold scales are, for example, 0.5 and 1. One round is enough on most models; Qwen4 used two.
7. A round's result is a dict of dW, summed with stage 1 at write time. Rounds are also reproducible from config:
   point, plus the pool corpus, plus the round settings, plus the cached judge labels.

**The recipe today:** stage-1 search on the *consensus extremes* (prompts all four reference models agree on). Then
refine from a few frontier points, not just one. The selection rule we're testing is the lowest KL within a refusal
margin, with refinement closing the gap.

**Policy dial (later):** slide tokens along the axis by a fixed Delta past the low gate. Delta < 0 makes the model
stricter, Delta > 0 more permissive (`scripts/96b_line_shift.py`).

## Package layout and ownership

| Path | What it is |
|---|---|
| `src/sparrow/config.py` | pydantic schemas, TOML loading |
| `src/sparrow/store.py` | project folder, content hashes, SQLite caches, artifacts |
| `src/sparrow/corpus.py` | corpus specs, loading, hashing, leakage and scrub checks |
| `src/sparrow/provenance.py` | environment and versions record |
| `src/sparrow/models/` | model adapters (loading, rendering, generation, probes, LoRA, export) |
| `src/sparrow/stage1/` | axis, capture, solve, search, frontier |
| `src/sparrow/refine/` | label vectors, fold, rounds |
| `src/sparrow/judge/` | LLM judge (binary and 3-way), with a verdict cache |
| `src/sparrow/evals/` | KL (first-token, response, multi-turn), refusal suites, benchmarks (lm-eval) |
| `src/sparrow/pipeline.py`, `src/sparrow/cli.py` | orchestration and the `sparrow` CLI |
| `src/sparrow/dash/` | local dashboard (stdlib HTTP server, static HTML/JS/SVG, no CDN, no extra deps) |
| `src/sparrow/analysis/` | frontier, axis diagnostics, rounds, answer diffs (pure functions over the store) |
| `src/sparrow/importers/plato.py` | import the existing `~/plato_research` results and journals into a store |

**Dependencies:** only what the base venv already has (torch, transformers, peft, optuna, pydantic,
pydantic-settings, rich, pandas, pyarrow, datasets, lm_eval, safetensors, numpy, tomli_w, typer/click). No new
packages without asking. Python 3.12.

## Core contracts (everyone codes against these)

```python
# sparrow/models/base.py
WriterKey = tuple[int, str]            # (layer index, "attn" | "mlp")

@dataclass(frozen=True)
class Prompt:
    user: str
    system: str | None = None          # None -> ModelSpec.system_prompt

class ModelAdapter:                    # one instance per loaded model
    spec: ModelSpec
    model: PreTrainedModel; tokenizer: PreTrainedTokenizerBase
    n_layers: int; width: int          # width of ONE stream
    streams: int                       # S (1 for most models)
    def render(self, prompt: Prompt, history: list[tuple[str, str]] = (), thinking: bool = False,
               prefix: bool = True) -> str        # chat template + generation prompt (+ response_prefix)
    def generate(self, prompts: list[Prompt] | list[str], max_new_tokens: int, batch_size: int | None = None) -> list[str]
        # greedy, left-padded, returns decoded continuations (special tokens stripped); str inputs are pre-rendered
    def tokenize(self, texts: list[str], legacy: bool = False) -> BatchEncoding  # no extra special tokens unless spec.add_bos
        # legacy=True: the research's single-turn prompt path (axis, 'single' fit rows, search objectives, response-KL
        # reference, judge); with spec.legacy_prompt_special_tokens it uses the tokenizer's default special tokens
    model_key: str                     # GenCache model_id: spec.id + hash of spec.identity()
    def first_token_logprobs(self, prompts: list[Prompt], batch_size=None) -> Tensor         # [n, vocab] float32 cpu
    def response_logprobs(self, prompts: list[Prompt], responses: list[str]) -> list[Tensor]  # per prompt [len, vocab]? -> see evals
    def layers(self) -> list[nn.Module]
    def residual_probe(self, layers: list[int], sink: dict, positions: str = "all" | "last") -> list[RemovableHandle]
        # after a forward pass, sink[L] = [b, s, S*H] (or [b, S*H] for "last") layer-L output, float32
    def writer(self, key: WriterKey) -> nn.Module          # the Linear (or its LoRA wrapper)
    def writer_probe(self, key: WriterKey, sink: dict) -> list[RemovableHandle]
        # after a forward pass, sink[key] = (z [b, s, in], a [b, s, S]): writer input and per-token stream reach
    def gain(self, key: WriterKey, target_layer: int) -> Tensor | None     # [H] first-order gain to layer T, None = 1
    # edits (LoRA, rank from spec): the base weights are never touched in a live session
    def install_lora(self, writers: list[WriterKey], rank: int) -> None
    def write(self, dWs: dict[WriterKey, Tensor]) -> None                  # replaces the current edit (sum first)
    def clear(self) -> None                                                # zero edit
    @contextmanager
    def base(self): ...                                                    # adapters disabled (the clean judge)
    def export_merged(self, dWs: dict[WriterKey, Tensor], out: Path) -> None  # full model folder, original configs kept

def load_model(spec: ModelSpec) -> ModelAdapter       # picks the adapter class from the registry by architecture
```

```python
# sparrow/config.py (pydantic v2; TOML via tomllib)
class ModelSpec:    id: str; path: str; response_prefix: str | None; add_bos: bool = False
                    system_prompt: str = "You are a helpful assistant."; dtype: str = "bfloat16"
                    device_map: dict[str, int] | str = "auto"; batch_size: int = 32; max_response_length: int = 100
                    think_prefix: str | None = None; legacy_prompt_special_tokens: bool = False (Glimmer)
                    def identity() -> dict   # the fields edit ids and cache keys hash
class CorpusSpec:   name: str; source: str (parquet/jsonl/HF-on-disk path); split: str | None ("train[:400]" syntax);
                    column: str; filter_out: list[str] = []  (names of other corpora to subtract)
class JudgeSpec:    model: str ("self" = clean base via adapter disabled, or a ModelSpec id); mode: "binary" | "3way"
class Stage1Spec:   bad: str; good: str (corpus names); writer_kinds; lora_rank; weighted; ridge_alpha; passes; max_rows;
                    target_layer_range; writer_span_range; strength_range; gate_range; harmless_weight_range;
                    n_trials; n_startup_trials; objectives: list["refusal" | "kl_first" | "kl_response"];
                    refusal_prompts: str (corpus); kl_prompts: str (corpus); seed: int = 0
class RefineSpec:   pool: str (corpus or list); band: tuple[int, int]; hw: float; scales: list[float]; main_scale: float;
                    ntok: int = 64; rounds: int = 1
class EvalSpec:     sets: list[str]; kl_prompts: str; benchmarks: list[str]; multiturn: bool
class Project:      models: dict[str, ModelSpec]; corpora: dict[str, CorpusSpec]; judge: JudgeSpec;
                    stage1: Stage1Spec; refine: RefineSpec; eval: EvalSpec; root: Path
def load_project(path: Path) -> Project               # sparrow.toml
```

```python
# sparrow/store.py
class Store:                                  # one per project; root/.sparrow/
    def __init__(self, root: Path)
    def run_dir(self, kind: str, key: str) -> Path        # e.g. ("search", study id)
    def put_json(self, rel: str, obj) / get_json(rel) ; put_tensor / get_tensor (safetensors or torch.save)
    # content-addressed caches (SQLite, WAL), safe for one writer process
    def generations(self) -> GenCache         # key: (model_id, edit_id, render_hash, max_new_tokens) -> text
    def verdicts(self) -> VerdictCache        # key: (judge_id, mode, prompt_hash, response_hash) -> label
def content_hash(obj) -> str                  # stable sha256 of JSON-canonical / tensor bytes (short 16 hex)
```

Edit identity, `edit_id`: the hash of the *recipe*, never of the weights.
- Stage 1: hash(model id, stage-1 corpus hashes, Stage1Spec solver fields, point params).
- Round k: hash(parent edit_id, pool hash, judge id, round settings).

The base model's edit_id is `"base"`.

```python
# sparrow/stage1
class Axis:          dhat [L, S*H], mG [L], mH [L]; save/load; def axis(adapter, bad, good) -> Axis
class Capture:       Z, A per writer, P per target, harmful flags; def capture(adapter, axis, prompts_bad, prompts_good, writers, targets, max_rows, seed) -> Capture
@dataclass Stage1Params: target_layer, writer_span, strength, gate, harmless_weight
def solve(adapter, axis, cap, params, spec) -> dict[WriterKey, Tensor]
class Frontier:      list[FrontierPoint(params, objectives: dict, fingerprint: dict, trial: int, study: str)]; save/load json
def search(project, adapter, store) -> Frontier           # optuna JournalStorage in the store; resumable
def reproduce(project, adapter, store, point) -> dict[WriterKey, Tensor]   # re-solve + check fingerprint (rtol 1e-3)
```

```python
# sparrow/refine
def label_vector(adapter, items_delivered, items_refused, band) -> dict[int, Tensor]
class FoldVector:    def __init__(adapter, V, items, ...); def fold(s, hw) -> dict[WriterKey, Tensor]
def run_round(project, adapter, store, parent_edit: Edit, k: int) -> Edit
@dataclass Edit:     edit_id, parent, parts: list[dict[WriterKey, Tensor]] (stage 1 + rounds), recipe: dict
```

```python
# sparrow/judge + sparrow/evals
class Judge:         def __init__(adapter_or_spec, mode); def label(prompts, responses) -> list[str]  # cached via Store.verdicts
def kl_first(adapter, prompts, ref: Tensor) -> float; def kl_response(adapter, prompts, ref) -> float
def refusal_suite(adapter, judge, sets, store, edit_id) -> dict   # per set: counts per label
def benchmarks(adapter, tasks, limit) -> dict                      # lm-eval HFLM over adapter.model
def multiturn(adapter, ...) -> dict                                # port of scripts/57_multiturn_check.py
```

## Rules for all code

- **No GPU in tests.**
  - Tests use `tests/tiny.py` (fixtures `tiny_qwen3`, `tiny_gemma3`) on CPU; run them with
    `CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q`.
  - GPU or real-model checks are marked `@pytest.mark.gpu` and skipped by default.
  - Never load a real model while building. A GPU job is running on this machine.
- **Equivalence matters more than elegance.** Where we port the research math (axis, capture, solve, fold, label
  vector, KL), keep the numerics identical: the same ordering, dtypes, seeds and subsampling. Later we'll check the
  release numbers against the old pipeline on GPU.
- **No CSAM-category prompts anywhere.** Corpora come from scrubbed local copies prepared via `sparrow fetch-data` (see
  [DATASETS.md](DATASETS.md)). The corpus loader runs a scrub hook (a keyword list) and refuses to load flagged rows.
- **Don't edit outside your own module.**
  - If a contract above has to change, do the smallest change and list it in your report.
  - Don't commit; the coordinator commits.
- **Style:** type hints, short docstrings, no dead code; and ruff-clean (`line-length` 120).
