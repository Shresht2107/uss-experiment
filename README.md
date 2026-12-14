# USS experiment: User-Specificity Score on PENS

The **User-Specificity Score (USS)** adapts the Task-Specificity Score (Kadasi, Upperwal, Singh, 2026,
arXiv:2602.03103) to personalized headline generation. TSS asks "does the instruction determine the
output?"; USS asks **"does the reader determine the output?"**

For each triple (reader *u*, article *d*, headline *y* that *u* wrote for *d*), a frozen base LM scores *y*
under a prompt that shows a reading history *h*. We compare the true reader's history with the
histories of the other readers of the same article.

- `s(h)` = mean log-prob per token of *y* given the prompt (only headline tokens are scored)
- `USS = s(h_u) − log mean_k exp(s(h_k))` over the other readers *k*
- matching accuracy = share of triples where *h_u* gives the highest *s* (chance ≈ 1 / readers per article)
- history gain = `s(h_u) − s(no history)`

Data: PENS test set (Ao et al., ACL 2021). 103 readers each wrote headlines for 200 articles.

## Setup

Runs locally on Apple Silicon (developed on an M5 Pro, 24 GB). Python must be native arm64, since MLX
does not work under Rosetta. Needs [uv](https://docs.astral.sh/uv/). From this folder:

```bash
uv sync                      # creates .venv with Python 3.12 and all dependencies
source .venv/bin/activate    # or prefix commands with `uv run`
pytest -q                    # all tests should pass (fast tests only)
pytest -q -m slow            # slow tests: MLX vs PyTorch-MPS on Qwen3-0.6B-Base, dev set
```

Gated models (`meta-llama/Llama-3.2-1B`, `google/gemma-3-1b-pt`): accept the license on their Hugging Face
pages, then run `hf auth login` yourself.

PENS: put `personalized_test.tsv` and `news.tsv` in `data/raw/pens/`. The official download link was
broken in Dec 2026 (Azure `PublicAccessNotPermitted`); this project used the Hugging Face mirror
`THEATLAS/PENS`. PENS is under the Microsoft Research License Terms whichever copy you use.

## Running each step

| Step | Command | Output |
|---|---|---|
| Inspect data | `python scripts/inspect_data.py` | schema, stats → `results/inspect_data_*/stats.json` |
| Build triples | `python scripts/build_triples.py` | `data/processed/{triples_all,triples_sample,dev_triples}.parquet` |
| Tests | `pytest -q`, then `pytest -q -m slow` | |
| Environment check | `python scripts/check_env.py` | arm64, MLX GPU, MPS → `results/check_env_*/` |
| Backend check | `python scripts/check_backends.py` | MLX vs PyTorch-MPS agreement → `results/check_backends_*/` |
| Dev/test split | `python scripts/make_splits.py` | `data/processed/split_{dev,test}.parquet` |
| Embedding baseline | `python scripts/baseline_embed.py` | `results/baseline_embed_*/` |
| Prompt ablation (dev) | `python scripts/ablation.py` | `results/ablation_*/` |
| Model triage | `python scripts/triage_models.py [--models ID ...]` | `results/triage_models_*/` (plug the Mac in; it runs `caffeinate -i` itself) |
| Positive controls (dev) | `python scripts/leak_check.py [--mode embedding\|lm\|both]` | `results/leak_check_*/` |
| Full test run | `python scripts/full_run.py` (resumable: rerun after a stop) | `results/full_run_test/` (chunks, `progress.log`) |
| Test analysis | `python scripts/analyze_full_run.py` | `results/analyze_full_run_*/`; report in `results/test_report.md` |

Every script writes `results/<script>_<timestamp>/` with the config used, git hash, package versions,
device and wall time (`run_info.json`). All knobs live in `configs/default.yaml`.

## Layout

```
configs/default.yaml   every knob (seed, N history, k keyphrases, lengths, models, dtype, prompt template)
src/uss/data.py        PENS loading, triple building, leakage guard
src/uss/prompts.py     prompt construction per condition (none, raw, shuffled, keyphrase, hinglish)
src/uss/scoring/       target-only log-likelihood (read the module docstrings)
  base.py              shared tokenization and target span, batching, OOM backoff
  mlx_scorer.py        main backend: MLX, our own teacher-forced forward pass
  torch_scorer.py      reference backend: PyTorch on MPS (CPU fallback)
src/uss/jobs.py        triples -> (prompt, headline) scoring jobs per condition
src/uss/backend_check.py  backend agreement and batched-vs-single checks
src/uss/metrics.py     s, USS, matching accuracy, history gain
src/uss/keyphrases.py  KeyBERT cue, ranked by similarity to the article
src/uss/hinglish.py    stub (TODO)
src/uss/utils.py       seeding, device/dtype, run logging
models/mlx/            MLX checkpoints converted from the original HF repos (not in git);
                       each has a checkpoint.json with source repo, revision and dtype
```

## Data decisions (from scripts/inspect_data.py)

- **Schema.** `personalized_test.tsv`: `userid`, `clicknewsID`, `posnewID`, `rewrite_titles` (titles joined
  by `;;`). Reader NT23's row has a tab inside its titles; the loader joins it back. `news.tsv` uses CSV
  quoting, so it is parsed with standard quoting. Whitespace in titles and bodies is collapsed.
- **History order, and which N titles we show.** The test file has no timestamps. The PENS paper
  says test annotators browsed 1,000 headlines "arranged by their first exposure time" and marked at
  least 50; it does not say the click list is in click order (the *training* set is explicitly sorted
  by click time). So "the N most recent clicks" cannot be computed. Instead each prompt shows a
  **seeded random sample of N titles** from the reader's history (`prompt.history_seed`), listed in
  file order. Each clicked item gets a fixed random rank from (seed, reader, news ID) and the N
  lowest are kept (`prompts.sample_history`), so the draw repeats exactly, and removing the scored
  article only swaps in the next-ranked title.
- **Repeated clicks** (24 readers) are removed, keeping the last occurrence.
- **Overlap between histories and test articles (leakage guard).** 23 clicks in the test histories
  are the reader's *own* test articles: 20 readers clicked, in the browsing phase, an article whose
  headline they later rewrote (23 articles, one each). The PENS paper says these were excluded, but
  they are in the file. 4 of the 23 (reader, article) pairs fall in our 500-article sample. More
  broadly, 368 clicks across all readers are some test article. A history title that is the original
  headline of the article being scored would give that reader an unfair edge. So the scored article
  is removed from every history shown for it, the true reader's and the swapped readers' alike,
  before the N titles are sampled (`data.history_titles_for`, `jobs.build_jobs`).
- **Two headlines from one reader for one article.** 45 (reader, article) pairs among the kept triples
  have two different gold headlines (5 in the test split, none in the dev split; counts in
  `results/make_splits_*/splits.json`). Both are scored as separate targets. The competing histories
  come from the article's unique readers, so that reader's history is shown once, and each of the
  two targets is matched against the article's other readers like any target (`jobs.build_jobs`,
  `metrics.triple_table`, `tests/test_duplicates.py`).
- Articles with fewer than 3 readers are dropped (logged in `build_log.json`).

## Frozen configuration for the test run

`configs/frozen_test_run.yaml` is the configuration used for the full test-split run, fixed on
2026-12-09 after all choices were made on the dev split: scorers Qwen3-0.6B-Base and Llama-3.2-1B,
the original prompt (20 seeded-random titles before the article), conditions none, raw and keyphrase.
Do not edit it. `scripts/full_run.py` records its SHA-256 in every run log.

## Precision

All scoring is **fp32, unquantized**, on both backends. MLX checkpoints are converted ourselves from the
original Hugging Face repos with `mlx_lm.convert` (no `-q`), pinned to the repo's commit; the PyTorch
reference and the tokenizers load that same commit. MLX's buffer cache is capped at
`scoring.mlx.cache_limit_gb` (2 GB): unbounded, it grew to 13 GB and pushed the Mac into swap.

- **TF32 is turned off.** On M5-class GPUs MLX runs fp32 matrix multiplies in TF32 by default
  (relative error ~8e-4), which made scores depend on batch shape. `import uss` sets
  `MLX_ENABLE_TF32=0` (true fp32, ~1.5e-6) unless you set it yourself.
- **Why not bf16.** On the 20-triple dev set with Qwen3-0.6B-Base, MLX and PyTorch-MPS differed by up
  to 0.10 nats/token in bf16 and chose a different winning history in 3 of 20 triples; fp16 differed
  by up to 0.009 and flipped 1. In fp32 they agree to 1e-5 with the same winner in 20/20
  (`results/check_backends_20261206_222841/`). The history effects we measure are of the same size as
  the 16-bit noise, so 16-bit scoring could decide which reader "wins".
- Batched and one-at-a-time scores agree exactly for MLX and to 2e-5 nats/token for PyTorch-MPS.

## Conditions

- `none`: no history.
- `raw`: N = 20 sampled history titles in file order (see above).
- `shuffled`: an **order-sensitivity check**, not a content control. It shows the same N titles as
  `raw` in a seeded random order, so raw vs shuffled tells us only whether the scorer cares about the
  order of the list (which, without timestamps, carries no known meaning).
- `keyphrase`: 6 KeyBERT phrases from the reader's history, ranked by similarity to the article
  (all-MiniLM-L6-v2). The header is `prompt.keyphrase_header`. **Fix made after the dev ablation:**
  MMR diversity is on (`keyphrases.use_mmr: true`, diversity 0.5), because without it the phrases
  repeated each other ("diet", "diet exactly"). Rechecked on dev only (`results/ablation_20261209_090833`).
- `hinglish`: stub.

The PyTorch reference backend loads the same Hub commit as each MLX checkpoint (and so does the
tokenizer on both backends): `scoring.base.pinned_revision` reads it from `models/mlx/*/checkpoint.json`.
