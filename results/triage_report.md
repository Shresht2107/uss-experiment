# Model triage report

Run: `results/triage_models_20261209_071835/`, on a MacBook Pro M5 Pro with 24 GB, on AC power under
`caffeinate -i`, code at commit `a9b1818`. The three 1B-class scorers ran from 07:18 to 07:27.
Scoring is fp32 and unquantized, with MLX TF32 off and the MLX buffer cache capped at 2 GB
(see README, Precision). Details for each model are in `<model>.json`, and the sanity scores in
`<model>_sanity_scores.csv`.

The run was stopped during the Llama-3.2-3B fallback download, so `run_info.json`, `triage.json` and
`triage_table.md` were not written. The table below was produced by the script's own `fmt_table`
from the per-model JSON files. The fallback is still downloading and will be added when it is done.

**Llama-3.2-3B fallback (added 2026-12-17).** Run `results/triage_models_20261217_165934/`, revision
`13afe512`, MLX fp32, the same script and settings (`--models meta-llama/Llama-3.2-3B --dtype float32`).
- **Footprint:** 12.85 GB in use after loading, peak 15.67 GB (at batch 16), MLX cache up to 2.42 GB.
- **Batch sweep:** memory pressure reached "warning" at batch 16 in both runs, so the sweep stopped
  there. Best batch is 4 (0.89 / 0.99 passes/s on 1,000-token prompts).
- **fp32 or bf16:** fp32 was kept by a rule set before the run: at the best batch, peak + cache
  ≤ 16 GB, memory pressure normal, and the swap-growth stop not fired. Peak + cache at batch 4 is
  14.16 + 1.40 = 15.56 GB, a margin of 0.44 GB (`dtype_choice.json`). It fits, but not by much.
- **Sanity check:** at chance, 5 / 7.0 (p = 0.85).
- **Hinglish/English loss ratio:** 1.28 per token, the lowest of the four scorers.

| model | loaded | backend | checkpoint | peak mem in use (GB) | max MLX cache (GB) | best batch | MLX passes/s @1k tok (run 1 / run 2) | PyTorch-MPS passes/s @1k tok, batch 8 (run 1 / run 2) | match acc vs chance (raw, 48 triples), p | history gain raw−none (nats/tok) | Hinglish/English loss (per token) | projected full run (h) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| meta-llama/Llama-3.2-1B | y | mlx float32 | meta-llama/Llama-3.2-1B@4e20de36 → MLX float32 (unquantized) | 7.14 | 2.06 | 8 | 2.83 / 2.74 | 2.54 / 2.56 | 0.125 vs 0.146, p = 0.72 | −0.329 | 1.400 | 5.99 (≈3.88 at real prompt length) |
| Qwen/Qwen3-0.6B-Base | y | mlx float32 | Qwen/Qwen3-0.6B-Base@da87bfb6 → MLX float32 (unquantized) | 4.15 | 2.1 | 4 | 5.30 / 5.31 | 4.13 / 4.13 | 0.188 vs 0.146, p = 0.26 | −0.213 | 1.471 | 3.16 (≈2.06 at real prompt length) |
| google/gemma-3-1b-pt | y | mlx float32 | google/gemma-3-1b-pt@fcf18a2a → MLX float32 (unquantized) | 7.13 | 2.1 | 4 | 3.31 / 3.35 | 2.75 / 2.90 | 0.208 vs 0.146, p = 0.15 | −0.512 | 1.558 | 5.02 (≈3.31 at real prompt length) |
| meta-llama/Llama-3.2-3B (fallback, 2026-12-17) | y | mlx float32 | meta-llama/Llama-3.2-3B@13afe512 → MLX float32 (unquantized) | 15.67 | 2.42 | 4 | 0.89 / 0.99 | 0.87 / 0.87 | 0.104 vs 0.146, p = 0.85 | -0.300 | 1.283 | 17.79 (≈11.37 at real prompt length) |

Notes on the columns:
- **Peak mem in use** is MLX's peak counter (`mx.get_peak_memory()`), the highest point over
  loading, the batch 1–16 sweep, sanity and Hinglish. It is reached at batch 16. At each model's best
  batch the peak was 7.01 GB (Llama, batch 8), 4.14 GB (Qwen, batch 4) and 5.55 GB (Gemma, batch 4).
  MLX also keeps freed buffers in a cache, which is counted separately (**max MLX cache**) and is
  capped at 2 GB. So MLX holds at most about peak + cache. The weights alone take 4.94 GB (Llama),
  2.38 GB (Qwen) and 4.00 GB (Gemma).
- **Memory pressure** stayed at 1 (normal) for the whole run. Swap went from 3.02 GB to 2.91 GB, so it
  never grew. The sweep was never cut short. Before the cache cap, Llama's cache reached 13 GB and
  memory pressure turned yellow (see Surprises).
- **Throughput** is measured on real `raw` prompts padded to 1,000 tokens, with 3 timed repeats after
  a warm-up. Each sweep was run twice; per-batch numbers are in the JSON files. The best batch is
  chosen by the mean of the two runs. PyTorch-MPS (fp32, batch 8) is timed on the same prompts.
- **Sanity set**: 48 triples from 7 whole articles. **p** is the exact one-sided probability of at
  least this many matches if each triple were a coin flip with probability 1/readers
  (a Poisson-binomial test).
- **Projected full run**: 60,212 scoring passes on MLX at the best batch. The first figure uses the
  1,000-token rate; the second uses the rate measured on the sanity prompts (410 passes; mean
  645–654 tokens). KeyBERT time is not included.

## Recommendation

The rule picks two scorers by (1) sanity signal, then (2) Hinglish readiness. By that rule the
choice is **Gemma-3-1b-pt and Qwen3-0.6B-Base**, but it is weak evidence:

- **No scorer beats chance.** The match counts are 10 (Gemma), 9 (Qwen) and 6 (Llama), against 7.0
  expected by chance. With 48 triples these differences are within noise (p = 0.15, 0.26 and 0.72).
  The fallback rule therefore applies: Llama-3.2-3B gets triaged once its download finishes.
- **Hinglish favours Llama.** Llama-3.2-1B has the lowest loss on romanized Hindi: 1.42 nats/char,
  against 1.48 (Gemma) and 1.73 (Qwen), and the smallest Hinglish/English ratio (1.40 per token).
  If the Hinglish condition matters more than this sanity check, pick Llama over Gemma.
- **Cost.** At real prompt length a full run takes about 2.1 h (Qwen), 3.3 h (Gemma) or 3.9 h
  (Llama). Two scorers fit in one evening.

My suggestion is **Qwen + Gemma** for Day 2, revisited after the 3B result. The full run (2,917
triples) is the first test with enough triples to tell the scorers apart.

## Surprises and caveats

1. **All three scorers are at chance on the sanity set**, as above. Mean USS is close to 0 for each
   (−0.017 Qwen, −0.010 Gemma, +0.009 Llama).
2. **Showing a history makes the gold headline less likely, for every model.** The mean history gain
   is −0.21 (Qwen), −0.33 (Llama) and −0.51 (Gemma) nats/token. It is negative in 71%, 96% and 96% of
   triples respectively. Twenty unrelated headlines act more as a distraction than a cue. This is
   the strongest pattern in the triage and is worth a prompt check (for example fewer titles) before
   drawing conclusions.
3. **The MLX buffer cache was unbounded** (default limit = all RAM). During Llama's sanity scoring it
   grew to 13 GB on top of 4.9 GB of weights, which turned memory pressure yellow and grew swap.
   `mx.get_peak_memory()` does not count the cache. It is now capped at 2 GB
   (`scoring.mlx.cache_limit_gb`); with the cap, throughput is unchanged (Qwen 5.30 vs 5.35 passes/s
   in the 2026-12-07 run) and swap stayed flat.
4. **MLX is faster than the PyTorch-MPS reference for every model**: by 28% (Qwen), 18% (Gemma) and
   9% (Llama) at each model's best batch. Batch size barely matters: the GPU is already busy at batch
   1 with 1,000-token prompts.
5. **Results repeat across runs.** Qwen's sanity numbers equal the 2026-12-07 run, and Llama's equal
   the 2026-12-08 run (made before the cache cap).
6. **Gemma's download needed `HF_HUB_DISABLE_XET=1`.** The default Xet transfer returned 403 from the
   Hugging Face CDN even with access granted; plain HTTP worked.
7. **The PyTorch reference loads the Hub's current revision** of each model; only the MLX checkpoints
   are pinned. That is fine for timing, but pin it if the reference is used to check results later.
8. **Data quirks that affect the design** (from `inspect_data`): test histories contain 23 of the
   readers' own test articles, and the scored article is removed from every history. Click lists
   have no timestamps and are probably in display order.
