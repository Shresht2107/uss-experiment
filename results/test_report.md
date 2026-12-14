# Test-split report: User-Specificity Score on PENS

Every number here comes from a saved output:
- `results/analyze_full_run_20261211_132000/`: `analysis.json`, `tables.md`, per-target CSVs and the
  three plots, also copied to `results/test_report_figures/`. This covers the LM results, the paired
  differences, the MDE, the embedding baseline and the leak checks.
- `results/full_run_test/`: score chunks, `progress.log`, and the run logs `full_run_20261209_091706/`
  and `full_run_20261211_113722/`.
- `results/baseline_embed_20261209_091636/`: the embedding baseline on test.
- `results/leak_check_20261209_090415/`: the positive controls on dev.
- `results/ablation_20261209_074655/` and `results/ablation_20261209_090833/`: the dev keyphrase
  numbers before and after the MMR fix.
- `results/make_splits_20261209_090339/splits.json`: the duplicate counts.

Lifts (accuracy − chance) and the Bonferroni figure are simple arithmetic on those values, shown where used.

## Bottom line

- **No condition shows reader-specific signal that survives a correction for multiple tests.**
- One cell is nominally significant: **Llama-3.2-1B with raw titles** matches 509 targets against
  468.6 expected (p = 0.021). That is one of four LM tests, and ×4 (Bonferroni) gives 0.083. Its
  mean USS is also slightly negative, with a CI spanning 0.
- **Qwen3-0.6B-Base** (raw p = 0.092, keyphrase p = 0.286), **Llama keyphrase** (p = 0.459) and the
  **MiniLM baseline** (p = 0.153) are at chance.
- **Mean USS is within ±0.003 nats/token of 0 in every cell**, and every 95% CI includes 0.
- **Raw titles vs keyphrases: no detectable difference**, in matching accuracy or in mean USS, for
  either scorer.
- **Showing any history lowers the likelihood of the reader's own headline** relative to no history,
  for 64–95% of targets depending on scorer and condition.
- The test could detect a lift of **1.8 accuracy points** (17.2% → 19.1%) with 80% power. Every
  observed lift is smaller.

## What was run

- **Configuration:** `configs/frozen_test_run.yaml`, SHA-256 `00c86e045568…`. It is recorded in both
  run logs and in `progress.log`, and was frozen on 2026-12-09 before any test scoring. Nothing was
  tuned on the test split.
- **Data:** the test split, 468 articles and 2,717 targets. Chance is 1 / (unique readers of the
  article); its mean is 0.1725 per target, so 468.6 matches are expected by chance.
- **Scorers:** MLX, fp32, unquantized, the same checkpoints as triage.
  - Qwen3-0.6B-Base at revision `da87bfb6`, from `models/mlx/Qwen__Qwen3-0.6B-Base-float32/checkpoint.json`.
  - Llama-3.2-1B at revision `4e20de36`, from `full_run_20261211_113722/run_info.json`.
- **Prompt:** the original one: 20 seeded-random history titles (seed 13), placed before the article.
  The scored article is removed from every history.
- **Conditions:**
  - `none`: no history, the reference for history gain.
  - `raw`: the 20 titles.
  - `keyphrase`: 6 KeyBERT phrases with MMR, diversity 0.5.
  - The shuffled condition was dropped.
- **Duplicate headlines:** 5 (reader, article) pairs in test have two gold headlines. Both are scored
  as separate targets. That reader's history appears once among the competing histories, and each
  target is matched against the article's other readers.
- **Interruption:** the run stopped on 2026-12-09 when the laptop lost power during Llama raw, chunk
  8 of 24. It was resumed on 2026-12-11 with the same config SHA.
  - Chunks are written in full or not at all, and finished chunks were skipped, so no target was
    scored twice or left out.
  - The first attempt's run log holds only `config.yaml`, because the process never exited normally.
  - The resumed run took 6,146 s.

## Main results (test, 2,717 targets, 468 articles)

95% CIs are percentile bootstraps with 2,000 resamples of **articles**, not targets. Each p is the
exact one-sided Poisson-binomial test of matches above chance.

| method | condition | matches / expected | accuracy vs chance (95% CI) | lift | p | mean USS (95% CI) | mean history gain, nats/tok (95% CI) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Base | raw | 495 / 468.6 | 0.182 vs 0.172 (0.169–0.196) | +0.010 | 0.092 | +0.0010 [−0.0013, +0.0035] | −0.159 [−0.172, −0.146] |
| Qwen3-0.6B-Base | keyphrase | 480 / 468.6 | 0.177 vs 0.172 (0.163–0.191) | +0.004 | 0.286 | −0.0010 [−0.0028, +0.0006] | −0.071 [−0.081, −0.061] |
| Llama-3.2-1B | raw | 509 / 468.6 | 0.187 vs 0.172 (0.173–0.202) | +0.015 | 0.021 | −0.0013 [−0.0040, +0.0015] | −0.326 [−0.338, −0.313] |
| Llama-3.2-1B | keyphrase | 471 / 468.6 | 0.173 vs 0.172 (0.160–0.188) | +0.001 | 0.459 | −0.0022 [−0.0059, +0.0014] | −0.254 [−0.265, −0.243] |
| MiniLM centroid, no LM | all history titles | 489 / 468.6 | 0.180 vs 0.172 (0.170–0.191) | +0.008 | 0.153 | n/a | n/a |

Share of targets with USS > 0, and with history gain < 0 (from `analysis.json`):

| scorer | condition | USS > 0 | history gain < 0 |
|---|---|---|---|
| Qwen3-0.6B-Base | raw | 50.3% | 75.1% |
| Qwen3-0.6B-Base | keyphrase | 48.2% | 63.9% |
| Llama-3.2-1B | raw | 49.6% | 95.3% |
| Llama-3.2-1B | keyphrase | 49.5% | 93.6% |

## Paired difference: raw − keyphrase

Computed on the same targets, with the article bootstrap as above.

| scorer | accuracy difference (95% CI) | mean USS difference (95% CI) |
|---|---|---|
| Qwen3-0.6B-Base | +0.0055 [−0.0118, +0.0227] | +0.0021 [−0.0008, +0.0052] |
| Llama-3.2-1B | +0.0140 [−0.0041, +0.0309] | +0.0009 [−0.0032, +0.0050] |

Both CIs include 0 for both scorers. The per-target USS under the two conditions is barely
correlated: r = −0.02 for Qwen and 0.14 for Llama, from the scatter plot below.

## Minimum detectable effect

- The test uses the same one-sided exact test at α = 0.05, with this test set's per-target chances.
- 502 matches are needed to reject chance; 468.6 are expected.
- With 80% power, the test detects an additive lift of **0.0184** in accuracy: 0.1909 against chance 0.1725.
- Every observed lift is below this, from +0.001 to +0.015.
- Llama raw (509) passed the 502 cutoff even though its lift (0.015) is below the MDE. The MDE is
  the lift detected 80% of the time, so a smaller true lift can still pass the cutoff by chance.

## Positive controls (dev, 200 targets), next to the main results

The leak checks plant each reader's gold headlines for **other** articles into their profile. The
target headline and every headline written for the same article are excluded. The code asserts
this, and 0 planted headlines have the target's text. Test-split articles are excluded from the pool too.

| method | test split, real histories | dev, planted headlines |
|---|---|---|
| MiniLM centroid | 489 / 468.6, accuracy 0.180 vs 0.172, p = 0.153 | 42 / 32.0, accuracy 0.210 vs 0.160, p = 0.035 (all of the reader's other headlines, 165.7 per profile on average) |
| Qwen3-0.6B-Base, raw | 495 / 468.6, accuracy 0.182 vs 0.172, p = 0.092; mean USS +0.0010 | 41 / 32.0, accuracy 0.205 vs 0.160, p = 0.052; mean USS +0.0134, USS > 0 for 60.5% (5 headlines added to each list) |

- When signal is planted, both methods reach about 5 points above chance, from 200 targets. On a
  test set this size, that would be well above the 1.8-point MDE.
- On the same dev targets and prompt without planting (the N20 ablation cell), Qwen scored 38 / 32.0
  with mean USS +0.0011. Planting moved matching only from 38 to 41, but mean USS rose to +0.0134.
- The controls show that the methods can pick up reader-specific text when it is there. They also
  show that the planted signal is modest: the dev p values are only about 0.04–0.05.
- The LM control was run for Qwen only. There is no leak check for Llama.

## Plots

**USS per target.** Every distribution is centred on 0. The black line is USS = 0.

![USS histograms](test_report_figures/uss_histogram.png)

**Raw vs keyphrase USS for the same target.** Almost no relation between the two conditions.

![Raw vs keyphrase USS](test_report_figures/uss_raw_vs_keyphrase.png)

**History gain by condition.** For Llama, nearly every target sits below 0. Keyphrases lower the
headline's likelihood less than raw titles do.

![History gain](test_report_figures/history_gain_by_condition.png)

## Reading it

1. **Null for matching, with one borderline cell.** Llama raw is the only cell with p < 0.05. Four LM
   tests were planned, so it does not survive a Bonferroni correction (0.021 × 4 = 0.083). On dev,
   Llama's N20 raw variant was also not significant (37 / 32.0, p = 0.188), so the dev split gave no
   advance reason to expect it.
2. **USS and matching disagree for Llama raw.**
   - Matching is above chance, but mean USS is −0.0013, and USS > 0 for only 49.6% of targets.
   - Matching asks only whether the true history ranks first. USS asks by how much it beats a soft
     average of all histories, so a few large losses can outweigh many small wins.
   - The disagreement is one more reason not to read the matching p as evidence of signal.
3. **Mean USS is 0 within ±0.003 nats/token everywhere.** No CI reaches above +0.0035 nats/token. The
   planted-signal control on dev reached +0.0134.
4. **Raw titles vs keyphrases: no difference** for either scorer. The raw − keyphrase point
   estimates are positive for both, consistent with the dev ablation, where titles beat keyphrases,
   but neither CI excludes 0.
5. **History hurts the base likelihood.**
   - Mean history gain is negative in every cell, with CIs far from 0: −0.07 to −0.33 nats/token.
   - Llama is hurt more than Qwen: 2× as much with raw titles (−0.326 vs −0.159), and 3.6× with
     keyphrases (−0.254 vs −0.071).
   - A plausible reading is that a list of unrelated headlines distracts these small base models from
     the article. That is a guess, not tested here.

## Changes and caveats to keep in mind

- **MMR keyphrases are a fix made after the dev ablation** and were not tuned for accuracy.
  - The dev ablation ran without MMR, and its keyphrases repeated themselves.
  - MMR (diversity 0.5) was turned on, and only the keyphrase variant was rerun on dev:
    - Llama: 31 → 24 / 32.0, mean USS −0.0082 → −0.0146.
    - Qwen: 27 → 24 / 32.0, mean USS −0.0040 → −0.0054.
  - Both changes are within noise. The fix was kept because it removes the repetition, not because
    of these numbers.
- **The shuffled condition was dropped** from the test run, so this report has no order-sensitivity result.
- **5 duplicate pairs** (10 of 2,717 targets) are scored as separate targets; see "What was run".
- **The positive controls are on dev**, with 200 targets, so their own p values are borderline.
- **Not done:** triage of the Llama-3.2-3B fallback. It is downloaded at revision `13afe512` but
  untested. A larger scorer is the obvious next test, given that both 1B-class scorers are at chance here.
