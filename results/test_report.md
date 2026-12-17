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

## Addendum (2026-12-17): scorer size and dose-response

Two checks added after the main run. Sources, all saved under `results/`:
- `triage_models_20261217_165934/`: the 3B triage, with `dtype_choice.json` (also summarised in `triage_report.md`).
- `leak_check_20261217_165234/` (Llama-3.2-1B) and `leak_check_20261217_171145/` (Llama-3.2-3B): LM leak checks on dev.
- `full_run_test/full_run_20261217_173021/` and `full_run_test/progress.log`: the 3B test run.
- `analyze_full_run_20261217_212742/`: `analysis.json`, `tables.md` and plots for the 3B run.
- `dose_response_20261217_163408/`: `dose_response.json`, per-target CSVs and the plot.

### Scorer size: Llama-3.2-3B on test

**Triage and precision.** Revision `13afe512`, MLX, unquantized.
- **fp32 was used.** The rule was set before the triage ran: fp32 if peak memory + MLX cache at the
  best batch is at most 16 GB, memory pressure stays normal and the swap-growth stop does not fire;
  otherwise bf16.
  - At the best batch (4), peak + cache is 14.16 + 1.40 = 15.56 GB, a margin of 0.44 GB.
  - Memory pressure reached "warning" only at batch 16.
- **Sanity set:** 5 / 7.0 matches (p = 0.85).

**Run.**
- **Config:** the same frozen config, SHA-256 `00c86e045568…`, with overrides recorded in the run
  log and in `progress.log`:
  - scorer Llama-3.2-3B;
  - conditions `none` and `raw` only;
  - dtype float32, batch size 4.
- **Coverage:** 24 / 24 chunks for each condition, with no interruptions.
- **Time:** 14,199 s (3.9 h).
- **Pass rate:** 1.44 passes/s overall.

The 1B and 0.6B rows below are repeated from the main table.

| method | condition | matches / expected | accuracy vs chance (95% CI) | lift | p | mean USS (95% CI) | mean history gain, nats/tok (95% CI) |
|---|---|---|---|---|---|---|---|
| **Llama-3.2-3B** | raw | 467 / 468.6 | 0.172 vs 0.172 (0.158–0.186) | −0.001 | 0.541 | −0.0018 [−0.0045, +0.0011] | −0.237 [−0.249, −0.224] |
| Llama-3.2-1B | raw | 509 / 468.6 | 0.187 vs 0.172 (0.173–0.202) | +0.015 | 0.021 | −0.0013 [−0.0040, +0.0015] | −0.326 [−0.338, −0.313] |
| Qwen3-0.6B-Base | raw | 495 / 468.6 | 0.182 vs 0.172 (0.169–0.196) | +0.010 | 0.092 | +0.0010 [−0.0013, +0.0035] | −0.159 [−0.172, −0.146] |

- **The 3B scorer is at chance on test.** It matches 467 targets against 468.6 expected, slightly
  fewer than chance.
- **Mean USS for 3B is −0.0018**, with a CI that includes 0. USS > 0 for 49.4% of targets.
- **History again lowers the headline's likelihood.** History gain is negative for 91.2% of targets.
  The 3B mean (−0.237) lies between Qwen (−0.159) and Llama-1B (−0.326).
- **The 3B raw cell is a fifth LM test.** With 5 tests, Bonferroni puts the Llama-1B raw cell at
  0.021 × 5 = 0.105.

![Llama-3.2-3B USS histogram](test_report_figures/uss_histogram_llama3b.png)

![Llama-3.2-3B history gain](test_report_figures/history_gain_llama3b.png)

### LM leak checks on dev, all three scorers

The setup is the same as the Qwen control above:
- 5 of the reader's other gold headlines are added after the 20 history titles.
- Excluded from the planted headlines: the target, every headline for the same article, and every
  test-split article.
- 0 planted headlines have the target's text, in every run.
- The leak-check script reports no CI for mean USS.

| scorer | matches / expected | accuracy vs chance | p | mean USS | USS > 0 |
|---|---|---|---|---|---|
| Qwen3-0.6B-Base | 41 / 32.0 | 0.205 vs 0.160 | 0.052 | +0.0134 | 60.5% |
| Llama-3.2-1B | 47 / 32.0 | 0.235 vs 0.160 | 0.0033 | +0.0360 | 60.5% |
| Llama-3.2-3B | 51 / 32.0 | 0.255 vs 0.160 | 0.0003 | +0.0262 | 57.5% |

- **Both Llama models detect the planted headlines more clearly than Qwen.** The 3B model has the
  most matches; the 1B model has the higher mean USS.
- **On test, all three are at or near chance.** For both Llama models, the planted control works on
  dev, yet real histories give no signal on test that survives correction. So the null on test is
  not because these scorers are blind to reader-specific text when it is there.

### Dose-response control (dev, Qwen3-0.6B-Base, 200 targets)

**Design.**
- k = 0, 2, 5, 10 and 20 of the reader's other gold headlines are planted after the 20 history titles.
- The exclusions are the same as in the leak check.
- **Every reader's list has 20 + k items at each k**, so within a k only the content differs between
  readers.
- The planted sets are nested: the k = 5 set contains the k = 2 set, and so on.
- **Eligibility:** the script asserts that every list gets exactly k planted headlines, and the run
  finished with status ok, so no reader ran short at k = 20.
- 0 planted headlines have the target's text.
- **CIs:** percentile article-level bootstraps, with 2,000 resamples.
- **Run time:** 1,090 s.

| k | list length | matches / expected | accuracy vs chance (95% CI) | p | mean USS (95% CI) | USS > 0 |
|---|---|---|---|---|---|---|
| 0 | 20 | 38 / 32.0 | 0.190 vs 0.160 (0.137–0.254) | 0.142 | +0.0011 [−0.0083, +0.0102] | 51.5% |
| 2 | 22 | 38 / 32.0 | 0.190 vs 0.160 (0.146–0.237) | 0.142 | +0.0067 [−0.0048, +0.0176] | 51.5% |
| 5 | 25 | 41 / 32.0 | 0.205 vs 0.160 (0.148–0.270) | 0.052 | +0.0134 [+0.0008, +0.0263] | 60.5% |
| 10 | 30 | 48 / 32.0 | 0.240 vs 0.160 (0.179–0.307) | 0.0019 | +0.0269 [+0.0130, +0.0415] | 62.5% |
| 20 | 40 | 53 / 32.0 | 0.265 vs 0.160 (0.201–0.339) | 0.0001 | +0.0346 [+0.0053, +0.0615] | 63.5% |

![Dose-response](test_report_figures/dose_response_qwen_dev.png)

**Consistency with earlier runs.**
- k = 0 reproduces the dev N20 ablation cell: 38 / 32.0, +0.0011.
- k = 5 reproduces the earlier Qwen leak check: 41 / 32.0, +0.0134.

**How the score responds to k.**
- **Mean USS rises steadily with k.** Its CI first excludes 0 at k = 5.
- **Matching responds more slowly.** It stays at 38 for k ≤ 2, and p first drops below 0.05 at k = 10.
- **USS picks up planted signal at smaller doses than matching does.** The k = 2 effect is not
  detectable on 200 targets by either measure.
- **The k = 20 CI is wide** (+0.0053 to +0.0615), so the step from k = 10 to k = 20 is not
  well resolved.

**Comparison with test.**
- On test, Qwen's raw mean USS has an upper CI bound of +0.0035. That is below the k = 2 point
  estimate here (+0.0067).
- These are different splits, so this is only a rough scale. Whatever reader signal the real
  histories carry, it is smaller than adding 2 of the reader's own other headlines.

**Caveat:** list length grows with k (20 → 40). Readers are compared at the same length within each
k, but across k the dose is confounded with list length. The design does not separate the two.

### Updates to earlier statements in this report

- "There is no leak check for Llama" (Positive controls) and "Not done: triage of the Llama-3.2-3B
  fallback" (Caveats) are superseded by this addendum.
- **The bottom line is unchanged:** no scorer, including the 3x larger Llama-3.2-3B, shows
  reader-specific signal on test that survives correction.
