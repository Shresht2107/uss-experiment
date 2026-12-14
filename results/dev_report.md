# Dev-set report: baseline, prompt ablation, full-run projection

Every number here comes from:
- `results/make_splits_*/splits.json` (splits)
- `results/baseline_embed_20261209_074516/baseline.json` (baseline)
- `results/ablation_20261209_074655/` (ablation: `summary.json`, `timing.json`, scores for every pass)
- `results/project_full_run_20261209_085411/projection.json` (projection)

## Splits

The 500-article sample is split into:
- **dev**: 32 articles, 200 triples. It contains every article looked at so far: the 20-triple smoke
  set and the 48-triple triage sanity set.
- **test**: 468 articles, 2,717 triples. It has not been scored.

Mean chance per triple is 0.160 on dev and 0.172 on test.

## 1. Model-free baseline (MiniLM history centroid)

Each gold headline is matched to the reader of that article whose mean history-title embedding is
closest (cosine). The scored article is removed from every history first.

| set | profile | matches / expected | accuracy vs chance | p |
|---|---|---|---|---|
| sanity (48) | all titles | 6 / 7.0 | 0.125 vs 0.146 | 0.72 |
| sanity (48) | 20 sampled titles | 6 / 7.0 | 0.125 vs 0.146 | 0.72 |
| dev (200) | all titles | 35 / 32.0 | 0.175 vs 0.160 | 0.31 |
| dev (200) | 20 sampled titles | 37 / 32.0 | 0.185 vs 0.160 | 0.19 |

The baseline is at chance.

**Correction (2026-12-09).** An earlier version of this report said a hand-run check, which put each
reader's own gold headlines into their history, raised matches to 94 / 32, showing the method works.
That check was **leaky**: it also planted the headlines readers wrote for the article being scored.
Those are near-copies of the targets, so it nearly gave the answer away. The proper control is now
`scripts/leak_check.py`. It plants only headlines for *other* articles and never the target's own:
42 / 32.0 (p = 0.035) for the embedding method, and 41 / 32.0 (p = 0.052) for Qwen
(`results/leak_check_20261209_090415/`). The test report has details.

## 3. Prompt ablation (dev, 200 triples, MLX fp32)

| model | variant | match acc vs chance | matches / expected | p | mean USS | mean history gain (nats/tok) |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | N5 | 0.190 vs 0.160 | 38 / 32.0 | 0.142 | +0.0114 | −0.305 |
| Llama-3.2-1B | N10 | 0.165 vs 0.160 | 33 / 32.0 | 0.453 | +0.0058 | −0.335 |
| Llama-3.2-1B | N20 | 0.185 vs 0.160 | 37 / 32.0 | 0.188 | +0.0056 | −0.334 |
| Llama-3.2-1B | article_first | 0.180 vs 0.160 | 36 / 32.0 | 0.243 | −0.0018 | −0.261 |
| Llama-3.2-1B | keyphrase | 0.155 vs 0.160 | 31 / 32.0 | 0.608 | −0.0082 | −0.231 |
| Llama-3.2-1B | interest | 0.120 vs 0.160 | 24 / 32.0 | 0.956 | −0.0117 | −0.085 |
| Qwen3-0.6B-Base | N5 | 0.170 vs 0.160 | 34 / 32.0 | 0.377 | −0.0027 | −0.152 |
| Qwen3-0.6B-Base | N10 | 0.205 vs 0.160 | 41 / 32.0 | 0.052 | +0.0024 | −0.164 |
| Qwen3-0.6B-Base | N20 | 0.190 vs 0.160 | 38 / 32.0 | 0.142 | +0.0011 | −0.183 |
| Qwen3-0.6B-Base | article_first | 0.135 vs 0.160 | 27 / 32.0 | 0.860 | −0.0025 | −0.135 |
| Qwen3-0.6B-Base | keyphrase | 0.135 vs 0.160 | 27 / 32.0 | 0.860 | −0.0040 | −0.089 |
| Qwen3-0.6B-Base | interest | 0.140 vs 0.160 | 28 / 32.0 | 0.809 | −0.0146 | −0.049 |
| gemma-3-1b-pt | N5 | 0.155 vs 0.160 | 31 / 32.0 | 0.608 | −0.0095 | −0.404 |
| gemma-3-1b-pt | N10 | 0.155 vs 0.160 | 31 / 32.0 | 0.608 | −0.0134 | −0.472 |
| gemma-3-1b-pt | N20 | 0.150 vs 0.160 | 30 / 32.0 | 0.682 | −0.0129 | −0.547 |
| gemma-3-1b-pt | article_first | 0.160 vs 0.160 | 32 / 32.0 | 0.531 | −0.0100 | −0.561 |
| gemma-3-1b-pt | keyphrase | 0.125 vs 0.160 | 25 / 32.0 | 0.932 | −0.0117 | −0.111 |
| gemma-3-1b-pt | interest | 0.115 vs 0.160 | 23 / 32.0 | 0.972 | −0.0069 | +0.072 |

What the variants are:
- **N5, N10, N20**: 5, 10 or 20 sampled history titles, history before the article. The samples are nested: N5 ⊂ N10 ⊂ N20.
- **article_first**: 20 titles, placed after the article.
- **keyphrase**: 6 KeyBERT phrases under "Headlines this reader clicked recently:".
- **interest**: the same 6 phrases under "This reader is interested in:".

Reading it:
- **No variant beats chance.** The smallest p is 0.052, for Qwen with N10. That cell is one of 18
  tested, so about one p below 0.05 is expected by chance alone. The differences between variants
  are 1–10 matches out of 200.
- **Title lists do better than keyphrases for every model.** Pooled over the three scorers: N10 and
  N20 105 / 600, N5 103, article_first 95, keyphrase 83, interest 75.
- **Showing titles lowers the gold headline's likelihood**: in 71–98% of triples, depending on model
  and variant. Keyphrases lower it less. The "interest" framing lowers it least, and for Gemma it
  raises it (+0.072). But it matches readers worst.
- The keyphrases often repeat themselves (for example "diet" and "diet exactly"), because MMR
  diversity is off (`keyphrases.use_mmr: false`).

## Recommendation (by dev-set matching accuracy)

- **Scorers: Qwen3-0.6B-Base and Llama-3.2-1B.** Their best dev cells are 41 / 32 (Qwen) and 38 / 32
  (Llama). Gemma's best is 32 / 32.
- **Prompt: keep the original one.** 20 sampled titles, history before the article. For Qwen + Llama
  it is the best variant pooled (75 / 400 = 0.188; N10 74, N5 72). N10 ties it over all three
  scorers. Since no difference is beyond noise, keeping the pre-set default avoids fitting the prompt
  to the dev split. For the keyphrase condition keep the original header (83 vs 75 pooled matches).

## Full-run projection (test split, not run)

| scorer | none | raw | shuffled | keyphrase | total |
|---|---|---|---|---|---|
| Qwen3-0.6B-Base | 0.05 h | 0.65 h | 0.65 h | 0.38 h | 1.74 h |
| Llama-3.2-1B | 0.11 h | 1.23 h | 1.23 h | 0.72 h | 3.30 h |

Total **5.3 hours**, including 0.24 h of KeyBERT extraction. That is 2,712 `none` passes and 17,702
passes each for raw, shuffled and keyphrase. The rates are those measured on the dev split: Qwen
7.5 passes/s and Llama 4.0 passes/s at N20 (mean 710–718 tokens).

## Open before the full run

1. **Duplicate triples.** 45 (reader, article) pairs in PENS have two different gold headlines from the
   same reader. 5 pairs are in the test split and none in dev. The current job builder assumes one
   triple per reader and article: it would show that reader's history twice and fail in
   `triple_table`. Options: keep the first headline, or score both as separate targets.
2. **The Llama-3.2-3B fallback** is downloaded (revision `13afe512`) but not triaged. All 1B scorers
   are at chance on dev too, so the fallback rule applies.
3. Peak MLX memory in `timing.json` is the most the whole process used (6.74 GB), not a per-model
   figure: the peak counter was not reset between models.
