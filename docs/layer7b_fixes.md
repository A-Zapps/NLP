# Layer 7b — tightening Layers 4–7

All new outputs are saved next to the old ones; no previous result
file was overwritten. Layer 0 rules are unchanged.

## 1. Religion validation independence

**Who labeled the 50 inscriptions?** The AI assistant (this coding
agent), not an independent human annotator. **Were the keyword rules
written/tuned after looking at those 50 inscriptions? Yes.** The
assistant read the 50 texts while writing `RELIGION_RULES` in
`backend/addons.py`. The reported 49/50 (0.98) is therefore
**optimistic and not an independent validation**; it is kept only as a
sanity check.

What was done:

- Rules frozen at `results/religion_rules_frozen.json`
  (`rules_sha256 =
  1141d5bd38dd9f714aa47da3d4c11ac7156d37333d4173171798d1fd5824d0c7`).
  They must not be edited after fresh labels are collected.
- Fresh 50 for the user to hand-label:
  `data/religion_validation_fresh_50.csv` (seed 2027, disjoint ids,
  labels blank). Protocol: `docs/religion_validation_protocol.md`.
- Score the fresh sheet (refuses blank/invalid labels):
  `python scripts/score_religion_validation.py --labels
  data/religion_validation_fresh_50.csv --tag fresh`

Existing (non-independent) per-class metrics
(`results/religion_validation_summary_l7b.csv`):

| label | n hand | n predicted | correct | recall | precision |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Traditional Roman | 18 | 18 | 18 | 1.0 | 1.0 |
| Christian | 6 | 5 | 5 | 0.8333 | 1.0 |
| Jewish | 0 | 0 | 0 | NA (0 hand labels) | NA (0 predicted) |
| Mithraic | 0 | 0 | 0 | NA (0 hand labels) | NA (0 predicted) |
| Isiac | 0 | 0 | 0 | NA (0 hand labels) | NA (0 predicted) |
| Unclear / not identifiable | 26 | 27 | 26 | 1.0 | 0.963 |
| overall | 50 | 50 | 49 | 0.98 | NA |

Confusion matrix (`results/religion_confusion_matrix.csv`):

| hand_label | predicted_label | count |
| :--- | :--- | ---: |
| Christian | Christian | 5 |
| Christian | Unclear / not identifiable | 1 |
| Traditional Roman | Traditional Roman | 18 |
| Unclear / not identifiable | Unclear / not identifiable | 26 |

Coverage (`results/religion_coverage.csv`): 27/50 predictions (54.0%) and 26/50 hand labels (52.0%) were `Unclear / not identifiable`. Jewish, Mithraic and Isiac had 0 hand
labels and 0 predictions, so their per-class recall/precision are
undefined (reported as NA, not 0).

## 2. Unknown-length fairness (char n-gram baseline)

**Confirmed:** the baseline is never told the true gap length.
`baselines/char_ngram.py::restore(damaged_text, gap_type)` receives only
the damaged text and gap type; the benchmark `gap_size` column is never
passed. Stopping rule for unknown-length gaps (`#`): greedily generate
a continuation character by character and score every candidate length
`k = 1..20` with
`log P(generated | left context) + log P(right window | prefix + generated)`,
where the right window is the first `order-1` characters after the gap;
keep the length with the highest score. There is no EOS rule and no
access to the hidden length.

**Beam-width check:** `evaluation/beam_width_check.py` re-ran a seeded
subset of 20 benchmark inscriptions (seed 7; gap sizes 3, 5, 10) on
identical damaged texts for beam widths 1 (the benchmark setting), 3
and 5. Files: `results/aeneas_unknown_beam_subset.csv`,
`results/aeneas_unknown_beam_summary.csv` (bootstrap 95% CI, 2,000
resamples).

| N | beam | n | mean CER | 95% CI | exact match |
| ---: | ---: | ---: | ---: | :--- | ---: |
| 3 | 1 | 20 | 0.0499 | [0.0136, 0.0947] | 0.50 |
| 3 | 3 | 20 | 0.0332 | [0.0094, 0.0723] | 0.50 |
| 3 | 5 | 20 | 0.0323 | [0.0094, 0.0694] | 0.50 |
| 5 | 1 | 20 | 0.0564 | [0.0204, 0.1033] | 0.30 |
| 5 | 3 | 20 | 0.0331 | [0.0141, 0.0628] | 0.30 |
| 5 | 5 | 20 | 0.0239 | [0.0134, 0.0358] | 0.30 |
| 10 | 1 | 20 | 0.0910 | [0.0535, 0.1315] | 0.20 |
| 10 | 3 | 20 | 0.0798 | [0.0448, 0.1207] | 0.20 |
| 10 | 5 | 20 | 0.0744 | [0.0428, 0.1114] | 0.20 |

Reading: on this paired subset, wider beams lower unknown-length CER at
every size (N=3 0.0499 -> 0.0323; N=5 0.0564 -> 0.0239; N=10 0.0910 ->
0.0744), but with n=20 per cell the 95% CIs overlap and exact-match
rates are unchanged. Greedy beam=1 is not flattering Aeneas here; if
anything it is conservative. The subset differs from the full 1,000-
instance benchmark, so these numbers supplement rather than replace the
Layer 4 table.

## 3. Retrieval reporting

- Headline metrics are now **hit@k** and **precision@k**; recall@k stays
  in the CSV only. Recall is tiny because the relevance proxy labels on
  average 3,485 training
  inscriptions as relevant per query (the user-confirmed rule: same
  `region_sub` and overlapping date range).
- Bootstrap 95% CIs (2,000 resamples, `evaluation/stats.py`).
- A 300-query run was added (same eligibility and seed 42; original
  100-query files untouched): `results/retrieval_overall_300.csv`,
  `retrieval_by_period_300.csv`, `retrieval_by_region_300.csv`,
  `retrieval_predictions_300.csv`, `retrieval_query_stats_300.csv`.
- Attribution was also extended to the same 300 queries:
  `results/attribution_eval_300.csv`, `results/attribution_summary_300.csv`.
- Mean query date-range width (300 queries):
  **84.2 years** (median 75, min 0, max 299).
- Sensitivity only: `evaluation/relevance_sensitivity.py` widens each
  query interval by +/-50 years and reuses the saved rankings:
  `results/retrieval_sensitivity_margin50_300.csv`. Primary rule stays
  strict overlap.

Retrieval, 300 queries (`results/retrieval_overall_300.csv`):

| k | system | hit@k [95% CI] | precision@k [95% CI] |
| ---: | :--- | :--- | :--- |
| 1 | aeneas_embedding | 0.2967 [0.2467, 0.3500] | 0.2967 [0.2467, 0.3500] |
| 5 | aeneas_embedding | 0.5733 [0.5167, 0.6300] | 0.2980 [0.2613, 0.3387] |
| 10 | aeneas_embedding | 0.6500 [0.5967, 0.7033] | 0.2893 [0.2543, 0.3257] |
| 20 | aeneas_embedding | 0.7267 [0.6767, 0.7733] | 0.2738 [0.2403, 0.3078] |
| 1 | tfidf_char35 | 0.2767 [0.2267, 0.3300] | 0.2767 [0.2267, 0.3300] |
| 5 | tfidf_char35 | 0.4867 [0.4300, 0.5433] | 0.2320 [0.1973, 0.2693] |
| 10 | tfidf_char35 | 0.5667 [0.5100, 0.6233] | 0.2140 [0.1820, 0.2473] |
| 20 | tfidf_char35 | 0.6733 [0.6200, 0.7267] | 0.2065 [0.1763, 0.2363] |

Sensitivity check, +/-50-year widened query intervals (same 300 queries):

| k | system | hit@k [95% CI] | precision@k [95% CI] |
| ---: | :--- | :--- | :--- |
| 1 | aeneas_embedding | 0.3533 [0.3000, 0.4100] | 0.3533 [0.3000, 0.4100] |
| 5 | aeneas_embedding | 0.6100 [0.5533, 0.6633] | 0.3493 [0.3086, 0.3907] |
| 10 | aeneas_embedding | 0.7033 [0.6532, 0.7533] | 0.3437 [0.3053, 0.3830] |
| 20 | aeneas_embedding | 0.7833 [0.7367, 0.8267] | 0.3273 [0.2900, 0.3642] |
| 1 | tfidf_char35 | 0.3200 [0.2667, 0.3733] | 0.3200 [0.2667, 0.3733] |
| 5 | tfidf_char35 | 0.5367 [0.4800, 0.5933] | 0.2747 [0.2373, 0.3134] |
| 10 | tfidf_char35 | 0.6133 [0.5567, 0.6667] | 0.2547 [0.2200, 0.2913] |
| 20 | tfidf_char35 | 0.7333 [0.6833, 0.7833] | 0.2443 [0.2118, 0.2777] |

Reading: Aeneas beats TF-IDF on both headline metrics at every k, but
the CIs overlap at k=1 (hit@1 0.2967 [0.2467, 0.3500] vs 0.2767
[0.2267, 0.3300]) and at k=20 for hit@20. The ±50-year sensitivity
widens relevance and lifts both systems, preserving the ordering; it is
not a headline result.

Attribution, 300 queries: province top-1 0.640 [0.587, 0.693], top-5 0.820 [0.773, 0.860]; date mean error 14.22 y [10.97, 17.94], median 0.00 y, in-range rate 0.570 [0.513, 0.623].

## 4. Near-duplicates

`evaluation/near_duplicates.py` flags a query if the training pool
contains a text with character 5-gram Jaccard >= 0.9 or an exactly equal
normalised text. Threshold justification: 0.9 catches copies and
transcription variants (one extra/missing character in a short text
already falls below 0.9 unless nearly identical) without flagging
ordinary formulaic parallels.

- Flagged: **4/300** queries (1.3%), of which 2 are exact normalised matches.
- Files: `results/near_duplicates_300.csv`,
  `results/near_duplicates_examples_300.csv`,
  `results/retrieval_near_duplicate_impact_300.csv`.

Top flagged pairs:

| query_id | candidate_id | Jaccard | exact | query preview |
| :--- | :--- | ---: | ---: | :--- |
| 271083 | 271067 | 1.000 | 1 | c sallustius c l thyrsus. in fr p xii in ag p xx. |
| 417793 | 500107 | 1.000 | 1 | priminiae augurinae vive priminius famulus patronus f c |
| 245953 | 245946 | 0.978 | 0 | lxxxxiii imp caesar divi nervae f nerva traianus aug germ dacic pont m |
| 76000033 | 53701259 | 0.966 | 0 | ii aur heraclae pat et fil f barb |

Retrieval with and without flagged queries (k=5):

| group | system | n | hit@5 | precision@5 |
| :--- | :--- | ---: | ---: | ---: |
| all | aeneas_embedding | 300 | 0.5733 | 0.2980 |
| all | tfidf_char35 | 300 | 0.4867 | 0.2320 |
| without_near_duplicates | aeneas_embedding | 296 | 0.5709 | 0.2966 |
| without_near_duplicates | tfidf_char35 | 296 | 0.4865 | 0.2311 |

Reading: removing the 4 flagged queries changes hit@5 by at most 0.003,
so near-duplicates do not drive the retrieval results.

## Files added or changed in Layer 7b

- Frozen rules and fresh sheet: `results/religion_rules_frozen.json`,
  `data/religion_validation_fresh_50.csv`,
  `results/religion_validation_summary_l7b.csv`,
  `results/religion_confusion_matrix.csv`,
  `results/religion_coverage.csv`.
- Scripts: `scripts/layer7b_religion_report.py`,
  `scripts/score_religion_validation.py`,
  `scripts/layer7b_report.py`,
  `evaluation/stats.py`, `evaluation/beam_width_check.py`,
  `evaluation/relevance_sensitivity.py`,
  `evaluation/near_duplicates.py`.
- Updated evaluators (new CIs / `--tag`): `evaluation/retrieval_eval.py`,
  `evaluation/attribution_eval.py`.
- Beam-width outputs: `results/aeneas_unknown_beam_subset.csv`,
  `results/aeneas_unknown_beam_summary.csv`.
- The original 100-query attribution/retrieval files were left as
  generated in Layer 6 (no CI columns); the new CI-bearing versions use
  the 300-query sample (seed 42) in the `*_300.csv` files.
