# Sanskrit model report (Layer 9)

**Model label: `sanskrit_char_ngram (own model, NOT Aeneas)`.** This is our own classical character
n-gram language model. It is **not Aeneas**; Aeneas is a Latin
inscription model and was never applied to Sanskrit.

## Protocol

- Corpus: `data/sanskrit/sanskrit_corpus.jsonl` (Layer 8, seeded
  80/10/10 split by duplicate group; 0 groups in two splits).
- Training set: 405 usable `train`
  inscriptions, `#` gap markers replaced by spaces. Validation and
  test texts are never used for fitting.
- Model: interpolated add-k character n-gram (max order
  6, add_k=0.1,
  lam=0.7), reusing the Layer 5 `CharNgramLM` with
  cached prefix totals so probabilities are identical to the parent
  class (unit-tested).
- Orders scored on validation and test: [3, 4, 5, 6].
  Lowest validation perplexity: order 6
  (selection never looks at test).
- Restoration benchmark: held-out `test` texts that are usable and
  have no existing `#`, `_` or `?` marker
  (25 texts; 250
  instances). Gap sizes 1, 3, 5, 10, 20; gap types `known`
  (`'?' * N`) and `unknown` (`'#'`); seeded gap start (seed
  42, margin 10) identical
  for known and unknown, exactly as in the Latin Layer 4 protocol.
- Known-length gaps are filled greedily; unknown-length gaps pick
  the length in 1..20 maximising left-context plus right-window
  log-probability. The model is never told the true gap length.
- 95% CIs: percentile bootstrap, 2,000 resamples, seed 42
  (`evaluation/stats.py`).
- Every CSV row carries the `model` column above, i.e. the label
  `own model, NOT Aeneas`.

## Perplexity (orders 3-6, validation and test)

| split | order | inscriptions | characters | aggregate perplexity | mean inscription perplexity |
| :--- | ---: | ---: | ---: | ---: | ---: |
| valid | 3 | 48 | 60,972 | 8.4975 | 8.695 |
| valid | 4 | 48 | 60,972 | 5.729 | 6.1572 |
| valid | 5 | 48 | 60,972 | 4.5629 | 5.4578 |
| valid | 6 | 48 | 60,972 | 4.5413 | 6.1493 |
| test | 3 | 48 | 88,160 | 8.9007 | 9.0677 |
| test | 4 | 48 | 88,160 | 6.2983 | 6.8454 |
| test | 5 | 48 | 88,160 | 5.2899 | 6.4516 |
| test | 6 | 48 | 88,160 | 5.5177 | 7.6824 |

Per-inscription rows: 384 in
`results/sanskrit_perplexity.csv`. Order 6 is best on validation
and is used for restoration; on test, order 5 has lower aggregate
perplexity than order 6, so the model is slightly overfit to
validation (48 validation texts only).

## Restoration results (own model, NOT Aeneas)

Whole-text CER (same headline metric as the Latin benchmark):

| gap size | gap type | n | mean CER [95% CI] | median CER | exact match [95% CI] |
| ---: | :--- | ---: | :--- | ---: | :--- |
| 1 | known | 25 | 0.0006 [0.0001, 0.0014] | 0.0000 | 0.76 [0.60, 0.92] |
| 3 | known | 25 | 0.0034 [0.0010, 0.0065] | 0.0009 | 0.32 [0.16, 0.48] |
| 5 | known | 25 | 0.0065 [0.0024, 0.0119] | 0.0015 | 0.20 [0.08, 0.36] |
| 10 | known | 25 | 0.0152 [0.0065, 0.0265] | 0.0039 | 0.04 [0.00, 0.12] |
| 20 | known | 25 | 0.0290 [0.0133, 0.0493] | 0.0074 | 0.00 [0.00, 0.00] |
| 1 | unknown | 25 | 0.0006 [0.0001, 0.0014] | 0.0000 | 0.76 [0.60, 0.92] |
| 3 | unknown | 25 | 0.0036 [0.0013, 0.0067] | 0.0012 | 0.28 [0.12, 0.44] |
| 5 | unknown | 25 | 0.0074 [0.0031, 0.0130] | 0.0019 | 0.20 [0.08, 0.36] |
| 10 | unknown | 25 | 0.0152 [0.0070, 0.0257] | 0.0041 | 0.04 [0.00, 0.12] |
| 20 | unknown | 25 | 0.0304 [0.0150, 0.0501] | 0.0104 | 0.00 [0.00, 0.00] |

Gap-span CER (edit distance on the restored span divided by the
true gap length; comparable across text lengths):

| gap size | known gap-span CER [95% CI] | unknown gap-span CER [95% CI] | unknown fill-length exact rate | unknown mean fill-length error |
| ---: | :--- | :--- | ---: | ---: |
| 1 | 0.240 [0.080, 0.400] | 0.240 [0.080, 0.400] | 0.92 | 0.08 |
| 3 | 0.547 [0.387, 0.707] | 0.693 [0.480, 0.933] | 0.32 | 1.28 |
| 5 | 0.584 [0.440, 0.720] | 0.728 [0.544, 0.912] | 0.24 | 2.52 |
| 10 | 0.708 [0.608, 0.796] | 0.772 [0.672, 0.856] | 0.08 | 6.60 |
| 20 | 0.752 [0.680, 0.816] | 0.858 [0.812, 0.894] | 0.00 | 16.16 |

Reading: whole-text CER looks tiny (0.0006 to 0.0304) only because
Sanskrit benchmark texts are long (95-4,135 characters, median
1,727; CER divides edit distance by full text length). Gap-span CER
shows the actual difficulty: 0.24 at N=1 rising to 0.75 (known) /
0.86 (unknown) at N=20. Unknown-length gaps also frequently pick
the wrong length (fill-length exact rate falls from 0.92 at N=1 to
0.00 at N=20).

- Benchmark texts by source (rows): {'dharma_tfb-maitraka-epigraphy': 60, 'siddham_20190221': 190}.
- Known and unknown gaps share identical seeded positions, so their
  paired difference is meaningful, but n=25 per cell is small and
  the 95% CIs are wide.

## Optional items not done

- **Small neural model (`sanskrit/train_neural.py`)**: skipped. It
  is optional in the Layer 9 prompt, PyTorch is not installed in
  this environment, and the training split has only 405 usable
  inscriptions. No neural comparison is claimed.
- **Pretraining on literary Sanskrit (DCS / SARIT)**: skipped. It is
  optional; doing it responsibly needs live licence verification and
  an explicit transliteration converter, which was not performed.
  No external Sanskrit corpus was downloaded or used.

## Limitations

- Only 25 of the 48 usable test inscriptions qualify (no existing
  gap markers); per-cell n=25.
- Whole-text CER is not comparable to the Latin table because text
  lengths differ by an order of magnitude; use gap-span CER for a
  length-fair view.
- No comparison with Aeneas is possible: Aeneas is a Latin model.
- The model is a classical n-gram model trained on 405 inscriptions
  in the source transliteration scheme (IAST-like, kept unmixed).
- The optional neural and literary-pretraining comparisons were
  not run (see above).

## Files

- `sanskrit/ngram_lm.py`, `sanskrit/train_ngram.py`
- `tests/test_sanskrit_ngram.py`
- `results/sanskrit_perplexity.csv`
- `results/sanskrit_perplexity_summary.csv`
- `results/sanskrit_restoration.csv`
- `results/sanskrit_restoration_summary.csv`
- `results/sanskrit_restoration_config.json`
