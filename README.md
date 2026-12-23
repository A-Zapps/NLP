# Ancient Inscriptions: Latin restoration with Aeneas + Sanskrit baseline

Student-reference implementation of a two-part epigraphic pipeline:

1. **Latin inscriptions (Layers 0-7b):** restoration, attribution (province/date),
   parallel retrieval and plain-language add-ons using Google DeepMind's
   **Aeneas** model, compared with classical character n-gram and TF-IDF
   baselines.
2. **Sanskrit inscriptions (Layers 8-9):** a small grouped Sanskrit corpus
   (Siddham + DHARMA EpiDoc) and **our own** character n-gram baseline. It is
   **NOT Aeneas** and every Sanskrit result row is labelled
   `sanskrit_char_ngram (own model, NOT Aeneas)`.

Layers 10-13 add the analysis notebook (`analysis/experiments.ipynb`), a
three-page Streamlit app (`app.py`), tests and this documentation.

All work is local: no cloud services, no database, no paid APIs, no Redis or
Kafka. Results are saved as CSV files under `results/`.

## Headline results (all read from `results/*.csv`)

| Result | Value | Source |
| :--- | :--- | :--- |
| Latin Aeneas gap-span CER (mean, uncapped), known N=1..20 | 0.0500, 0.1967, 0.2340, 0.3060, 0.4860 | `results/restoration_comparison.csv` |
| Latin Aeneas exact match (headline), known N=1..20 | 0.95, 0.71, 0.61, 0.42, 0.10 | `results/restoration_comparison.csv` |
| Latin Aeneas exact match (headline), unknown N=1..20 | 0.86, 0.51, 0.35, 0.09, 0.02 | `results/restoration_comparison.csv` |
| Latin Aeneas median gap-span CER (headline), unknown N=1..20 | 0.0000, 0.0000, 0.4000, 0.8000, 0.7000 | `results/restoration_comparison.csv` |
| Latin Aeneas gap-span CER capped@1.0, unknown N=1..20 | 0.1400, 0.3667, 0.4620, 0.6990, 0.6805 | `results/restoration_comparison.csv` |
| Latin Aeneas gap-span CER (uncapped mean), unknown N=1..20 | 1.2100*, 1.1633*, 0.8580, 0.8190, 0.6805 | `results/restoration_comparison.csv` |
| Aeneas vs char n-gram (1,000 paired instances) | Exact match 10/10; median gap-span CER 10/10; capped@1.0 mean gap-span CER 10/10; uncapped mean gap-span CER 7/10 (baseline lower in unknown N=1, 3, 5*) | `results/restoration_comparison.csv` |
| Latin Aeneas whole-text CER (secondary), known N=1..20 | 0.0005, 0.0072, 0.0147, 0.0399, 0.1211 | `results/latin_restoration_enriched.csv` |
| Latin Aeneas whole-text CER (secondary), unknown N=1..20 | 0.0124, 0.0441, 0.0521, 0.0999, 0.1626 | `results/latin_restoration_enriched.csv` |
| Char n-gram perplexity on 100 held-out texts (orders 3-6) | 8.2005, 5.7064, 4.4761, 3.9563 | `results/perplexity_by_order.csv` |
| Per-inscription perplexity vs Aeneas CER | Pearson r=0.63, Spearman rho=0.49 | `analysis/experiments.ipynb` (from `baseline_perplexity.csv`) |
| Retrieval, 300 held-out queries, hit@1 / hit@5 / hit@20 | Aeneas 0.2967 / 0.5733 / 0.7267; TF-IDF 0.2767 / 0.4867 / 0.6733 | `results/retrieval_overall_300.csv` |
| Attribution, 300 held-out queries | province top-1 0.640, top-5 0.820; date mean error 14.22 y (median 0), in-range 0.570 | `results/attribution_summary_300.csv` |
| Religion keyword rules (NOT independent) | 49/50 = 0.98 agreement; fresh independent labels still pending | `results/religion_validation_summary_l7b.csv` |
| Sanskrit own model, whole-text CER N=1..20 (known) | 0.0006, 0.0034, 0.0065, 0.0152, 0.0290 | `results/sanskrit_restoration_summary.csv` |
| Sanskrit own model, gap-span CER N=1..20 (known / unknown) | 0.240..0.752 / 0.240..0.858 | `results/sanskrit_restoration_summary.csv` |
| Sanskrit perplexity (valid orders 3-6; test orders 3-6) | 8.4975, 5.729, 4.5629, 4.5413; 8.9007, 6.2983, 5.2899, 5.5177 | `results/sanskrit_perplexity_summary.csv` |
| Auto language detection on held-out damaged texts (final) | Latin 0.992 accuracy / 0.008 uncertain; Sanskrit 1.000 / 0.000 | `results/language_detection.csv` |

Recall@k is deliberately **not** a headline retrieval metric: the relevance
proxy marks thousands of training inscriptions relevant per query, so recall is
tiny and stays in the CSV only.

\* **Runaway fills (unknown-length gaps):** For unknown-length gaps, **exact
match** and **median gap-span CER** are the headlines (with per-instance CER
capped at `1.0` reported alongside). On unknown `N=1`, four Aeneas instances hit
the `unk_max_len=20` cap and dominate the uncapped mean (`1.2100` vs median
`0.0000`, capped@1.0 mean `0.1400`, exact match `0.86`):
`237713` (`gap_cer=20.0`), `250083` (`20.0`), `26100423` (`19.0`), and
`53701583` (`19.0`). The legacy whole-text-only comparison table is preserved
unchanged at `results/restoration_comparison_whole_text_only.csv`.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `app.py`, `ui_common.py`, `ui_experiments.py`, `ui_about.py` | Layer 12 Streamlit app (three pages); page 1 auto-detects gap type and language |
| `backend/` | Layer 3 Aeneas wrapper + cached loader, Layer 7 add-ons, Layer 11 `pipeline.py`, automatic detection `detect.py` |
| `baselines/` | Layer 5 char n-gram and TF-IDF retrieval baselines |
| `evaluation/` | Layer 4 benchmark/metrics, Layer 6 attribution/retrieval evaluation, Layer 7b checks |
| `sanskrit/` | Layer 8 EpiDoc parser + grouping/split, Layer 9 Sanskrit n-gram model |
| `scripts/` | Report/data-card builders, derived tables, notebook builder |
| `analysis/` | Layer 10 `experiments.ipynb` and generated figures (`analysis/figures/`) |
| `results/` | All result CSVs/JSONs, plus `results/sanskrit/` summaries and `results/cache/` fitted models |
| `data/` | Aeneas model/dataset files (not committed), local lookup CSVs, religion label sheets, Sanskrit corpus |
| `external/` | Clones of `predictingthepast` and DHARMA repos |
| `docs/` | Schema report, relevance definition, religion protocol, data card, model report, Layer 7b report, this project's report outline |
| `tests/` | JUnit-style pytest suite (unit + integration + Streamlit AppTest) |

## Requirements

- Python 3.12 (tested with 3.12.10 on Windows).
- JAX CPU only is sufficient. The Aeneas bundle loads in about 3 s and all
  reported runs were executed on CPU; no GPU was required.
- No PostgreSQL/Redis/Kafka is needed for this project.

## Install

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# bash:               source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the official Aeneas library from its repository:

```bash
git clone https://github.com/google-deepmind/predictingthepast external/predictingthepast
python -m pip install ./external/predictingthepast
```

## Data download

The large data files are not stored in version control.

### Aeneas / LED files (`data/`)

Download from the URLs in the official `predictingthepast` README:

```bash
mkdir -p data
curl -L -o data/aeneas_117149994_2.pkl https://storage.googleapis.com/ithaca-resources/models/aeneas_117149994_2.pkl
curl -L -o data/led.json https://storage.googleapis.com/ithaca-resources/models/led.json
curl -L -o data/led_emb_xid117149994.pkl https://storage.googleapis.com/ithaca-resources/models/led_emb_xid117149994.pkl
```

Expected sizes observed locally: checkpoint 145,662,103 bytes, `led.json`
62,464,288 bytes, embeddings 284,612,853 bytes. The small local files
(`data/province_to_country.csv`, `data/religion_*.{csv,json}`) are part of the
project and are already in `data/`.

### Sanskrit files

**Siddham** (Zenodo record 2574901, version `20190221`, licence CC BY-SA 4.0,
md5 `741d7331e6bdf2c58fefc26e5bfb6f59`):

```bash
mkdir -p data/sanskrit/siddham/20190221
curl -L -o data/sanskrit/siddham/Siddham_Texts_Archive_20190221.zip \
  "https://zenodo.org/api/records/2574901/files/Siddham%20Texts%20Archive%2020190221.zip/content"
# Verify: md5sum data/sanskrit/siddham/Siddham_Texts_Archive_20190221.zip
# Extract the 427 XML files so they sit directly in data/sanskrit/siddham/20190221/
```

**DHARMA** (GitHub org `erc-dharma`; record the exact commits):

```bash
mkdir -p external/dharma
git clone https://github.com/erc-dharma/tfb-maitraka-epigraphy external/dharma/tfb-maitraka-epigraphy
git -C external/dharma/tfb-maitraka-epigraphy checkout b7a8ff33acb59c187b05c10e0f99a5a83fa7e116
git clone https://github.com/erc-dharma/tfa-sii-epigraphy external/dharma/tfa-sii-epigraphy
git -C external/dharma/tfa-sii-epigraphy checkout ee6061138af736912ef91f1cfa5e7829999fd848
```

`tfb-licchavi-epigraphy` (commit `10d40ca26784d450537e01dc040cf9bb68293783`)
was inspected and excluded (1 XML, 0 edition divs). DHARMA XML headers state
CC BY-SA 4.0 while the repository `LICENCE.txt` states CC BY 4.0; both are
recorded per record and downstream use treats the stricter CC BY-SA 4.0 as
governing. No transliteration conversion is applied; source schemes are kept
unmixed.

## Reproduce every table

Run commands from the project root with the virtual environment active.
Commands that only read saved results are marked "fast"; model runs take
longer on CPU.

| Layer | Command | Main outputs |
| :--- | :--- | :--- |
| 3 | `python tests/test_model_wrapper.py` | smoke test: attribute, restore, find_parallels with one cached model load |
| 4 | `python evaluation/make_benchmark.py` | `results/latin_restoration.csv`, `latin_restoration_summary.csv`, `latin_benchmark_instances.csv`, `latin_restoration_config.json` (1,000 instances; long CPU run, supports `--resume`) |
| 5 | `python baselines/char_ngram.py` | `results/baseline_restoration.csv`, `baseline_perplexity.csv`, `perplexity_by_order.csv`, `restoration_comparison_whole_text_only.csv` (legacy default; does not overwrite Layer 14 `restoration_comparison.csv`), `results/cache/char_ngram.pkl` (`--rebuild` refits) |
| 6 | `python evaluation/attribution_eval.py` | `results/attribution_eval.csv`, `attribution_summary.csv` (100 queries) |
| 6 | `python baselines/tfidf_retrieval.py` | `results/cache/tfidf_char35*` (TF-IDF char 3-5 index on 144,265 training records) |
| 6 | `python evaluation/retrieval_eval.py` | `results/retrieval_overall.csv`, `retrieval_by_period.csv`, `retrieval_by_region.csv`, `retrieval_predictions.csv` (100 queries) |
| 7 | `python scripts/sample_for_religion_labeling.py` | `data/religion_50_unlabeled.json` |
| 7 | `python scripts/build_religion_validation.py` | `data/religion_validation_50.csv`, `results/religion_validation.csv`, `results/religion_validation_summary.csv` (AI-labelled, NOT independent) |
| 7b | `python scripts/layer7b_religion_report.py` | `results/religion_rules_frozen.json`, `religion_validation_summary_l7b.csv`, `religion_confusion_matrix.csv`, `religion_coverage.csv`, `data/religion_validation_fresh_50.csv` |
| 7b | `python evaluation/beam_width_check.py` | `results/aeneas_unknown_beam_subset.csv`, `aeneas_unknown_beam_summary.csv` |
| 7b | `python evaluation/attribution_eval.py --sample-size 300 --seed 42 --tag 300 --bootstrap-iterations 2000` | `results/attribution_eval_300.csv`, `attribution_summary_300.csv` |
| 7b | `python evaluation/retrieval_eval.py --sample-size 300 --seed 42 --tag 300 --bootstrap-iterations 2000` | `results/retrieval_overall_300.csv`, `retrieval_by_period_300.csv`, `retrieval_by_region_300.csv`, `retrieval_predictions_300.csv`, `retrieval_query_stats_300.csv` |
| 7b | `python evaluation/relevance_sensitivity.py` | `results/retrieval_sensitivity_margin50_300.csv` (sensitivity only) |
| 7b | `python evaluation/near_duplicates.py` | `results/near_duplicates_300.csv`, `near_duplicates_examples_300.csv`, `retrieval_near_duplicate_impact_300.csv` |
| 7b | `python scripts/layer7b_report.py` | regenerates `docs/layer7b_fixes.md` from CSVs |
| 7b | `python scripts/score_religion_validation.py --labels data/religion_validation_fresh_50.csv --tag fresh` | after a human fills `hand_label` in the fresh sheet: `results/religion_validation_fresh.csv`, `religion_validation_summary_fresh.csv` (not run yet: labels are blank) |
| 8 | `python sanskrit/parse_epidoc.py` | `data/sanskrit/sanskrit_parsed.jsonl`, `results/sanskrit/parse_summary.json` |
| 8 | `python sanskrit/group_and_split.py` | `results/sanskrit/sanskrit_group_examples.csv` (examples only; no split written) |
| 8 | `python scripts/make_grouping_proposal.py` | `docs/sanskrit_grouping_proposal.md` |
| 8 | `python sanskrit/group_and_split.py --confirm --seed 42` | `data/sanskrit/sanskrit_corpus.jsonl`, `results/sanskrit/sanskrit_split_summary.json` |
| 8 | `python scripts/make_sanskrit_data_card.py` | `docs/sanskrit_data_card.md` |
| 9 | `python sanskrit/train_ngram.py` (use `--rebuild` to refit the cache) | `results/sanskrit_restoration.csv`, `sanskrit_restoration_summary.csv`, `sanskrit_restoration_config.json`, `sanskrit_perplexity.csv`, `sanskrit_perplexity_summary.csv`, `results/cache/sanskrit_char_ngram.pkl` |
| 9 | `python scripts/make_sanskrit_model_report.py` | `docs/sanskrit_model_report.md` |
| 10 | `python scripts/prepare_experiment_tables.py` | `results/latin_restoration_enriched.csv`, `results/worst_restorations_20.csv` (no model re-run) |
| 10 | `python scripts/build_experiments_notebook.py` | `analysis/experiments.ipynb` (executed with outputs) and `analysis/figures/*.png` (no model re-run) |
| 11-12 | `streamlit run app.py` | three-page app: Restore & Analyze (gap type and language auto-detected on Analyze), Experiments, About |
| auto-detect | `python scripts/build_language_detector.py` | `results/cache/language_detector.pkl` - trigram language detector trained only on the train splits |
| auto-detect | `python scripts/evaluate_language_detection.py` | `results/language_detection.csv` - held-out Latin/Sanskrit damaged-benchmark detection accuracy, uncertain share and confusion counts by length bucket |
| 13 | `python -m pytest -q` | full test suite |
| 14 | `python scripts/compute_latin_gap_span_cer.py` | `results/latin_restoration_gap_span.csv`, `results/baseline_restoration_gap_span.csv`, `results/latin_restoration_gap_span_summary.csv`, backup `results/restoration_comparison_whole_text_only.csv`, rebuilt `results/restoration_comparison.csv` (no model re-run) |

Notes:
- `results/sanskrit/sanskrit_group_examples.csv` (written by `group_and_split.py`)
  and the inventory JSON/TXT files under `results/sanskrit/` are exploratory
  outputs from the Layer 8 inspection scripts; they are not needed to refit
  the model.
- Layer 8's grouping rule was confirmed by the user before the split was
  written: union-find on (A) copy-marker titles that differ only by copy
  markers, or (B) character 5-gram Jaccard >= 0.5 on the constituted text with
  `#` removed.
- The notable model runs are Layer 4 (1,000 Aeneas restorations, greedy
  `beam_width=1`, `unk_max_len=20`), Layer 6/7b retrieval (300 queries x 2
  systems x top-20), and the Layer 7b beam check (small paired subset). All
  other table/notebook steps are fast.

## Tests

Run the full suite:

```bash
python -m pytest -q
```

| Test file | Covers |
| :--- | :--- |
| `tests/test_evaluation_logic.py` | Levenshtein/CER/exact/top-k, seeded gap generator, held-out selection, date bins and date error, relevance rule, ranking metrics, query sampling and periods |
| `tests/test_leakage.py` | explicit asserts that Latin benchmark/baseline ids are in the held-out test split (`id % 10 == 3`) and never in char n-gram training (`id % 10 not in {3,4}`); retrieval predictions (300 and 100 runs) return no query or held-out items and only training-pool ids; `retrieve_ids` honours `exclude_id` and `include_test=False` |
| `tests/test_addons.py` | `predicted_sentence` bracketing, province-to-country table completeness/flags, transparent religion rules, validation sheet/scores |
| `tests/test_sanskrit_parse.py` | EpiDoc diplomatic vs constituted handling (gaps, supplied, choice/sic/corr, del/surplus, abbr/expan, breaks/notes), gap normalisation, no group in two splits |
| `tests/test_sanskrit_ngram.py` | fast LM matches reference probabilities, known/unknown gap rules (never told true length), normalisation, group split and train/test disjointness, results labelled own model NOT Aeneas, benchmark held-out only, perplexity rows for orders 3-6 |
| `tests/test_model_wrapper.py` | Standalone Layer 3 smoke script (`python tests/test_model_wrapper.py`, not a pytest test): `attribute`, `restore`, `find_parallels` with a single cached load |
| `tests/test_pipeline.py` | Layer 11 five required inputs (known gap, unknown gap, no gap, empty, invalid marker), input validation errors, approximate labels, top-3 restoration, training-pool parallels, single model load, optional Sanskrit mode labelled NOT Aeneas |
| `tests/test_app.py` | Layer 12 Streamlit `AppTest`: all three pages open without errors, no manual gap/language selectors, result section order on page 1, detected line, approximate labels, model loaded once across three analyses, friendly error boxes, Sanskrit mode label, uncertain-language fallback dropdown, invalid-gap block |
| `tests/test_detect.py` | Automatic detection unit tests: gap type none/known/unknown/mixed/invalid/empty for both languages, Latin/Sanskrit language detection, uncertain cases (short, weak evidence, conflict, unseen script), results CSV presence |
| `tests/test_demo_examples.py` | Five held-out demo examples: data integrity, dropdown fills only the text box, detectors reproduce each stored gap type, original text shown only for untouched examples |
| `tests/test_latin_gap_span.py` | Layer 14 Latin gap-span CER: prefix/suffix preservation checks, gap fill extraction edge cases, per-row agreement with benchmark CSVs, headline columns and CIs in `results/restoration_comparison.csv`, `DATA_LICENSES.md`, moved smoke JSONs, removed `desktop.ini` |

Note: the test suite loads the Aeneas model for the integration tests; the
latest local CPU run passed 82 tests in 62.83s (0:01:02).

## Limitations (summary)

- **Approximate outputs.** Country, religion, province and date are derived
  from machine-learning predictions or simple keyword rules, not scholarly
  verdicts. The existing religion validation (49/50) is **not independent**:
  the labels and the rules came from the same analyst who had seen the texts.
  A fresh hand-labelled sheet awaits human labels; rules are frozen in
  `results/religion_rules_frozen.json`.
- **Restoration.** Unknown-length restorations are capped at 20 characters and
  the main benchmark is greedy (`beam_width=1`). A small beam-width check
  (beams 1/3/5, n=20 per cell) lowers unknown-gap CER at every tested size,
  but 95% CIs overlap and exact-match rates are unchanged; greedy is
  conservative and stronger claims need a larger paired sample.
- **Whole-text CER depends on text length.** Sanskrit benchmark texts are much
  longer (95-4,135 chars, median 1,727) than Latin benchmark texts (50-750), so
  whole-text CER is not comparable across languages; gap-span CER is the fairer
  within-Sanskrit view. Sanskrit has only 25 test texts per cell.
- **Sanskrit is our own model, NOT Aeneas.** No Aeneas inference exists for
  Sanskrit. The optional Sanskrit neural model and DCS/SARIT pretraining were
  not run (no PyTorch; no licence verification/converter performed).
- **Small evaluation samples and proxy relevance.** Attribution/retrieval use
  seeded samples of 100/300 eligible held-out inscriptions. Relevance is a
  proxy (same province + overlapping date range), so recall@k stays in CSVs.
  A +/-50-year sensitivity check and a near-duplicate check (4/300 flagged,
  hit@5 changes by <=0.003) are reported separately. Aeneas has higher point
  estimates at every k, but 95% CIs for hit@k overlap at all k (and for
  precision@5); only precision@10 and precision@20 CIs are separate, so
  modest differences are not strong evidence.
- **Descriptive slices.** Period charts use only dated in-range benchmark
  inscriptions (48 of 100 texts); gap position buckets are unbalanced; the
  worst-20 list is a diagnostic short-text tail with single-analyst failure
  groups.
- **Automatic detection is a heuristic over two benchmark distributions.**
  Page 1 detects gap markers via the pipeline validators and language via a
  transparent character rule plus a train-only trigram classifier; short,
  weak-evidence, conflicting or unseen-script text returns `uncertain` and asks
  the user to choose the language instead of guessing. It was evaluated only on
  the held-out Latin/Sanskrit damaged benchmarks (Latin 0.992 accuracy, 0.008
  uncertain; Sanskrit 1.000, 0.000 uncertain); other languages, scripts and
  short plain-ASCII Sanskrit are untested. See `docs/language_detection.md`.
- **Data.** Siddham place/date metadata could not be recovered (headers are
  blank; no metadata spreadsheet in the verified record). Two malformed DHARMA
  XML files were skipped. DHARMA licence is ambiguous between in-file
  CC BY-SA 4.0 and repository CC BY 4.0; the stricter CC BY-SA 4.0 is treated
  as governing. See `docs/sanskrit_data_card.md` for measured counts.

## Licenses and citations

- **Aeneas:** Assael, Y., Sommerschield, T., Cooley, A., Pavlopoulos, J.,
  Shillingford, B., Herms, B., Suresh, P., Maynard, B., Grayston, J.,
  Wulgaert, R., Prag, J., Mullen, A., & Mohamed, S. (2025). *Contextualising
  ancient texts with generative neural networks.* Nature, 643(8073).
  Code: `https://github.com/google-deepmind/predictingthepast` (Apache 2.0;
  other materials CC BY 4.0).
- **LED (Latin Epigraphic Dataset):** distributed with `predictingthepast`;
  compiled from EDR (CC BY 4.0, Zenodo 3575495), EDH (CC BY-SA 4.0, Zenodo
  3575155) and EDCS_ETL (CC BY 4.0, Zenodo 7072337). It contains modified EDH
  data under CC BY-SA 4.0.
- **Siddham:** Balogh, D. (2019). *Siddham Epigraphic Archive - Texts in
  EpiDoc* [Data set, version 20190221]. Zenodo.
  `https://doi.org/10.5281/zenodo.2574901` (CC BY-SA 4.0).
- **DHARMA:** ERC-funded DHARMA project, GitHub organisation `erc-dharma`,
  repos `tfb-maitraka-epigraphy` and `tfa-sii-epigraphy` at the commits listed
  above (in-file CC BY-SA 4.0; repository LICENCE.txt CC BY 4.0; stricter
  CC BY-SA 4.0 treated as governing).

## Documentation index

- `docs/schema_report.md` - verified `led.json` schema, field/marker/split
  evidence and Layer 3 output shapes.
- `docs/relevance_definition.md` - user-confirmed retrieval relevance rule.
- `docs/religion_validation_protocol.md` - frozen-rules and fresh-labels
  protocol; `docs/layer7b_fixes.md` - Layer 7b report.
- `docs/sanskrit_data_card.md` - measured Sanskrit counts, licenses, grouping
  and split; `docs/sanskrit_grouping_proposal.md` - 10 example groups.
- `docs/sanskrit_model_report.md` - Layer 9 protocol, perplexity, restoration
  and skipped optional items.
- `docs/language_detection.md` - Page 1 automatic gap-type/language detection:
  inspection evidence, rules, classifier training, held-out evaluation and
  limits.
- `DATA_LICENSES.md` - dataset and code license summary, attribution and
  CC BY-SA 4.0 derived-data notice (mirrors `README.md`).
- `docs/report_outline.md` - report structure and the full list of assumptions
  and unverified items.
