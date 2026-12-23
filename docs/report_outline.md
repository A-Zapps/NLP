# Report outline: Latin inscription restoration/attribution with Aeneas and a Sanskrit baseline

This outline mirrors the files in this repository. Every number quoted in the
final report must be read from the CSV/JSON files under `results/` (or the
figures generated from them in `analysis/figures/`).

## 1. Introduction

- Epigraphic restoration and contextualisation: damaged Latin inscriptions
  with known-length (`?`) and unknown-length (`#`) gaps.
- Goal: measure DeepMind Aeneas's restoration, attribution and parallel
  retrieval on held-out data; compare with classical baselines; expose
  approximate interpretations through a small Streamlit app.
- Second goal: build a small, legally verified Sanskrit corpus and a classical
  character n-gram restoration baseline, explicitly **not Aeneas**.
- Contributions: (1) reproducible held-out Latin benchmark and metrics with
  bootstrap CIs; (2) char n-gram and TF-IDF baselines; (3) approximate
  province-to-country, religion-rule and bracketed-sentence add-ons with
  disclosed independence caveats; (4) grouped Sanskrit corpus/data card and own
  n-gram baseline; (5) Layer 10 notebook, Layer 11 pipeline, Layer 12 app and
  Layer 13 tests/documentation.
- Scope: student-reference implementation; not a critical edition and not a
  scholarly verdict. All execution is local (CPU JAX, no cloud services).

## 2. Related work

- Aeneas / `predictingthepast`: Assael et al. (2025), *Contextualising ancient
  texts with generative neural networks*, Nature 643(8073); generative
  restoration, 62-way `region_sub` attribution, 160-bin date head and
  embedding-based parallel retrieval trained on LED.
- LED Latin Epigraphic Dataset: compiled from EDR (CC BY 4.0), EDH (CC BY-SA
  4.0) and EDCS_ETL (CC BY 4.0); see `docs/schema_report.md`.
- Classical character n-gram language modelling (interpolated add-k) and
  TF-IDF char n-gram retrieval as interpretable local baselines.
- EpiDoc TEI editions for Sanskrit: Siddham archive (Balogh, Zenodo 2574901)
  and DHARMA GitHub repositories (`erc-dharma`); diplomatic vs constituted
  readings.
- Note that Aeneas is a Latin/Greek model; no Sanskrit Aeneas result exists in
  this project.

## 3. Data

### 3.1 Latin (LED / Aeneas bundle)

- `data/led.json`: 180,205 records; fields documented in
  `docs/schema_report.md` (no `province`, `country`, `religion` or `split`
  field in the raw data).
- Official split rule verified in `train/dataloader.py` / `eval/inference.py`:
  `id % 10 == 3` test, `id % 10 == 4` valid, otherwise train. Counts: 17,990
  test, 17,950 valid, 144,265 train.
- Model files: checkpoint `aeneas_117149994_2.pkl`, `led.json`, retrieval
  embeddings `led_emb_xid117149994.pkl` (145,662,103 / 62,464,288 /
  284,612,853 bytes locally).
- Retrieval pool: `retrieval['emb_k']` has 144,196 training ids (all `id % 10`
  not in `{3,4}`); 69 training records lack embeddings and are masked out of
  TF-IDF so both systems rank the identical pool.
- Marker conventions: API input uses `?` = one missing character (known
  length) and `#` = unknown-length gap; corpus `-` and `_` are Aeneas's
  internal missing tokens (not API markers), and `?` in raw `led.json` is
  ordinary punctuation removed by the filter. See `docs/schema_report.md`.
- Benchmark sample (`evaluation/make_benchmark.py`): 100 held-out inscriptions
  (seed 42) with no existing `-`/`_`/`#`, normalised length 50-750, gap sizes
  1/3/5/10/20, both gap types, same seeded gap position for known/unknown,
  `CONTEXT_MARGIN=10`; 1,000 instances (`results/latin_benchmark_instances.csv`).
- Evaluation query samples (`evaluation/query_sampling.py`): seed 42, eligible
  held-out test records with non-null `region_sub`, valid dates
  (`-800 <= date_min <= date_max < 800`), clean text length 25-767; 100-query
  run and 300-query rerun share eligibility/sampling logic. Period bins defined
  by date-range midpoint (four periods).
- Date metadata: 94,010 records have non-null dates, 93,913 model-valid; 19
  inverted date pairs exist in `led.json`.

### 3.2 Sanskrit (`docs/sanskrit_data_card.md`)

- Siddham: Zenodo record 2574901, latest version `20190221` (`index: 6,
  is_last: true`), CC BY-SA 4.0; 427 XML files; dummy TEI headers; no metadata
  spreadsheet, so place/date metadata are null.
- DHARMA: `tfb-maitraka-epigraphy` @ `b7a8ff33...` (177 XML, 88 unique
  Sanskrit idnos after duplicate handling), `tfa-sii-epigraphy` @
  `ee606113...` (198 XML, 3 `san-Latn` edition divs); `tfb-licchavi-epigraphy`
  @ `10d40ca2...` inspected/excluded. Licence discrepancy: XML headers
  CC BY-SA 4.0 vs repository LICENCE.txt CC BY 4.0; stricter CC BY-SA 4.0
  treated as governing.
- Parser (`sanskrit/parse_epidoc.py`, lxml): prefers
  `workflow-output/editedxml/` over `xml-provisional/`; 2 malformed XML files
  skipped and reported; language filter edition `div` `xml:lang` starting with
  `san` (one typo `san-Ltn` accepted); source transliteration kept unmixed.
- Diplomatic vs constituted readings documented in `docs/sanskrit_data_card.md`
  (e.g. `choice(sic,corr)`, `supplied`, `unclear`, `del`, `surplus`, `add`,
  `gap -> '#'`, `abbr`/`expan`, break/note handling).
- Grouping rule (user-confirmed): union-find on copy-marker title rule OR
  character 5-gram Jaccard >= 0.5 on constituted text with `#` removed; 503
  groups for 518 texts, 10 multi-text groups covering 25 texts. Split: seeded
  group-wise 80/10/10 (`--seed 42`): 416/52/50 texts, 403/50/50 groups, 0
  groups in multiple splits; 501 usable texts (>=40 non-gap chars and gap
  marker ratio <=0.2), stored in `metadata.usable`.

## 4. Method

### 4.1 Aeneas wrapper (Layer 3) and Latin evaluation (Layers 4-6)

- `backend/model_loader.py` loads the bundle once (`functools.lru_cache`);
  `backend/aeneas_api.py` wraps official `inference.attribute`, `restore` and
  `contextualize` plus `restore_fast` (no saliency), `attribute_scores` (one
  forward pass, no gradients) and `retrieve_ids` (integer dataset ids).
- Restoration metrics (`evaluation/metrics.py`): **headline** (Layer 14)
  gap-span CER (`edit_distance(gap_truth, fill) / len(gap_truth)`) and exact
  match, with predicted fill extracted via `split_damaged_text` /
  `extract_gap_fill` using prefix/suffix lengths from `damaged_text` (asserting
  both sides are preserved verbatim; 0 failures across 1,000 Aeneas + 1,000
  char n-gram rows); **secondary** whole-text CER (Levenshtein / reference
  length) and top-k match. `latin_restoration.csv` and `baseline_restoration.csv`
  remain untouched; `scripts/compute_latin_gap_span_cer.py` writes
  `results/latin_restoration_gap_span.csv`,
  `results/baseline_restoration_gap_span.csv`,
  `results/latin_restoration_gap_span_summary.csv`, preserves the original
  comparison at `results/restoration_comparison_whole_text_only.csv`, and
  rebuilds `results/restoration_comparison.csv`.
- Layer 4 benchmark runs greedy beam search (`beam_width=1`) with
  `unk_max_len=20`.
- Layer 5 char n-gram (`baselines/char_ngram.py`): interpolated add-k,
  max order 6, active order 5, `add_k=0.1`, `lam=0.7`; trained only on
  `id % 10 not in {3,4}` (144,265 training inscriptions); unknown-gap stopping
  rule picks generated length k=1..20 maximising left-context log-probability
  plus log-probability of the first `order-1` right-context characters; the
  baseline is never given the true gap length. Perplexity reported per order
  and per inscription (`results/perplexity_by_order.csv`,
  `results/baseline_perplexity.csv`).
- Layer 6 relevance (user-confirmed): candidate relevant iff same `region_sub`
  and overlapping `[date_min, date_max]`; candidates from training pool only,
  query excluded from ranking. Headline metrics: hit@k and precision@k;
  recall@k kept in CSV only because the proxy labels thousands of candidates
  per query. Date error: 0 inside true `[date_min, date_max]`, else interval
  distance; predicted year = expected value of 160-bin softmax over bin centres
  `-795, -785, ..., 795` (from `-800 + 10*i + 5`), mode year reported
  separately.

### 4.2 Add-ons (Layer 7) and pipeline/app (Layers 11-12)

- `predicted_sentence`: brackets restored spans in `[square brackets]` with
  prefix `Approximate restored text:`.
- `province_to_country`: reviewable 62-province CSV
  (`data/province_to_country.csv`) with `clear`/`ambiguous` status; every
  result labelled approximate.
- `religion`: transparent regex keyword rules in `backend/addons.py`, returning
  label, matched keywords, rule description and caveat; rules frozen in
  `results/religion_rules_frozen.json`
  (`sha256=1141d5bd38dd9f714aa47da3d4c11ac7156d37333d4173171798d1fd5824d0c7`).
- `backend/pipeline.py::analyze(text, gap_type)` uses only the Layer 3 wrapper
  and Layer 7 add-ons: validates input (non-empty, allowed characters/gap
  markers matching gap type, Latin length 25-767 after cleaning), runs top-3
  restoration (beam width 3, unknown cap 20), attribution, training-pool
  parallels (`include_test=False`), add-ons; returns a dict with `country`,
  `religion`, `restoration`, `province`, `date`, `parallels`,
  `predicted_sentence`; errors return `ok=False` with clear messages and never
  crash. Optional Sanskrit mode (`language="sanskrit"`) runs the Layer 9 own
  n-gram model, restores a single gap, and labels itself
  `sanskrit_char_ngram (own model, NOT Aeneas)`; attribution/parallels are not
  available in that mode.
- `app.py` (Streamlit): sidebar pages `Restore & Analyze`, `Experiments`,
  `About`; `@st.cache_resource` wraps the bundle loader so the model is loaded
  once per process; spinner + friendly error boxes; page 1 displays Country,
  Religion, Restoration (top 3), Province, Date, Parallels, Predicted sentence
  in that order; page 2 reads tables from `results/*.csv` and shows Layer 10
  figures with limitation notes; page 3 documents method, limitations,
  licenses and citations, plus automatic detection accuracy read from
  `results/language_detection.csv`.
- `backend/detect.py` (automatic detection, Page 1): no manual gap-type or
  model/language selectors. On Analyze, `detect_gap_type_detail` reuses the
  pipeline validators (`?` = known, `#` = unknown, mixed/unsupported = invalid)
  and `detect_language` returns `latin`/`sanskrit`/`uncertain` from a
  transparent train-split character rule (Sanskrit transliteration characters
  vs Latin-only `q`/`z`) plus a character trigram log-likelihood-ratio
  classifier trained only on the train splits (`results/cache/
  language_detector.pkl`), with short/coverage/margin guards returning
  `uncertain`. Page 1 shows `Detected: <language>, <gap>` above the result;
  `invalid` gap markers or `uncertain` language block the model with a short
  explanation, and only `uncertain` offers a small `Choose the language`
  dropdown so the user can continue. "Load an example" fills only the text box;
  the detectors reproduce each stored gap type. Details and held-out evaluation:
  `docs/language_detection.md`, `results/language_detection.csv`.

### 4.3 Sanskrit model (Layer 9)

- `sanskrit/ngram_lm.py`: `FastCharNgramLM` (cached prefix totals, unit-tested
  to match `CharNgramLM` probabilities); `SANSKRIT_MODEL_LABEL =
  "sanskrit_char_ngram (own model, NOT Aeneas)"`.
- Training: 405 usable `train` texts with `#` replaced by spaces; validation
  and test never used for fitting; orders 3-6 scored on valid and test; order 6
  selected by lowest validation perplexity (4.5413); restoration uses selected
  order, `add_k=0.1`, `lam=0.7`, max gap length 20.
- Benchmark: usable `test` rows with no `#`, `_` or `?` -> 25 texts x 5 gap
  sizes x 2 gap types = 250 instances; hyphens `-` are legitimate compound
  separators and were not excluded. Same seeded gap start for known/unknown.
- Metrics: whole-text CER (headline for protocol parity) and secondary
  length-fair `gap_cer` = edit distance on restored span / true gap length;
  unknown gap fill-length error and exact rate; 95% percentile bootstrap CIs
  (2,000 resamples, seed 42).
- Optional items explicitly skipped: small neural model
  (`sanskrit/train_neural.py` not written; PyTorch absent; only 405 training
  texts) and DCS/SARIT literary-Sanskrit pretraining (licence verification and
  explicit transliteration converter not performed; no external Sanskrit corpus
  used).

## 5. Experiments

1. **Layer 4 Latin benchmark** (`evaluation/make_benchmark.py`): 100 held-out
   texts, 1,000 instances, seed 42, beam 1, unknown cap 20.
2. **Layer 5 baseline** (`baselines/char_ngram.py`): char n-gram orders 3-6,
   perplexity on 100 benchmark texts, restoration on identical damaged texts;
   `restoration_comparison.csv` pairs both systems.
3. **Layer 6 attribution/retrieval** (`evaluation/attribution_eval.py`,
   `evaluation/retrieval_eval.py`): 100-query sample then 300-query rerun
   (seed 42, 2,000 bootstrap iterations); TF-IDF char 3-5 index on 144,265
   training records masked to the 144,196-id Aeneas pool; both systems ranked
   against query-excluded training pool; hit@k, precision@k, recall@k in CSV.
4. **Layer 7 religion validation** (`scripts/build_religion_validation.py`):
   50 held-out texts (seed 2026) labelled by the assistant, rules transparent;
   later frozen and a disjoint fresh 50 (seed 2027) prepared for human labels
   (`scripts/score_religion_validation.py`).
5. **Layer 7b checks**:
   - beam-width check: 20 benchmark ids (seed 7), gap sizes 3/5/10, beam widths
     1/3/5, paired damaged texts (`results/aeneas_unknown_beam_summary.csv`);
   - retrieval/attribution 300-query rerun with CIs (`*_300.csv`);
   - +/-50-year query-interval sensitivity (sensitivity only, not headline);
   - near-duplicate queries (char 5-gram Jaccard >= 0.9 or exact normalised
     match against training pool) and retrieval with/without flagged queries;
   - mean query date-range width (84.24 years, median 75, min 0, max 299).
6. **Layer 8 parsing/grouping/split**: `sanskrit/parse_epidoc.py`,
   `sanskrit/group_and_split.py` (examples then `--confirm --seed 42`),
   `scripts/make_sanskrit_data_card.py`.
7. **Layer 9 Sanskrit training/evaluation**: `sanskrit/train_ngram.py`
   (perplexity orders 3-6; 250 restoration instances; summaries).
8. **Layer 10 analysis**: `scripts/prepare_experiment_tables.py` derives
   `results/latin_restoration_enriched.csv` (period via `period_of` from
   `data/led.json`, gap position fraction and thirds bucket, per-inscription
   order-5 perplexity joined from `baseline_perplexity.csv`, 0 missing) and
   `results/worst_restorations_20.csv` (top 20 by CER with deterministic
   tie-break; manually reviewed `primary_group`/`tags`). Then
   `scripts/build_experiments_notebook.py` executes `analysis/experiments.ipynb`
   top-to-bottom via nbclient and writes nine PNG figures under
   `analysis/figures/`.
9. **Layer 11-13 + auto-detection**: five pipeline test inputs, Streamlit
   AppTest pages (including selector removal, detected line, uncertain
   fallback and invalid-gap block), detector unit tests, example-detection
   tests, single-model-load check, leakage/pool assertions, full pytest suite.
   `scripts/build_language_detector.py` fits the train-only trigram cache;
   `scripts/evaluate_language_detection.py` writes
   `results/language_detection.csv` on held-out damaged benchmark texts.
10. **Layer 14 fixes:** `evaluation/metrics.py` adds `split_damaged_text`,
    `extract_gap_fill` and `gap_span_cer`;
    `scripts/compute_latin_gap_span_cer.py` computes Latin gap-span CER and
    exact match with 95% bootstrap CIs (2,000 resamples, seed 42) for both
    Aeneas and char n-gram next to the untouched source CSVs, backs up the
    legacy comparison table to `results/restoration_comparison_whole_text_only.csv`,
    and rebuilds `results/restoration_comparison.csv`; `analysis/experiments.ipynb`
    adds headline figures `10`–`12` (12 PNGs total); `DATA_LICENSES.md`
    documents source licenses from `README.md`; root-level `attribute.json`,
    `restore.json` and `contextualize.json` moved to `results/smoke/`;
    `data/sanskrit/siddham/20190221/desktop.ini` removed; full pytest suite
    run from a clean copy.

## 6. Results

All tables/charts are in `results/`, `analysis/experiments.ipynb` and
`analysis/figures/`; quote from these files only.

- **Latin restoration (Aeneas, greedy, Layer 14 / 14b headlines):**
  (`results/restoration_comparison.csv`; 95% bootstrap CIs, 2,000 resamples,
  seed 42; 0 prefix/suffix preservation failures across all 2,000 paired rows):
  - **Unknown-length headlines — exact match / median gap-span CER (N=1/3/5/10/20):**
    exact match `0.86` / `0.51` / `0.35` / `0.09` / `0.02`; median gap-span CER
    `0.0000` / `0.0000` / `0.4000` / `0.8000` / `0.7000`.
  - **Unknown-length capped@1.0 mean gap-span CER:** `0.1400` [0.0700, 0.2100] /
    `0.3667` [0.2833, 0.4533] / `0.4620` [0.3840, 0.5481] / `0.6990`
    [0.6340, 0.7640] / `0.6805` [0.6365, 0.7235].
  - **Unknown-length uncapped mean gap-span CER:** `1.2100` [0.4900, 2.0605] /
    `1.1633` [0.7532, 1.5668] / `0.8580` [0.6300, 1.0980] / `0.8190`
    [0.7270, 0.9160] / `0.6805` [0.6365, 0.7235].
  - **Runaway fills (unknown N=1):** four Aeneas instances hit the
    `unk_max_len=20` cap: `237713` (`gap_cer=20.0`), `250083` (`20.0`),
    `26100423` (`19.0`), and `53701583` (`19.0`).
  - **Known-length gap-span CER (N=1/3/5/10/20):** `0.0500` [0.0100, 0.1000] /
    `0.1967` [0.1300, 0.2667] / `0.2340` [0.1679, 0.3040] / `0.3060`
    [0.2460, 0.3700] / `0.4860` [0.4360, 0.5330]; exact match `0.95` / `0.71` /
    `0.61` / `0.42` / `0.10`; median `0.0000` / `0.0000` / `0.0000` / `0.2000` /
    `0.5250`.
  - **Secondary whole-text CER (legacy view):** known-length `0.0005` / `0.0072`
    / `0.0147` / `0.0399` / `0.1211`; unknown-length `0.0124` / `0.0441` /
    `0.0521` / `0.0999` / `0.1626` (`results/latin_restoration_summary.csv` /
    enriched CSV).
- **Gap position and period:** descriptive charts from enriched CSV; position
  buckets unbalanced; period chart covers dated in-range texts only (48 of 100
  texts, 480 of 1,000 instances); 52 undated texts excluded.
- **Perplexity vs Aeneas error:** 100 inscriptions joined; Pearson r=0.63
  (p=2.19e-12), Spearman rho=0.49 (p=2.31e-07); scatter + OLS visual guide
  (notebook Chart 4). Order-5 perplexity on 100 texts = 4.4761; orders 3-6 =
  8.2005 / 5.7064 / 4.4761 / 3.9563 (`results/perplexity_by_order.csv`).
- **Aeneas vs char n-gram (Layer 14 / 14b gap-span comparisons):**
  - On **exact match**, Aeneas beats char n-gram in **10/10** cells (known
    N=1..20: `0.95/0.71/0.61/0.42/0.10` vs `0.47/0.20/0.05/0.01/0.00`; unknown:
    `0.86/0.51/0.35/0.09/0.02` vs `0.46/0.16/0.03/0.01/0.00`).
  - On **median gap-span CER**, Aeneas beats char n-gram in **10/10** cells
    (unknown N=1..20: `0.0000/0.0000/0.4000/0.8000/0.7000` vs
    `1.0000/0.6667/0.8000/0.9000/0.9000`).
  - On **capped@1.0 mean gap-span CER**, Aeneas is lower in **10/10** cells
    with non-overlapping 95% CIs on every cell.
  - On **uncapped mean gap-span CER**, Aeneas is lower in **7/10** cells (all 5
    known cells + unknown N=10/20); char n-gram is lower in **3 unknown cells**
    due to runaway fills: N=1 (`1.1700` vs `1.2100`), N=3 (`0.7267` vs
    `1.1633`), N=5 (`0.7360` vs `0.8580`).
  - Legacy secondary **whole-text CER** only
    (`results/restoration_comparison_whole_text_only.csv`, superseded by
    gap-span metrics above): Aeneas lower in 7/10 cells; baseline lower in
    unknown N=3 (`0.0275` vs `0.0441`), N=5 (`0.0447` vs `0.0521`), N=10
    (`0.0986` vs `0.0999`).
- **Retrieval (300 queries, headline hit@k / precision@k):** hit@1/5/10/20
  Aeneas 0.2967 / 0.5733 / 0.6500 / 0.7267; TF-IDF 0.2767 / 0.4867 / 0.5667 /
  0.6733; precision@5 Aeneas 0.2980 vs TF-IDF 0.2320
  (`results/retrieval_overall_300.csv`). Hit@k 95% CIs overlap at every k and
  precision@5 CIs barely overlap; precision@10 and precision@20 CIs are
  separate. ±50-year sensitivity lifts both systems and preserves ordering;
  near-duplicate check: 4/300 flagged (1.3%, 2 exact normalised matches),
  hit@5 Aeneas 0.5733 -> 0.5709, TF-IDF 0.4867 -> 0.4865.
- **Attribution (300 queries):** province top-1 0.640 [0.587, 0.693], top-5
  0.820 [0.773, 0.860]; date mean error 14.22 y [10.97, 17.94], median 0,
  in-range 0.570 [0.513, 0.623] (`results/attribution_summary_300.csv`).
- **Religion (non-independent):** overall 49/50 = 0.98; Traditional Roman
  18/18 recall 1.0 precision 1.0; Christian 6 hand / 5 predicted, recall
  0.8333 precision 1.0; Unclear 26 hand / 27 predicted, recall 1.0 precision
  0.963; Jewish/Mithraic/Isiac 0 hand / 0 predicted (NA). Coverage 27/50 =
  54% predicted unclear, 26/50 hand unclear. Fresh labels not yet scored.
- **Beam-width check:** N=3 0.0499/0.0332/0.0323, N=5 0.0564/0.0331/0.0239,
  N=10 0.0910/0.0798/0.0744 for beam 1/3/5 (n=20 per cell); CIs overlap,
  exact-match rates unchanged; greedy is conservative.
- **Worst 20 restorations:** all very short texts (50-61 chars), 17 unknown /
  3 known gaps (check `results/worst_restorations_20.csv`); manual primary
  groups: abbreviations 9, formulae 5, proper names 4, very short text 2;
  grouped context printed in notebook Section 6.
- **Sanskrit (own model, NOT Aeneas):** perplexity valid 8.4975 / 5.729 /
  4.5629 / 4.5413 and test 8.9007 / 6.2983 / 5.2899 / 5.5177 for orders 3-6
  (order 6 selected on validation; order 5 slightly better on test, noting
  slight validation overfit on 48 texts). Whole-text CER known/unknown
  0.000645/0.000645 (N=1), 0.003360/0.003629 (N=3), 0.006501/0.007449 (N=5),
  0.015164/0.015179 (N=10), 0.028989/0.030395 (N=20); gap-span CER known
  0.240/0.547/0.584/0.708/0.752 and unknown 0.240/0.693/0.728/0.772/0.858;
  unknown fill-length exact rate 0.92/0.32/0.24/0.08/0.00 (n=25 per cell).
  Benchmark sources: 190 Siddham rows, 60 Maitraka rows; no SII row.
  Never present these as Aeneas results; there is no Aeneas comparison.
- **Charts:** twelve figures under `analysis/figures/` (9 original figures
  `01`–`09` plus 3 Layer 14 headline figures `10_latin_known_vs_unknown_gap_span_cer.png`,
  `11_latin_aeneas_vs_ngram_gap_span_cer.png`,
  `12_latin_exact_match_aeneas_vs_ngram.png`) with title, axis labels, one-line
  takeaway and limitation note in the notebook.

## 7. Limitations

- Approximate nature of country, religion, province and date; keyword religion
  rules and non-independent first 50 labels; coverage/zero-support classes.
- Whole-text CER is length-dependent; Latin vs Sanskrit whole-text CER not
  comparable (Latin 50-750 normalised chars; Sanskrit 95-4,135, median 1,727);
  gap-span CER reported for Sanskrit.
- Small samples: 100/300 Latin queries, 20 per beam-check cell, 25 Sanskrit
  test texts per cell, 48 valid/test Sanskrit texts for perplexity; wide CIs.
- Greedy beam=1 and unknown cap 20 in the main benchmark; wider beams lower
  unknown CER on the small subset but CIs overlap and exact match unchanged;
  unknown-length comparisons may change with beam width.
- Relevance proxy marks thousands of candidates relevant, so recall is tiny;
  +/-50-year sensitivity is not a headline result; 4/300 near-duplicates
  flagged with a Jaccard threshold heuristic.
- Period slices exclude 52 undated benchmark texts and are confounded with
  length/style; position buckets unbalanced; per-inscription rows correlated.
- Worst-20 tail is diagnostic (short texts and unknown gaps dominate); failure
  groups are single-analyst qualitative labels.
- Sanskrit dataset: Siddham metadata null; 2 malformed DHARMA XML skipped;
  licence discrepancy (stricter CC BY-SA 4.0 assumed); optional neural model
  and DCS/SARIT pretraining not done; no Aeneas Sanskrit inference.
- App/pipeline: Sanskrit mode is restoration-only; input allow-list rejects
  other punctuation; model outputs are suggestions, not critical editions.

## 8. Conclusion

- Aeneas is strong on held-out Latin restoration (near-zero CER for small
  known gaps) and moderately reliable for approximate province/date attribution
  and retrieval; char n-gram and TF-IDF baselines are competitive in some
  unknown-length restoration cells and cheaper, while Aeneas has higher
  point estimates for hit@k and precision@k at every k (hit@k CIs overlap at
  all k; only precision@10/20 CIs are separate).
- The transparent add-ons and the app make uncertainty visible; the religion
  validation is explicitly not independent until the fresh 50 are labelled.
- The Sanskrit work delivers a verified, grouped corpus and a clearly labelled
  own n-gram baseline; gap-span CER shows the real difficulty hidden by
  whole-text CER on long texts.
- Next steps: human-label the fresh religion sheet and score with frozen rules;
  if desired, run the optional Sanskrit neural/pretraining comparisons under
  verified licences; extend query samples for tighter CIs.

## Assumptions (explicit)

1. Official Latin split: `id % 10 == 3` test, `id % 10 == 4` valid, otherwise
   train (verified in official code; used everywhere, including leakage
   asserts).
2. API gap markers are `?` (known-length run) and `#` (unknown-length); corpus
   `-`/`_` are internal missing tokens, not API markers; raw `?` in `led.json`
   is punctuation removed by the filter.
3. Benchmark eligibility: held-out test split, no existing `-`/`_`/`#`,
   normalised length 50-750, seeded sample 100 (seed 42), gap sizes
   1/3/5/10/20, both gap types, seeded gap start with margin 10, same start for
   known/unknown; main run greedy beam=1, unknown cap 20.
4. Char n-gram baseline: interpolated add-k, max order 6, active order 5,
   add_k=0.1, lam=0.7, trained only on `id % 10 not in {3,4}`; unknown-gap
   stopping rule = argmax over k=1..20 of left-context logprob + logprob of
   first `order-1` right-context chars; never given true gap length.
5. Relevance rule (user-confirmed): same `region_sub` and inclusive overlapping
   date intervals; training pool candidates only; query excluded; retrieval
   headline metrics hit@k and precision@k (recall@k CSV only).
6. Retrieval pools: Aeneas `retrieval['emb_k']` = 144,196 training ids; TF-IDF
   index built on 144,265 training records with 69 non-embedded records masked
   out so both systems rank the same pool.
7. Date prediction = expected value of 160-bin softmax over centres -795.
   -795+10*i ... 795 (last bin unknown/out-of-range); date error = 0 inside the
   true interval, else interval distance; mode year reported separately.
8. Religion keyword rules are transparent regexes; first 50 labels were assigned
   by the assistant after viewing the texts (non-independent); rules frozen at
   the recorded sha256 and not edited after fresh labels are collected.
9. Province-to-country lookup is a manually curated reviewable table of 62
   provinces with `clear`/`ambiguous` status; all outputs approximate.
10. `predicted_sentence` brackets restored spans in square brackets and uses
    the prefix `Approximate restored text:`.
11. Sanskrit sources: Siddham Zenodo 2574901 version 20190221 (latest, CC BY-SA
    4.0); DHARMA repos at the recorded commits; edition `div` `xml:lang`
    starting with `san` (typo `san-Ltn` accepted); prefer
    `workflow-output/editedxml/` over `xml-provisional/`; source
    transliteration kept unmixed; 2 malformed XML skipped; stricter CC BY-SA
    4.0 treated as governing for the DHARMA licence discrepancy; `tfb-licchavi`
    excluded.
12. EpiDoc constituted/diplomatic rules as documented in
    `docs/sanskrit_data_card.md` (first alternative for `choice(unclear x2/3)`,
    `gap -> '#'` one marker regardless of quantity, etc.); Siddham place/date
    metadata remain null.
13. Sanskrit grouping rule (user-confirmed): union-find on (A) titles differing
    only by copy markers, or (B) char 5-gram Jaccard >= 0.5 on constituted text
    with `#` removed; identical generic titles are not merged; seeded 80/10/10
    group split (seed 42).
14. Sanskrit usable = >=40 non-gap chars and gap-marker ratio <=0.2 (stored in
    `metadata.usable`); training uses usable train texts with `#` -> spaces;
    benchmark uses usable test rows with no `#`, `_`, `?` (25 texts; 250
    instances); `-` is a legitimate compound separator and is not excluded.
15. Sanskrit model order selected only on validation perplexity (order 6);
    gap-span CER added as length-fair secondary metric; optional neural model
    and DCS/SARIT pretraining skipped and documented.
16. Layer 10 derived tables add only joins/computations from existing results
    and `data/led.json`: period via `period_of` (midpoint bins) with undated
    texts placed in "Undated / out-of-range" for non-period charts and excluded
    from the period chart; gap position `gap_start / text_length` bucketed into
    thirds; per-inscription perplexity from `baseline_perplexity.csv` (0
    missing); worst-20 ranked by CER descending with deterministic tie-break
    and single-analyst manual failure groups.
17. Layer 11/12 pipeline cleaning: lowercase, strip accents, collapse
    whitespace; Latin length 25-767 after cleaning; characters limited to
    Aeneas's Latin alphabet plus `.`, `0`, space, `?`, `#`; Sanskrit mode
    allows Unicode letters/marks/digits, spaces, selected punctuation, `-`,
    and restores exactly one gap.
18. Layer 7b checks: beam widths 1/3/5 on paired subset (20 ids, seed 7, gap
    sizes 3/5/10); near-duplicate flag = char 5-gram Jaccard >= 0.9 or exact
    normalised text match against training pool; +/-50-year sensitivity widens
    query intervals only for the sensitivity table, not the headline rule.
19. All Aeneas runs use CPU JAX (no GPU/CUDA on Windows); timings are
    hardware-dependent and not used for scientific claims.
20. Automatic detection: gap status is accepted only when exactly one of
    `none`/`known`/`unknown` is accepted by the real Latin/Sanskrit pipeline
    validators; language signal sets come from train-split character
    differences (Sanskrit transliteration set incl. `j`, Latin-only `q`/`z`);
    shared-character text uses a trigram log-likelihood ratio with add-k=0.5
    trained only on the train splits, guarded by >=25 non-space chars,
    >=0.5 trigram coverage and |score|>=2.0, otherwise `uncertain` (never
    forced). Evaluation uses damaged held-out benchmark texts of both
    languages; `uncertain` counts as not correct for accuracy and is also
    reported separately.
21. Layer 14 gap-span extraction: assumes `prediction = prefix + fill + suffix`
    where `prefix` and `suffix` are taken directly from `damaged_text` around
    its single `?` run (known) or `#` (unknown); both sides are asserted
    verbatim (0 failures observed across all 1,000 Aeneas + 1,000 char n-gram
    rows). Gap-span CER is `edit_distance(gap_truth, fill) / len(gap_truth)`;
    bootstrap CIs use 2,000 resamples and seed 42 (`evaluation/stats.py`).
    Original whole-text-only comparison table is preserved at
    `results/restoration_comparison_whole_text_only.csv`.
22. `DATA_LICENSES.md` mirrors only what is documented in `README.md`; no
    additional legal interpretation is claimed. Root-level smoke outputs
    (`attribute.json`, `restore.json`, `contextualize.json`) were moved to
    `results/smoke/` and `data/sanskrit/siddham/20190221/desktop.ini` deleted.

## Unverified items (do not overclaim)

- **Fresh independent religion validation is not done:** `hand_label` cells in
  `data/religion_validation_fresh_50.csv` are blank; the 49/50 (0.98) figure
  is optimistic and non-independent. Jewish, Mithraic and Isiac have 0 hand
  labels and 0 predictions (metrics NA).
- **Siddham place/date metadata** could not be recovered (blank headers, no
  metadata spreadsheet in the verified Zenodo record); any place/date statement
  for Siddham records is unverified/null.
- **DHARMA licence discrepancy** is unresolved legally: in-file CC BY-SA 4.0
  vs repository LICENCE.txt CC BY 4.0; the stricter CC BY-SA 4.0 assumption is
  a conservative engineering choice, not legal advice.
- **Two malformed DHARMA XML files** were skipped, not repaired; their content
  is not represented in counts. `tfb-licchavi-epigraphy` excluded after
  inspection. `tfa-sii-epigraphy` has only 3 Sanskrit edition divs and
  `<foreign>` elements lack `xml:lang`.
- **Optional Sanskrit neural model** (`sanskrit/train_neural.py`) and
  **DCS/SARIT literary-Sanskrit pretraining** were not run; no neural or
  pretrained Sanskrit comparison exists. No external Sanskrit corpus was
  downloaded or used.
- **Unknown-length beam sensitivity** was tested only on a 20-id paired subset
  (seed 7) for N=3/5/10 and beams 1/3/5, with overlapping 95% CIs and unchanged
  exact-match rates. Wider beams/caps or other subsets may change unknown-length
  comparisons; the main benchmark remains greedy beam=1 with cap 20.
- **Attribution/retrieval generalisation** is limited to seeded eligible
  held-out samples (100 and 300 queries), not a random sample of all
  inscriptions; the +/-50-year sensitivity and near-duplicate threshold
  (Jaccard >= 0.9) are heuristic checks, and retrieval relevance is a proxy
  labelling thousands of candidates per query (recall tiny, not headline).
- **Period analysis** uses only dated in-range benchmark inscriptions (48/100
  texts, 480/1,000 rows); the undated 52 texts are excluded. Period and
  position comparisons are descriptive; per-inscription rows are correlated.
- **Worst-20 analysis** is a diagnostic short-text tail; failure-group labels
  are single-analyst qualitative judgments; ties in CER broken
  deterministically by id/gap size/gap type.
- **Perplexity-CER correlation** (Pearson 0.63 / Spearman 0.49) is descriptive,
  not causal; per-inscription CER averages correlated gap instances and
  perplexity comes from the classical n-gram, not Aeneas's language model.
- **Latin vs Sanskrit whole-text CER is not comparable** (different models,
  languages, scripts, text-length distributions and sample sizes); no Aeneas
  Sanskrit inference was run. Sanskrit order 6 selected on validation has
  slightly worse test aggregate perplexity than order 5 (5.5177 vs 5.2899),
  suggesting mild validation overfit with only 48 validation texts.
- **Automatic language detection** was evaluated only on the held-out damaged
  Latin and Sanskrit benchmarks (Latin 0.992 accuracy / 0.008 uncertain;
  Sanskrit 1.000 / 0.000; rule-only Latin 0.368 / 0.632 uncertain; no
  cross-language errors). It was not evaluated on other languages/scripts, on
  Devanagari, or on plain-ASCII Sanskrit without diacritics; Latin benchmark
  texts are mostly <250 chars while Sanskrit texts are mostly >=1,000, so
  per-length buckets are unbalanced. Confidence values are heuristic, not
  calibrated probabilities; the 8 uncertain Latin rows (all <100 chars) are
  deliberately not guessed.
- **UI/pipeline behaviour** was verified with Streamlit AppTest and direct test
  calls in the local CPU environment, not on every browser/OS combination;
  model runtime, output scores and approximate labels are model-dependent and
  not scholarly verdicts. Note: the workspace now has a local git repository
  (pushed to `https://github.com/A-Zapps/NLP.git`), though no CI workflow is
  configured.
- **Layer 14 gap-span outliers:** mean gap-span CER on short unknown-length
  gaps (`N=1`, `N=3`) is strongly skewed by a handful of runaway length-20
  fills; median gap-span CER and exact match should always be read alongside
  the mean. Capping/penalising runaway fills or re-running with larger beam
  widths on all 1,000 instances was not done in Layer 14.
