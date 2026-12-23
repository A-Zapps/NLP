# Automatic gap-type and language detection (Page 1)

Page 1 of the Streamlit app no longer has "Gap type" or "Model / language"
selectors. When the user presses **Analyze**, `backend/detect.py` detects both
from the input text, the app shows a read-only line above the result (for
example `Detected: Latin, unknown-length gap`), and the detected values are
passed to the existing `backend/pipeline.py` functions. The pipeline, model
loader, Experiments page and the "Load an example" behaviour for Pages 2-3 are
unchanged; "Load an example" now only fills the text box.

## Inspection findings (from real code and training data)

- `backend/pipeline.py` uses the same gap markers for Latin and Sanskrit:
  `?` runs for a known-length gap, `#` for an unknown-length gap.
  `_check_gap_type` raises `Text contains both '?' and '#'; use only one gap
  type.` when mixed; `validate_latin_input` allows
  `LATIN_ALLOWED = set("abcdefghiklmnopqrstuvxyz .0?#")`, length 25-767 after
  stripping accents/lowercasing/collapsing whitespace; `validate_sanskrit_input`
  accepts Unicode letters/marks/digits/spaces plus
  `SANSKRIT_ALLOWED_PUNCTUATION = set(" .-'’:;|/()[]{}+·?#")` and requires a
  single `?` run or single `#` in Sanskrit mode.
- Corpus confirmation: `sanskrit/train_ngram.py` writes known gaps as
  `"?" * gap_size` and unknown gaps as `"#"`; in the Sanskrit corpus `#` occurs
  in 171/416 train and 24/50 test texts, `?` in 3/416 train and 0/50 test texts,
  and `-` occurs in 342/416 train and 36/50 test texts (legitimate compound
  separator, not an error marker). The Sanskrit language model replaces `#`
  with spaces (`sanskrit/ngram_lm.py`).
- Latin train split (`data/led.json`, `id % 10 not in {3,4}`, 144,265 records):
  normalised text has 28 characters ` -._abcdefghiklmnopqrstuvxyz`; raw text has
  57 characters; only non-ASCII raw character is `·`; no `j` or `w`.
- Sanskrit train split (`data/sanskrit/sanskrit_corpus.jsonl`, `split ==
  "train"`, 416 texts; the 405 usable train texts have the same 99 distinct
  characters): 99 raw characters, including transliteration diacritics
  (`ā ī ū ṛ ṝ ḷ ḻ ṣ ṭ ḍ ṇ ṃ ḥ ṅ ñ ś ḫ ṁ ẖ`, combining ring below), `j`, digits,
  punctuation and a few corpus-noise characters (Cyrillic `а е о`, `¬`, `ü`,
  `í`, ...).
- Held-out test splits: all 50/50 Sanskrit test texts contain at least one
  Sanskrit transliteration character; 250/250 Sanskrit damaged benchmark rows
  do too, and 0/250 contain `q`/`z`. Latin held-out test has 17,990 texts; 10
  contain any non-ASCII character (`·` only) and 5,467 contain `q`/`z` after
  normalisation. In the damaged Latin benchmark, 368/1,000 rows (39/100 unique
  texts) contain `q`/`z`; 0/1,000 contain Sanskrit diacritics or characters
  outside the Latin alphabet plus `?`/`#`.

## Implemented rules (`backend/detect.py`)

### Gap type: `detect_gap_type(text)`

Returns `"none" | "known" | "unknown" | "invalid"`; `detect_gap_type_detail`
also returns a clear message for invalid input. It does not duplicate the
pipeline's rules: it calls `validate_latin_input` and `validate_sanskrit_input`
for each of `none`, `known`, `unknown` and accepts a status only when exactly
one candidate is accepted. If nothing is accepted, the status is `invalid` and
the message comes from the validators (for example the both-`?`-and-`#`
message, unsupported-character message, or empty-text message).

### Language: `detect_language(text) -> (label, confidence, reason)`

Labels are `latin`, `sanskrit` or `uncertain`, with a transparent reason string.

1. Empty text, or fewer than 25 non-space characters after removing `?`/`#`,
   returns `uncertain` (too short).
2. Character rule based on the train splits:
   - Sanskrit transliteration signal set (22 characters; lowercase after
     lowercasing the input): `j ñ ā ī ś ū ̥ ḍ ḥ ḫ ḷ ḻ ṁ ṃ ṅ ṇ ṛ ṝ ṟ ṣ ṭ ẖ`.
     If present (and no Latin signal) -> `sanskrit`.
   - Latin-only letters (normalised Latin train alphabet minus Sanskrit train
     alphabet): `q`, `z`. If present (and no Sanskrit signal) -> `latin`.
   - Both signal sets present -> `uncertain` (conflicting evidence).
3. Otherwise (shared plain-ASCII characters only), a character trigram
   Naive-Bayes-style log-likelihood ratio is used, trained **only** on the train
   splits:
   - Latin: normalised `data/led.json` records with `id % 10 not in {3,4}`
     (144,265 texts, 12,906,281 trigrams, 12,483 distinct).
   - Sanskrit: `split == "train"` texts (416 texts, 645,981 trigrams, 11,432
     distinct).
   - Gap markers `?`/`#` are mapped to spaces, whitespace collapsed, text
     lowercased; one space is padded on each side; trigrams extracted.
   - Add-k smoothing with k=0.5 over the joint 20,325-trigram vocabulary; score
     = mean per-trigram log(P_latin / P_sanskrit).
   - Unseen-trigram coverage below 0.5 -> `uncertain`.
   - Score magnitude below 2.0 -> `uncertain`; otherwise `latin` (positive) or
     `sanskrit` (negative). The reported confidence is 1/(1+exp(-score)) or the
     Latin signal default 0.95 / Sanskrit 0.85+0.02*char_count capped at 0.99;
     it is a heuristic score, **not** a calibrated probability.
   - The model cache is `results/cache/language_detector.pkl`, built by
     `scripts/build_language_detector.py`; if the cache is missing, shared-
     character text returns `uncertain` rather than guessing.

The validation and test splits are never read by the cache builder. Plain
ASCII text is not automatically forced to one language: short, weak-evidence,
unseen-script or conflicting text returns `uncertain`; plain-ASCII Latin with
strong n-gram evidence (for example `dis manibus sacrum h?? monumentum ...`)
is labelled `latin`. This is intentional: the Latin alphabet has no diacritics,
so a rule requiring unique characters alone would leave 63.2% of damaged Latin
benchmark instances `uncertain`.

## Evaluation on held-out damaged texts

`scripts/evaluate_language_detection.py` evaluates on texts damaged the same
way as the project benchmarks:

- Latin: `results/latin_benchmark_instances.csv` - 1,000 damaged instances
  from 100 held-out ids (`id % 10 == 3`), lengths 31-695 (median 76), gap sizes
  1/3/5/10/20, known and unknown gaps.
- Sanskrit: `results/sanskrit_restoration.csv` - 250 damaged instances from 25
  held-out test texts, lengths 76-4,135 (median 1,727), gap sizes
  1/3/5/10/20, known and unknown gaps.

The evaluated methods are the character-rule-only baseline
(`use_classifier=False`) and the final detector (rule + trigram classifier).
"Accuracy" counts `uncertain` as not correct; "decided accuracy" is accuracy
over non-uncertain predictions; "uncertain share" is the share of `uncertain`
outputs. Results are saved to `results/language_detection.csv`.

### Overall

| Method | True language | n | Predicted Latin / Sanskrit / uncertain | Accuracy | Decided accuracy | Uncertain share |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| Character rule only | Latin | 1,000 | 368 / 0 / 632 | 0.368 | 1.000 | 0.632 |
| Character rule only | Sanskrit | 250 | 0 / 250 / 0 | 1.000 | 1.000 | 0.000 |
| Final (rule + n-gram) | Latin | 1,000 | 992 / 0 / 8 | 0.992 | 1.000 | 0.008 |
| Final (rule + n-gram) | Sanskrit | 250 | 0 / 250 / 0 | 1.000 | 1.000 | 0.000 |

Confusion matrix (final detector; rows = true, columns = predicted):

| True \ Predicted | Latin | Sanskrit | Uncertain |
| :--- | ---: | ---: | ---: |
| Latin | 992 | 0 | 8 |
| Sanskrit | 0 | 250 | 0 |

Rule-only confusion has 368 Latin correct, 632 Latin uncertain, 0 Latin->Sanskrit,
250 Sanskrit correct; there are no cross-language errors in either method.

### By text length (final detector)

| True language | Length bucket | n | Accuracy | Uncertain share |
| :--- | :--- | ---: | ---: | ---: |
| Latin | <100 | 648 | 0.988 | 0.012 |
| Latin | 100-249 | 312 | 1.000 | 0.000 |
| Latin | 250-499 | 30 | 1.000 | 0.000 |
| Latin | 500-999 | 10 | 1.000 | 0.000 |
| Sanskrit | <100 | 10 | 1.000 | 0.000 |
| Sanskrit | 100-249 | 30 | 1.000 | 0.000 |
| Sanskrit | 250-499 | 11 | 1.000 | 0.000 |
| Sanskrit | 500-999 | 29 | 1.000 | 0.000 |
| Sanskrit | >=1000 | 170 | 1.000 | 0.000 |

Rule-only Latin by length: <100 173/648 correct (0.267, 475 uncertain),
100-249 165/312 (0.529), 250-499 20/30 (0.667), 500-999 10/10 (1.000);
rule-only Sanskrit is 1.000 in every occupied bucket. All eight final uncertain
Latin rows are in the <100 bucket. The complete per-bucket rows, including
predicted counts for Latin/Sanskrit/uncertain, are in
`results/language_detection.csv`.

## Limits (do not overclaim)

- **Only two languages and benchmark-like damage were evaluated.** The
  detector was not evaluated on other languages, Devanagari/other scripts, or
  on intact/undamaged texts beyond spot checks; Latin and Sanskrit benchmark
  lengths are very different (Latin mostly <250 chars, Sanskrit mostly >=1,000),
  so per-length rows are not equally powered across buckets.
- **Sanskrit evaluation is easy for the character rule** because every held-out
  damaged Sanskrit text contains transliteration diacritics and `j`. Short
  plain-ASCII Sanskrit transliteration without diacritics may be `uncertain` or
  even mislabelled if it strongly resembles Latin trigrams; no such benchmark
  exists in this project.
- **Latin evaluation depends on the n-gram classifier.** The rule-only method
  leaves 63.2% of damaged Latin instances uncertain; the classifier resolves
  624 of those 632, leaving 8 uncertain (all <100 chars). This was measured on
  the training-distribution held-out benchmark, not on arbitrary user text.
- **Uncertainty is a safety guard, not a calibrated probability.** Scores and
  confidence values are heuristic; the 8 uncertain Latin rows are intentionally
  not guessed. An `uncertain` result blocks model execution and offers a manual
  "Choose the language" dropdown so the user can continue.
- **Gap-type status is only as broad as the validators.** Sanskrit accepts a
  much wider character set and has no minimum length, while Latin requires
  25-767 cleaned characters; therefore a short Latin-looking text with a valid
  marker can be `known`/`unknown` at the gap stage and later fail Latin
  validation if the user manually chooses Latin. Mixed `?`/`#`, unsupported
  symbols and empty text are rejected before any model runs.
- **The classifier cache is a local pickle built from the train splits.** It
  must be rebuilt with `scripts/build_language_detector.py` if the train data
  change; it is not downloaded.

## Reproduce

```bash
python scripts/build_language_detector.py
python scripts/evaluate_language_detection.py
python -m pytest tests/test_detect.py tests/test_app.py tests/test_demo_examples.py -q
```
