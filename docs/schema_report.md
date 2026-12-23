# Schema Report — `led.json`, Input Format, and Aeneas Outputs (Layer 2)

Project root: `ancient-inscriptions/`
Inspected files:
- `data/led.json` (62,464,288 bytes) — downloaded from the URL in the official README
- `external/predictingthepast/example_input.txt`
- `external/predictingthepast/inference_example.py`
- `external/predictingthepast/predictingthepast/eval/inference.py`
- `external/predictingthepast/predictingthepast/util/{alphabet,text,dates,region_names}.py`
- `external/predictingthepast/train/{dataloader.py,config_latin.py}`
- `data/aeneas_117149994_2.pkl` (checkpoint, inspected for `region_map`)
- Smoke-test outputs (moved to `results/smoke/` in Layer 14): `results/smoke/restore.json`, `results/smoke/attribute.json`, `results/smoke/contextualize.json`

All numbers below are **measured** by loading the real files; quoted code is copied from the cloned repository.

---

## 1. `led.json` top-level structure and fields

**Top-level type:** JSON array (`list`), **180,205 records**, each a JSON object (`dict`).

All 180,205 records were scanned. No record has a field outside this table.

| Field | Type | Present in N records | Null / empty | Example value |
| :--- | :--- | ---: | ---: | :--- |
| `id` | `int` | 180,205 | 0 | `251446` (unique; 0 duplicates) |
| `record_number` | `str` | 180,205 | 0 | `"HD010001"` |
| `date_min` | `int` or `null` | 180,205 | 86,195 null | `171` |
| `date_max` | `int` or `null` | 180,205 | 86,195 null | `230` |
| `text` | `str` | 180,205 | 0 empty | `"M Aurelio Commodo Antonino Aug Pio Fel Germ max_trib pot VIII _ M Au_ Ma_ sevir August idem qq et quinquenn corporis lenucular traiectus Luculli"` |
| `region_sub` | `str` or `null` | 180,205 | 1,907 null | `"Latium et Campania"` |
| `region_main` | `str` or `null` | 180,205 | 105,173 null | `"Ostia"` |
| `ids_alt` | `dict` | 180,205 | 34,971 non-empty | `{"trismegistos_id": 261491}` (only key ever seen: `trismegistos_id`) |
| `partner_link` | `str` or `null` | 127,582 | 52,660 null (plus 52,623 absent) | `"http://db.edcs.eu/epigr/partner.php?s_language=en&param=A22171"` |
| `object_type` | `str` or `null` | 87,594 | 18,615 null (plus 92,611 absent) | `"stele"` |
| `inscription_type` | `str` or `null` | 87,594 | 12,988 null (plus 92,611 absent) | `"epitaph"` |
| `monument_type` | `str` or `null` | 87,594 | 53,586 null (plus 92,611 absent) | `"stele"` |

Raw first record (`led.json[0]`):

```json
{"id": 251446, "record_number": "HD010001", "date_min": null, "date_max": null, "object_type": null, "inscription_type": null, "monument_type": null, "text": "M Aurelio Commodo Antonino Aug Pio Fel Germ max_trib pot VIII _ M Au_ Ma_ sevir August idem qq et quinquenn corporis lenucular traiectus Luculli", "region_sub": "Latium et Campania", "region_main": "Ostia", "ids_alt": {}}
```

Note: there is **no** field literally called `province`, `country`, `religion`, `split`, `train`, `valid`, or `test`.

---

## 2. Text, region/province, date range, and split labels

### 2.1 Text field
- The text field is `text` (`str` in all 180,205 records).
- It uses `_` and `-` as the model's internal gap markers (see Section 3.3).
- No text contains a newline (0 records).

### 2.2 Province / region fields
- **`region_sub` = the model's province/region target.** 62 distinct non-null values, e.g. `Roma` (48,131), `Africa Proconsularis` (18,670), `Numidia` (12,868), `Latium et Campania` (12,473), `Hispania citerior` (6,948).
- All 62 distinct non-null `region_sub` values are present in the checkpoint's `region_map['names']` (62 entries); `region_name_filter()` left every observed value unchanged (verified: 0 values remapped, 62 distinct before and after filtering).
- **`region_main` = finer locality name**, 2,068 distinct non-null values, e.g. `Roma` (19,614), `Salonae` (2,533), `Ostia` (1,677). It is not used by Aeneas's 62-way location head or by `contextualize` location IDs.
- **There is no country field and no religion field** in `led.json`.

Evidence from `inference.py` lines 531-533 (retrieval uses `region_sub`):

```python
if 'region_sub' in d and d['region_sub'] is not None:
  region_sub_name = region_names.region_name_filter(d['region_sub'])
  location_ids.append(region_map['names_inv'][region_sub_name])
```

Checkpoint mapping (from `data/aeneas_117149994_2.pkl`):
- keys: `['model_config', 'params', 'alphabet', 'region_map']`
- `region_map['names']`: 62 entries, starting `['Achaia', 'Aegyptus', 'Aemilia', 'Africa Proconsularis', ...]`
- `region_map['names'][31] == 'Germania superior'`

### 2.3 Date range
- `date_min` and `date_max` are present together: both non-null in **94,010 / 180,205** records (52.2%), both null in 86,195.
- Observed min/max across non-null pairs: **-675 to 1998**.
- **19 records** have `date_min > date_max` (checked over all 94,010 dated pairs).
- Training code (`train/dataloader.py` lines 463-469) only marks a record as date-available if:

```python
sample['date_min'] is not None
and sample['date_max'] is not None
and int(sample['date_min']) <= int(sample['date_max'])
and int(sample['date_min']) >= config.date_min
and int(sample['date_max']) < config.date_max
```

  with `date_min = -800`, `date_max = 800` (`config_latin.py`). **93,913** records satisfy this strict rule (vs 94,010 non-null pairs).
- The model returns 160 date scores (`output_date: 160`), interval 10 years (`date_interval=10`, `date_bins=160`). From `predictingthepast/util/dates.py` line 35-36, the year for bin `i` is `-800 + i*10 + 5` (bin centers -795, -785, ..., 795). Bin index 159 is also the "unknown / out-of-range" bin in `date_to_bin()` / `date_range_to_dist()`. On our smoke-test output, `year_scores` summed to 1.0 and argmax index 101 corresponds to `-800 + 101*10 + 5 = 215`.

### 2.4 Train / validation / test split
**There is NO split field in `led.json` records.** The record keys are only those listed in Section 1.

However, the official repository defines a deterministic split from `id % 10` in two places:

`train/dataloader.py` lines 162-174:

```python
def should_process_sample(sample_id, mode, allow_list=None):
  last_digit = sample_id % 10
  ...
    if mode == 'test' and last_digit == 3:
      return True
    elif mode == 'valid' and last_digit == 4:
      return True
    elif mode == 'train' and last_digit not in (3, 4):
      return True
```

`train/dataloader.py` line 698: `# Last digit 3 -> test, 4 -> valid, the rest are the training set`

`predictingthepast/eval/inference.py` lines 606-610 (retrieval embeddings exclude test/valid from the default retrieval pool):

```python
retrieval['emb_k'] = np.array(
    [k for k in retrieval['emb_k_all'] if k % 10 not in [3, 4]],
    dtype=np.int32,
)
```

Measured counts using that rule on `data/led.json`:

| Split | Rule on `id` | Records |
| :--- | :--- | ---: |
| train | `id % 10 not in {3, 4}` | 144,265 |
| valid | `id % 10 == 4` | 17,950 |
| test | `id % 10 == 3` | 17,990 |

So: **no stored split label; the real held-out definition used by the authors' code is `id % 10 == 3` (test) / `== 4` (valid).** For our evaluation, `id % 10 == 3` is the held-out test set (17,990 records, never used in training).

---

## 3. Text-length distribution and existing damage markers

### 3.1 Length distribution (characters, all 180,205 texts)

| Statistic | Characters |
| :--- | ---: |
| min | 25 |
| p25 | 37 |
| median | 56 |
| mean | 89.5 |
| p75 | 90 |
| p90 | 148 |
| p99 | 509 |
| max | 167,173 |

- All texts have length >= 25 (the model's `MIN_TEXT_LEN = 25` in `inference.py` line 190).
- Held-out test (17,990 records): min 25, median 56, max 21,096. 10,264 test texts have length >= 50; 7,726 have length 25–49; 94 have length >= 750; 92 have length >= 768.
- Note: `inference_example.py` (lines 115-119) enforces `50 <= len(input_text) <= 750`, while `inference.py::_prepare_text` only rejects `< 25` and `>= 768` (`TEXT_LEN = 768`). This difference matters when choosing benchmark texts (Layer 4).

### 3.2 Raw character counts in `led.json` texts

| Character | Texts containing it | Total occurrences |
| :--- | ---: | ---: |
| `#` | 0 | 0 |
| `?` | 2,228 | 3,059 |
| `-` | 13,015 | 67,390 |
| `_` | 34,723 | 114,770 |
| `-` or `_` | 37,195 (20.6% of 180,205) | — |

- **`#` never occurs in `led.json`.**
- **`?` in `led.json` is ordinary punctuation, not a gap marker.** Examples: `"-? Carvili-- L l _ sibi..."`, `"f? Theodori"`. The Latin filter strips it during training: `LatinAlphabet.filter()` in `util/alphabet.py` line 214: `t = re.sub(r'[!,;?\·]', '', t)`.
- **`-` and `_` are the model's internal missing markers already present in the stored corpus.** In `util/alphabet.py` lines 166-167: `missing='-'`, `missing_unk='_'`. In `train/dataloader.py` lines 439-441 the dataset's missing mask is computed as `text_np == alphabet.missing` or `text_np == alphabet.missing_unk`.
- Example with `_` (record `HD010001`, id 251446): `"M Aurelio Commodo Antonino Aug Pio Fel Germ max_trib pot VIII _ M Au_ Ma_ sevir August ..."`.
- Example with `?` and `_`/`-` (record `HD010043`, id 245381): `"-? Carvili-- L l _ sibi et L Carvilio Basso patrono suo et L Carvilio L f Celeri filio suo"`.
- Test split: 3,708 / 17,990 test texts already contain `-` or `_`.

### 3.3 Answer to "how many texts already contain damage markers"
Depends on which marker convention is meant:
- **Aeneas API input convention (`?` = one missing char, `#` = unknown-length gap):** 0 texts contain `#`; the 2,228 texts containing `?` are punctuation (removed by the Latin filter), not deliberate gaps. So **0 texts in `led.json` are written in the API's damaged-text convention by default**.
- **Stored corpus internal convention (`-` = one missing char, `_` = unknown-length gap):** **37,195 texts (20.6%)** contain at least one of `-` / `_` (24,180 `_` only, 2,472 `-` only, 10,543 both). To feed an already-damaged corpus text into `restore()`, its `-` / `_` must first be translated to `?` / `#` (see `_prepare_text`, lines 239-242 of `inference.py`, which performs the opposite translation).

---

## 4. Exact damaged-text format (`example_input.txt`)

`external/predictingthepast/example_input.txt` contains one line (plus a trailing newline):

```text
Deab #an et Tutelae loci pro salute et incolmitate sua suorumq omnium L Maiorius Cogitatus bficiarius cosularis vot sol l l m Idibus Iulis Gentiano et Basso cosulibus
```

Measured: 167 characters including trailing newline, 166 after `strip()`; `#` at 0-based index 5; zero `?`, `-`, `_`.

### 4.1 Gap markers (verified from source, not assumed)

`predictingthepast/eval/inference.py` lines 200-201:

```python
ALPHABET_MISSING_RESTORE = '?'  # missing characters to restore
ALPHABET_MISSING_UNK_RESTORE = '#'  # missing characters to restore
```

`_prepare_text` lines 221-243:

```python
text = re.sub(r'\s+', ' ', text.strip().lower())
text = util_text.strip_accents(text)
...
restore_mask_idx = [
    i for i, c in enumerate(text_sos)
    if c in [ALPHABET_MISSING_RESTORE, ALPHABET_MISSING_UNK_RESTORE]
]
text_padded = text_sos.replace(ALPHABET_MISSING_RESTORE, alphabet.missing)       # '?' -> '-'
text_padded = text_padded.replace(ALPHABET_MISSING_UNK_RESTORE, alphabet.missing_unk)  # '#' -> '_'
```

Official Colab text (`colabs/inference.ipynb`, markdown cell):
> "**Use a question mark (?)** for each character you want the model to predict: each query can predict up to 20 question marks (consecutive or not), and spaces count toward this limit."
> "**Use a single hash (#)** to predict text sequences of unknown length..."

### 4.2 Conclusions about the input format
- **Known-length gap marker = `?`, one per missing character** (e.g. a 3-character gap is `"???"`). This resolves the Layer-0 unverified item: it is **not** `"-"`.
- **Unknown-length gap marker = `#`, a single character** per gap.
- **`-` and `_` are NOT API input gap markers**, even though they appear in `led.json` texts: `-` and `_` are the internal alphabet tokens; `restore()` only searches over `?` and `#`.
- Input is normalized before the model sees it: trimmed, runs of whitespace collapsed to one space, lowercased, accents stripped.
- Length limits: `inference_example.py` requires `50 <= len(input_text) <= 750`; `inference._prepare_text` requires `25 <= len(text) < 768` (it counts the raw string before normalization for the example check; `_prepare_text` checks after normalization).
- `restore()` raises `ValueError('At least one character must be missing.')` if the text has neither `?` nor `#` (lines 401-405).
- `restore()` limits: `unk_restoration_max_len` must be `1..20` (`UNK_RESTORATION_MAX_LEN = 20` in `inference.py`; `inference_example.py` default flag is 15, Colab default 20); Colab states a max of 20 question marks per query.
- `attribute()` and `contextualize()` accept the same raw text (with or without markers); they call `_prepare_text` as well.

---

## 5. Output JSON structures (from the real smoke-test run)

Command used (with `--contextualize_json` added to also capture parallels):

```sh
python external/predictingthepast/inference_example.py \
  --input_file=external/predictingthepast/example_input.txt \
  --checkpoint_path=data/aeneas_117149994_2.pkl \
  --dataset_path=data/led.json \
  --retrieval_path=data/led_emb_xid117149994.pkl \
  --language=latin \
  --attribute_json=attribute.json \
  --restore_json=restore.json \
  --contextualize_json=contextualize.json
```

The three files are produced by `AttributionResults.build_json()`, `RestorationResults.build_json()`, and `ContextualizationResults.build_json()` in `inference.py`.

### 5.1 `restore.json` (66,211 bytes)

Top-level: JSON object with exactly these keys (in this run):

| Key | Type | Meaning / observed value |
| :--- | :--- | :--- |
| `input_text` | `str` | Normalized input (lowercased, accents stripped): `"deab #an et tutelae loci ... cosulibus"` (len 166) |
| `top_prediction` | `str` | `predictions[0].text`; the restored text with the gap(s) filled; len 167 here (`"deab dian et tutelae loci ..."`) |
| `predictions` | `list[dict]` | Beam-search candidates. In this run 100 entries (because `--beam_width` default in `inference_example.py` is 100). Each dict has: `text` (`str`, restored full text), `restored` (`list[int]`, 0-based character indices in `text` that were restored; e.g. `[5, 6]` for `"dian"` replacing `"#an"`), `score` (`float`, `math.exp(pred_logprob)` from `inference.py` line 454). **Observed scores are NOT monotonically decreasing**: first 10 were `[0.388563, 0.076665, 0.000552, 0.00079, 0.000867, 0.000696, 0.000143, 0.01166, 0.000141, 0.00006]`. Do not assume list order = score order; sort explicitly if top-k by score is needed. |
| `prediction_saliency` | `list[dict]` | Saliency maps along the top prediction's decoding trajectory. Each dict: `text` (`str`, intermediate text), `restored_idx` (`int`, predicted character position), `saliency` (`list[float]`, per-character saliency over the full sequence). 4 entries in this run (the unknown-length gap restored 2 characters). |

- The Python `RestorationResults` NamedTuple also has a `missing: list[int]` field, but **`build_json()` does not serialize it**; it is absent from `restore.json`.
- Gap markers (`?`, `#`) do not appear in any prediction `text` (they are replaced by predicted characters; beam search is constrained by `beam_width`).

First prediction entry (real):

```json
{
  "text": "deab dian et tutelae loci pro salute et incolmitate sua suorumq omnium l maiorius cogitatus bficiarius cosularis vot sol l l m idibus iulis gentiano et basso cosulibus",
  "restored": [5, 6],
  "score": 0.38856345431878475
}
```

### 5.2 `attribute.json` (17,314 bytes)

Top-level: JSON object with these keys:

| Key | Type | Meaning / observed value |
| :--- | :--- | :--- |
| `input_text` | `str` | Normalized input (same as `restore.json`'s `input_text`). |
| `locations` | `list[dict]` | Region/province predictions over the checkpoint's 62 regions; 62 entries in this run, sorted by descending `score`, scores sum to 1.0 (softmax). Each dict: `location_id` (`int`, index into checkpoint `region_map['names']`), `score` (`float`, probability). Top-1 here: `{"location_id": 31, "score": 0.898064...}` and `region_map['names'][31] == "Germania superior"`. |
| `year_scores` | `list[float]` | Length 160, softmax distribution over date bins summing to 1.0. Bin `i` center year = `-800 + i*10 + 5`; index 159 is the unknown/out-of-range bin. Argmax here: index 101 → year 215 (prob 0.8434). |
| `date_saliency` | `list[float]` | Per-character saliency for the date prediction; length 166 in this run (= `len(input_text)` after `_prepare_text` stripped the trailing newline). |
| `location_saliency` | `list[float]` | Per-character saliency for the region prediction; length 166 in this run. |

No top-level key for country, religion, or final predicted date string; those must be derived (predicted date = e.g. argmax bin center, or expected value of `year_scores`; country/religion are our Layer 7 add-ons).

### 5.3 `contextualize.json` (4,909 bytes) — added for completeness (parallels)

Top-level object, 8 keys, each a list of 20 entries (default `top_k=20` in `inference.contextualize`):

| Key | Type | Meaning / observed value |
| :--- | :--- | :--- |
| `ids` | `list[str]` | Retrieved inscription identifiers (`record_number`, e.g. `"HD054789"`). |
| `ids_alt` | `list[dict]` | Alternative IDs dicts (often `{}`; `ids_alt` in dataset). |
| `text` | `list[str]` | Retrieved inscription texts. |
| `location_ids` | `list[int|null]` | Region ID of each retrieved inscription (`region_map` index; `null` if missing). |
| `date_min` | `list[int|null]` | Lower bound of retrieved inscription's date range. |
| `date_max` | `list[int|null]` | Upper bound of retrieved inscription's date range. |
| `partner_link` | `list[str|null]` | Partner URL when present. |
| `score` | `list[float]` | Cosine similarity between query embedding and retrieved embedding, e.g. `[0.9913, 0.8724, ...]`. |

- `inference.contextualize(..., include_test=True, top_k=20)` and `_get_relevant_texts(..., exclude_id=None, ...)`: `include_test=True` uses `emb_k_all` / `emb_v_all_normed` (includes train+valid+test), while the default `include_test=False` uses only `emb_k` (excludes ids ending in 3 or 4). The official `inference_example.py` does **not** pass `exclude_id`; `_get_relevant_texts` supports `exclude_id` (lines 309-311), and for retrieval evaluation we must pass the query's dataset `id` to exclude it (Layer 6).

---

## 6. Appendix — Layer 1 smoke-test environment and measurements

| Item | Measured value |
| :--- | :--- |
| Python | 3.12 (venv `.venv`); package `python_requires='>=3.11'` (`setup.py` line 37) |
| Installed from repo | `pip install .` inside `external/predictingthepast` → `predictingthepast 0.1.2` |
| Key versions | `jax 0.12.2`, `jaxlib 0.12.2`, `flax 0.12.12`, `numpy 2.5.5`, `absl-py 2.5.1`, `ml-collections 1.1.0`, `pillow 13.0.0`, `tqdm 4.70.2` (requirements: `absl-py>=2.2.0`, `flax>=0.12.7`, `jax>=0.10.0`, `jaxlib>=0.10.0`, `ml-collections>=1.0.0`, `numpy>=2.2.4`, `pillow>=10.3.0`, `tqdm>=4.67.1`) |
| Compute backend | CPU: `jax.devices()` → `[CpuDevice(id=0)]` (JAX reported TPU/proxy backends unavailable on Windows; the installed default wheels did not use the RTX 3050 GPU) |
| Model files | `aeneas_117149994_2.pkl` (145,662,103 bytes), `led.json` (62,464,288 bytes), `led_emb_xid117149994.pkl` (284,612,853 bytes) |
| Smoke test | exit code 0; wall time **484.70 s**; peak process-tree RSS **273.9 MB** (sampled by `scripts/run_and_measure.py` at ~0.05 s); outputs written and non-empty |
| Full log | `logs/smoke_test.log` |

---

## 7. Verified vs. still unverified

**Verified from real files/source in this layer**
- `led.json`: list of 180,205 dicts; all field names/types/counts in Section 1.
- No country, religion, or stored split field; `region_sub` has 62 values matching the model's 62 `region_map` names.
- Official held-out split rule `id % 10 == 3` (test) / `== 4` (valid) from `train/dataloader.py` and `eval/inference.py`.
- API gap markers: `?` = one missing character (known length), `#` = unknown-length gap; `-`/`_` are internal corpus tokens (`missing`/`missing_unk`). The Layer-0 guess that `-` is the known-length marker was **wrong for the API input**.
- Exact structures of `restore.json`, `attribute.json`, `contextualize.json` above.
- Date scores are 160 bins, center year `-800 + 10*i + 5`, last bin = unknown; locations are 62-way softmax over `region_map['names']`.

**Assumed / design choices to confirm later**
- Our Layer 4+ held-out set will use `id % 10 == 3` (test split). This is the authors' code-defined split, not a field in the data.
- Whether "province" in Layer 6 means raw `region_sub` (yes, as the model target) and whether date error uses argmax bin center vs. expected year will be documented/confirmed when we reach Layer 6.

**Still unverified**
- GPU memory needed (not exercised; CPU-only run).
- `ids_alt` semantics beyond the observed key `trismegistos_id`.
- Siddham/DHARMA dataset sizes and metadata completeness (Layer 8).
- Whether any official evaluation script computes a scalar predicted year from `year_scores` (none found in inference code; we will define it explicitly).
