# Sanskrit data card (Layer 8)

All counts below are measured from the files in this repository by
`scripts/make_sanskrit_data_card.py`. No number is estimated.

## 1. Sources, versions and licences (verified live)

### Siddham

- Source: Zenodo record **2574901**, DOI `10.5281/zenodo.2574901`,
  community `siddham`, creator Balogh, Dániel (British Museum).
- Version used: **20190221** (`Siddham Texts Archive 20190221.zip`,
  1,210,929 bytes, md5 `741d7331e6bdf2c58fefc26e5bfb6f59`, verified).
- Newest version check: Zenodo relations show `index: 6, is_last: true`
  for this record, so 20190221 is the latest archived version (the
  earlier assumption that it was 'v7' was wrong).
- Licence (record metadata): **CC BY-SA 4.0** (`cc-by-sa-4.0`).
- Archive contents: 427 XML files, 1 `.rng`, 1 `.ini`.
- TEI headers: 427/427 are dummy headers (`repository` = `empty`, title + idno only).
- No metadata spreadsheet is present in record 2574901 (file list has
  only the five version zips), so place/date metadata could not be
  recovered for this version.

### DHARMA (GitHub org `erc-dharma`)

| repo | commit | XML files | Sanskrit edition divs kept |
| :--- | :--- | ---: | ---: |
| `tfb-maitraka-epigraphy` | `b7a8ff33acb59c187b05c10e0f99a5a83fa7e116` | 177 | 88 unique idnos |
| `tfa-sii-epigraphy` | `ee6061138af736912ef91f1cfa5e7829999fd848` | 198 | 3 |

- `tfb-maitraka-epigraphy` ships the same inscriptions twice
  (`workflow-output/editedxml/` 85 files and `xml-provisional/` 87 files;
  85 idnos overlap, text similarity ~0.995 in spot checks). The parser
  keeps the edited version and records the other path under
  `metadata.duplicate_files`.
- 2 files in `tfb-maitraka-epigraphy` fail XML parsing (tag mismatch) and
  are listed in `results/sanskrit/parse_summary.json`; they are excluded,
  not repaired.
- Language filter: edition `<div>` `xml:lang` starting with `san`
  (172 files `san-Latn`, 1 file `san-Ltn` typo in the source, 1 file no
  tag). `tfa-sii-epigraphy` is 183 `tam-Latn` vs 3 `san-Latn`, so only
  3 Tamil-repo files qualify; `<foreign>` elements there carry no
  `xml:lang`, so they cannot be filtered by language.
- `tfb-licchavi-epigraphy` (commit `10d40ca26784d450537e01dc040cf9bb68293783`)
  was cloned and inspected but contains 1 XML with 0 edition divs and 0
  Sanskrit text, so it is not used.
- **Licence discrepancy recorded:** each XML `<licence>` says
  `CC BY-SA 4.0` (167/198 and 172/177 files), while the repository
  `LICENCE.txt` is Creative Commons Attribution 4.0 International
  (CC BY 4.0). Both are recorded per record in `metadata`; downstream use
  should treat the stricter CC BY-SA 4.0 as governing.

## 2. Files, parsed texts and usable texts

| source | files on disk | unique parsed texts | characters | usable texts |
| :--- | ---: | ---: | ---: | ---: |
| `dharma_tfa-sii-epigraphy` | 198 | 3 | 903 | 2 |
| `dharma_tfb-maitraka-epigraphy` | 177 | 88 | 333,715 | 88 |
| `siddham_20190221` | 427 | 427 | 465,286 | 411 |
| **total** | **802** | **518** | **799,904** | **501** |

- Text length (constituted, chars): min 9, median 1001, mean 1544.2, max 9661.
- Records containing at least one `#` gap marker: 217/518 (41.9%).
- Usable = at least 40 non-gap characters and gap-marker ratio <= 0.2;
  all parsed texts remain in the corpus JSONL, the `usable` flag is in
  `metadata`.

## 3. Metadata coverage

| field | records with value | coverage |
| :--- | ---: | ---: |
| title | 518/518 | 100.0% |
| place | 0/518 | 0.0% |
| date | 1/518 | 0.2% |

Place/date coverage is **0%**: Siddham 20190221 has dummy headers and no
spreadsheet in the Zenodo record; DHARMA headers have no `settlement` or
`origDate`. The `<date>` present in DHARMA headers is the publication date
(2019-2026), not the inscription date, and was not used. To get place/date
one would need the separate Siddham metadata spreadsheets, which were not
found in the verified Zenodo record or its community listing.

## 4. EpiDoc elements observed and diplomatic vs constituted handling

Siddham edition element counts (all 427 files): `div` 652, `p` 869, `lb` 6409, `unclear` 5259, `gap` 2777, `choice` 2290, `lg` 3894, `l` 4943, `seg` 960, `supplied` 4597, `sic` 2919, `corr` 2237, `space` 631, `num` 485, `ab` 133, `g` 91, `milestone` 60, `surplus` 503, `pb` 455, `add` 125, `subst` 59, `del` 81, `damage` 6.

**`abbr`/`expan` do not occur in Siddham** (0 each); they occur only in
DHARMA (344 `abbr`, 1 `expan`).

| element | constituted `text` | diplomatic `text_diplomatic` |
| :--- | :--- | :--- |
| `gap` | `#` marker (known or unknown quantity both one marker) | `#` |
| `supplied` | text included | dropped |
| `unclear` | text included | text included |
| `choice(sic,corr)` | `corr` | `sic` |
| `sic` outside choice | as written | as written |
| `choice(unclear x2/3)` | first alternative (documented convention) | first alternative |
| `del` | dropped | included |
| `surplus` | dropped | included |
| `add` | included | included |
| `abbr` / `expan` | recursed (abbr text, plus `ex` inside expan) | recursed |
| `orig` / `reg` | recursed | recursed |
| `lb`, `pb`, `space`, `g`, `milestone` | single space | single space |
| `note`, `bibl`, `ptr`, `listBibl`, `citedRange`, `rdg` | skipped | skipped |
| `app` | `lem` only | `lem` only |

Transliteration scheme: the source IAST-like Latin scheme (`san-Latn`) is
kept unchanged; no mixing or conversion was applied.

## 5. Duplicate grouping and group-wise split

- Grouping rule and 10 example groups: `docs/sanskrit_grouping_proposal.md`.
- Parsed texts: 518; groups: 503; multi-text groups: 10 covering 25 texts.
- Text 5-gram Jaccard threshold: 0.5; seed: 42.
- Texts by split: {'valid': 52, 'train': 416, 'test': 50}; groups by split: {'valid': 50, 'train': 403, 'test': 50}.
- Leakage check (`groups_in_multiple_splits`): **0** groups appear in more than one split — PASS.

## 6. Limitations

- Place/date metadata is unavailable (0% coverage).
- DHARMA licence is ambiguous between the in-file CC BY-SA 4.0 and the
  repository LICENCE.txt CC BY 4.0.
- 2 malformed DHARMA XML files were skipped rather than repaired.
- `choice(unclear,unclear)` readings take the first alternative by
  convention; measured counts: dharma_tfa-sii-epigraphy 0, dharma_tfb-maitraka-epigraphy 1, siddham_20190221 53.
- The corpus is small (518 texts, ~0.8M characters) and dominated by
  copper-plate charters, so it is not a balanced sample of Sanskrit.
- `tfa-sii-epigraphy` contributes only 3 Sanskrit files; Tamil text is
  not part of this Sanskrit corpus.
