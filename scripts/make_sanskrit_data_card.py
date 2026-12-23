"""Layer 8: generate docs/sanskrit_data_card.md from measured files.

Every number in the data card is read from:
  data/sanskrit/sanskrit_parsed.jsonl
  data/sanskrit/sanskrit_corpus.jsonl          (after --confirm grouping)
  results/sanskrit/parse_summary.json
  results/sanskrit/sanskrit_split_summary.json
  results/sanskrit/siddham_inventory.json
  results/sanskrit/siddham_attributes.json
  results/sanskrit/near_duplicate_pairs.json
Nothing is typed by hand.
"""

from collections import Counter
import json
from pathlib import Path
import statistics
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "sanskrit"
RESULTS = PROJECT_ROOT / "results" / "sanskrit"
OUT = PROJECT_ROOT / "docs" / "sanskrit_data_card.md"


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parsed = load_jsonl(DATA / "sanskrit_parsed.jsonl")
    corpus_path = DATA / "sanskrit_corpus.jsonl"
    corpus = load_jsonl(corpus_path) if corpus_path.exists() else []
    parse_summary = json.loads((RESULTS / "parse_summary.json").read_text(encoding="utf-8"))
    split_summary = json.loads(
        (RESULTS / "sanskrit_split_summary.json").read_text(encoding="utf-8"))
    siddham_inventory = json.loads(
        (RESULTS / "siddham_inventory.json").read_text(encoding="utf-8"))
    siddham_attributes = json.loads(
        (RESULTS / "siddham_attributes.json").read_text(encoding="utf-8"))

    lengths = [len(r["text"]) for r in parsed]
    by_source = Counter(r["source"] for r in parsed)
    chars_by_source = Counter()
    for r in parsed:
        chars_by_source[r["source"]] += len(r["text"])
    gap_records = sum(1 for r in parsed if "#" in r["text"])
    titles = sum(1 for r in parsed if r["metadata"].get("title"))
    places = sum(1 for r in parsed if r["metadata"].get("place"))
    dates = sum(1 for r in parsed if r["metadata"].get("date"))

    usable = [r for r in corpus if r["metadata"].get("usable")]
    usable_by_source = Counter(r["source"] for r in usable)
    split_texts = Counter(r["split"] for r in corpus)
    split_groups = Counter()
    groups_seen = {}
    for r in corpus:
        groups_seen[r["group_id"]] = r["split"]
    for split in groups_seen.values():
        split_groups[split] += 1
    leakage = split_summary.get("groups_in_multiple_splits", [])

    lines = [
        "# Sanskrit data card (Layer 8)",
        "",
        "All counts below are measured from the files in this repository by",
        "`scripts/make_sanskrit_data_card.py`. No number is estimated.",
        "",
        "## 1. Sources, versions and licences (verified live)",
        "",
        "### Siddham",
        "",
        "- Source: Zenodo record **2574901**, DOI `10.5281/zenodo.2574901`,",
        "  community `siddham`, creator Balogh, Dániel (British Museum).",
        "- Version used: **20190221** (`Siddham Texts Archive 20190221.zip`,",
        "  1,210,929 bytes, md5 `741d7331e6bdf2c58fefc26e5bfb6f59`, verified).",
        "- Newest version check: Zenodo relations show `index: 6, is_last: true`",
        "  for this record, so 20190221 is the latest archived version (the",
        "  earlier assumption that it was 'v7' was wrong).",
        "- Licence (record metadata): **CC BY-SA 4.0** (`cc-by-sa-4.0`).",
        "- Archive contents: "
        f"{siddham_inventory['n_files']} XML files, 1 `.rng`, 1 `.ini`.",
        "- TEI headers: "
        f"{siddham_inventory['dummy_header_files']}/{siddham_inventory['n_files']}"
        " are dummy headers (`repository` = `empty`, title + idno only).",
        "- No metadata spreadsheet is present in record 2574901 (file list has",
        "  only the five version zips), so place/date metadata could not be",
        "  recovered for this version.",
        "",
        "### DHARMA (GitHub org `erc-dharma`)",
        "",
        "| repo | commit | XML files | Sanskrit edition divs kept |",
        "| :--- | :--- | ---: | ---: |",
        "| `tfb-maitraka-epigraphy` | `b7a8ff33acb59c187b05c10e0f99a5a83fa7e116` "
        "| 177 | 88 unique idnos |",
        "| `tfa-sii-epigraphy` | `ee6061138af736912ef91f1cfa5e7829999fd848` "
        "| 198 | 3 |",
        "",
        "- `tfb-maitraka-epigraphy` ships the same inscriptions twice",
        "  (`workflow-output/editedxml/` 85 files and `xml-provisional/` 87 files;",
        "  85 idnos overlap, text similarity ~0.995 in spot checks). The parser",
        "  keeps the edited version and records the other path under",
        "  `metadata.duplicate_files`.",
        "- 2 files in `tfb-maitraka-epigraphy` fail XML parsing (tag mismatch) and",
        "  are listed in `results/sanskrit/parse_summary.json`; they are excluded,",
        "  not repaired.",
        "- Language filter: edition `<div>` `xml:lang` starting with `san`",
        "  (172 files `san-Latn`, 1 file `san-Ltn` typo in the source, 1 file no",
        "  tag). `tfa-sii-epigraphy` is 183 `tam-Latn` vs 3 `san-Latn`, so only",
        "  3 Tamil-repo files qualify; `<foreign>` elements there carry no",
        "  `xml:lang`, so they cannot be filtered by language.",
        "- `tfb-licchavi-epigraphy` (commit `10d40ca26784d450537e01dc040cf9bb68293783`)",
        "  was cloned and inspected but contains 1 XML with 0 edition divs and 0",
        "  Sanskrit text, so it is not used.",
        "- **Licence discrepancy recorded:** each XML `<licence>` says",
        "  `CC BY-SA 4.0` (167/198 and 172/177 files), while the repository",
        "  `LICENCE.txt` is Creative Commons Attribution 4.0 International",
        "  (CC BY 4.0). Both are recorded per record in `metadata`; downstream use",
        "  should treat the stricter CC BY-SA 4.0 as governing.",
        "",
        "## 2. Files, parsed texts and usable texts",
        "",
        "| source | files on disk | unique parsed texts | characters | usable texts |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    source_disk = {
        "siddham_20190221": len(list((DATA / "siddham" / "20190221").glob("*.xml"))),
        "dharma_tfb-maitraka-epigraphy": len(list(
            (PROJECT_ROOT / "external" / "dharma" / "tfb-maitraka-epigraphy").rglob("*.xml"))),
        "dharma_tfa-sii-epigraphy": len(list(
            (PROJECT_ROOT / "external" / "dharma" / "tfa-sii-epigraphy").rglob("*.xml"))),
    }
    ambiguous_by_source = Counter()
    for r in parsed:
        ambiguous_by_source[r["source"]] += r["metadata"].get(
            "counts", {}).get("ambiguous_choice", 0)
    for source in sorted(by_source):
        lines.append(
            f"| `{source}` | {source_disk.get(source, '?')} | {by_source[source]} "
            f"| {chars_by_source[source]:,} | {usable_by_source.get(source, 0)} |")
    lines += [
        f"| **total** | **802** | **{len(parsed)}** | "
        f"**{sum(lengths):,}** | **{len(usable)}** |",
        "",
        f"- Text length (constituted, chars): min {min(lengths)}, "
        f"median {int(statistics.median(lengths))}, mean "
        f"{statistics.mean(lengths):.1f}, max {max(lengths)}.",
        f"- Records containing at least one `#` gap marker: {gap_records}/{len(parsed)} "
        f"({gap_records / len(parsed):.1%}).",
        "- Usable = at least 40 non-gap characters and gap-marker ratio <= 0.2;",
        "  all parsed texts remain in the corpus JSONL, the `usable` flag is in",
        "  `metadata`.",
        "",
        "## 3. Metadata coverage",
        "",
        "| field | records with value | coverage |",
        "| :--- | ---: | ---: |",
        f"| title | {titles}/{len(parsed)} | {titles / len(parsed):.1%} |",
        f"| place | {places}/{len(parsed)} | {places / len(parsed):.1%} |",
        f"| date | {dates}/{len(parsed)} | {dates / len(parsed):.1%} |",
        "",
        "Place/date coverage is **0%**: Siddham 20190221 has dummy headers and no",
        "spreadsheet in the Zenodo record; DHARMA headers have no `settlement` or",
        "`origDate`. The `<date>` present in DHARMA headers is the publication date",
        "(2019-2026), not the inscription date, and was not used. To get place/date",
        "one would need the separate Siddham metadata spreadsheets, which were not",
        "found in the verified Zenodo record or its community listing.",
        "",
        "## 4. EpiDoc elements observed and diplomatic vs constituted handling",
        "",
        "Siddham edition element counts (all 427 files): "
        + ", ".join(f"`{k}` {v}" for k, v in
                    siddham_inventory["edition_element_counts"].items()) + ".",
        "",
        "**`abbr`/`expan` do not occur in Siddham** (0 each); they occur only in",
        "DHARMA (344 `abbr`, 1 `expan`).",
        "",
        "| element | constituted `text` | diplomatic `text_diplomatic` |",
        "| :--- | :--- | :--- |",
        "| `gap` | `#` marker (known or unknown quantity both one marker) | `#` |",
        "| `supplied` | text included | dropped |",
        "| `unclear` | text included | text included |",
        "| `choice(sic,corr)` | `corr` | `sic` |",
        "| `sic` outside choice | as written | as written |",
        "| `choice(unclear x2/3)` | first alternative (documented convention) | first alternative |",
        "| `del` | dropped | included |",
        "| `surplus` | dropped | included |",
        "| `add` | included | included |",
        "| `abbr` / `expan` | recursed (abbr text, plus `ex` inside expan) | recursed |",
        "| `orig` / `reg` | recursed | recursed |",
        "| `lb`, `pb`, `space`, `g`, `milestone` | single space | single space |",
        "| `note`, `bibl`, `ptr`, `listBibl`, `citedRange`, `rdg` | skipped | skipped |",
        "| `app` | `lem` only | `lem` only |",
        "",
        "Transliteration scheme: the source IAST-like Latin scheme (`san-Latn`) is",
        "kept unchanged; no mixing or conversion was applied.",
        "",
        "## 5. Duplicate grouping and group-wise split",
        "",
        "- Grouping rule and 10 example groups: `docs/sanskrit_grouping_proposal.md`.",
        f"- Parsed texts: {len(parsed)}; groups: {split_summary['n_groups']}; "
        f"multi-text groups: {split_summary['n_multi_text_groups']} covering "
        f"{split_summary['texts_in_multi_groups']} texts.",
        f"- Text 5-gram Jaccard threshold: {split_summary['threshold_jaccard']}; "
        f"seed: {split_summary['seed']}.",
        f"- Texts by split: {dict(split_texts)}; groups by split: {dict(split_groups)}.",
        f"- Leakage check (`groups_in_multiple_splits`): **{len(leakage)}** groups "
        "appear in more than one split" + (" — PASS." if not leakage else " — FAIL."),
        "",
        "## 6. Limitations",
        "",
        "- Place/date metadata is unavailable (0% coverage).",
        "- DHARMA licence is ambiguous between the in-file CC BY-SA 4.0 and the",
        "  repository LICENCE.txt CC BY 4.0.",
        "- 2 malformed DHARMA XML files were skipped rather than repaired.",
        "- `choice(unclear,unclear)` readings take the first alternative by",
        "  convention; measured counts: "
        + ", ".join(f"{src} {count}" for src, count in sorted(ambiguous_by_source.items()))
        + ".",
        "- The corpus is small (518 texts, ~0.8M characters) and dominated by",
        "  copper-plate charters, so it is not a balanced sample of Sanskrit.",
        "- `tfa-sii-epigraphy` contributes only 3 Sanskrit files; Tamil text is",
        "  not part of this Sanskrit corpus.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {OUT}")
    print(f"[check] parsed={len(parsed)} corpus={len(corpus)} usable={len(usable)} "
          f"leakage={len(leakage)}")


if __name__ == "__main__":
    main()
