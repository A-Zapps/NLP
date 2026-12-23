"""Layer 8 step 2: inspect real Siddham EpiDoc files before writing a parser.

Prints, for every XML file in the extracted archive:
- the element inventory inside <div type="edition">
- which of the EpiDoc editorial tags actually occur (gap, supplied, unclear,
  abbr/expan, choice, lb, add/del, orig/reg, sic/corr, ...)
- whether the TEI header carries metadata (title/idno/date/place) or is a dummy
- 3 verbatim excerpts showing the real markup

Writes results/sanskrit/siddham_inventory.json and .txt for the data card.
"""

import json
from collections import Counter
from pathlib import Path
import sys

from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "sanskrit" / "siddham" / "20190221"
OUT_DIR = PROJECT_ROOT / "results" / "sanskrit"
TEI = "http://www.tei-c.org/ns/1.0"


def local(tag):
    return etree.QName(tag).localname


def element_tags(node):
    """Yield local tag names, skipping comments / processing instructions."""
    for el in node.iter():
        if isinstance(el.tag, str):
            yield local(el.tag)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(SOURCE_DIR.glob("*.xml"))
    print(f"[files] {len(files)} XML files in {SOURCE_DIR}")

    edition_tags = Counter()
    header_fields = Counter()
    dummy_header = 0
    excerpts = []
    per_file = []
    for path in files:
        root = etree.parse(str(path)).getroot()
        idno = root.findtext(f".//{{{TEI}}}idno[@type='filename']")
        title = root.findtext(f".//{{{TEI}}}title")
        edition = root.find(f".//{{{TEI}}}div[@type='edition']")
        body = root.find(f".//{{{TEI}}}body")
        tags = Counter()
        if edition is not None:
            for tag in element_tags(edition):
                tags[tag] += 1
            edition_tags.update(tags)
        # dummy headers in this version: repository literally "empty"
        repository = root.findtext(f".//{{{TEI}}}repository")
        is_dummy = (repository or "").strip().lower() == "empty"
        dummy_header += int(is_dummy)
        for field in ("title", "idno", "repository", "date", "placeName",
                      "settlement", "country", "region"):
            if root.find(f".//{{{TEI}}}{field}") is not None:
                header_fields[field] += 1
        per_file.append({
            "file": path.name,
            "idno": idno,
            "title": title,
            "dummy_header": is_dummy,
            "edition_elements": dict(tags),
            "edition_chars": len("".join(edition.itertext())) if edition is not None else 0,
        })
        if len(excerpts) < 3 and edition is not None:
            raw = etree.tostring(edition, encoding="unicode")
            excerpts.append({"file": path.name, "title": title,
                             "excerpt": raw[:1800]})

    print("\n=== Element inventory inside <div type='edition'> (all files) ===")
    for tag, count in edition_tags.most_common():
        print(f"  {tag:<18} {count:>7}")

    print("\n=== Header fields present ===")
    for field, count in header_fields.most_common():
        print(f"  {field:<12} {count:>4}/{len(files)}")
    print(f"\n  dummy headers (repository == 'empty'): {dummy_header}/{len(files)}")

    print("\n=== Verbatim excerpts (real markup, not assumed) ===")
    for item in excerpts:
        print(f"\n--- {item['file']} :: {item['title']} ---")
        print(item["excerpt"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "siddham_inventory.json").write_text(json.dumps({
        "source_dir": str(SOURCE_DIR),
        "n_files": len(files),
        "edition_element_counts": dict(edition_tags),
        "header_field_counts": dict(header_fields),
        "dummy_header_files": dummy_header,
        "per_file": per_file,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["Siddham EpiDoc element inventory", f"files: {len(files)}", ""]
    lines += [f"{tag}\t{count}" for tag, count in edition_tags.most_common()]
    lines += ["", f"dummy headers: {dummy_header}/{len(files)}"]
    (OUT_DIR / "siddham_inventory.txt").write_text("\n".join(lines),
                                                   encoding="utf-8")
    print(f"\n[saved] {OUT_DIR / 'siddham_inventory.json'}")
    print(f"[saved] {OUT_DIR / 'siddham_inventory.txt'}")


if __name__ == "__main__":
    main()
