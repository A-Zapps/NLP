"""Layer 8: attribute-level inspection of the Siddham EpiDoc markup.

Records the actual attribute values used by gap / supplied / unclear / choice /
sic / corr / add / del / surplus / space, and prints one verbatim example of
each construct so the diplomatic-vs-expanded decision is evidence-based.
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
WATCH = ["gap", "supplied", "unclear", "choice", "sic", "corr", "add", "del",
         "surplus", "space", "subst", "damage", "g", "num"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(SOURCE_DIR.glob("*.xml"))
    attr_values = {tag: Counter() for tag in WATCH}
    presence = Counter()
    examples = {}
    for path in files:
        root = etree.parse(str(path)).getroot()
        edition = root.find(f".//{{{TEI}}}div[@type='edition']")
        if edition is None:
            continue
        for el in edition.iter():
            if not isinstance(el.tag, str):
                continue
            tag = etree.QName(el.tag).localname
            if tag not in attr_values:
                continue
            presence[tag] += 1
            for name, value in el.attrib.items():
                attr_values[tag][f"@{name}={value}"] += 1
            if tag not in examples:
                examples[tag] = {
                    "file": path.name,
                    "xml": etree.tostring(el, encoding="unicode")[:600],
                    "text": "".join(el.itertext())[:200],
                }

    print("=== Attribute values actually used ===")
    for tag in WATCH:
        if not presence[tag]:
            print(f"\n{tag}: ABSENT (0 occurrences)")
            continue
        print(f"\n{tag}: {presence[tag]} occurrences")
        for key, count in attr_values[tag].most_common(12):
            print(f"    {key:<42} {count}")

    print("\n=== One verbatim example per construct ===")
    for tag in WATCH:
        if tag in examples:
            item = examples[tag]
            print(f"\n--- {tag} in {item['file']} ---")
            print(item["xml"])
            print(f"    itertext -> {item['text']!r}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "siddham_attributes.json").write_text(json.dumps({
        "n_files": len(files),
        "presence": dict(presence),
        "attribute_values": {tag: dict(counter)
                             for tag, counter in attr_values.items()},
        "examples": examples,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {OUT_DIR / 'siddham_attributes.json'}")


if __name__ == "__main__":
    main()
