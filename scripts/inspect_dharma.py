"""Layer 8: inspect the real DHARMA tfa-sii-epigraphy files.

Checks language tagging, header metadata availability (place/date), and the
editorial markup actually used, so the parser is written against evidence.
"""

import json
from collections import Counter
from pathlib import Path
import sys

from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO = PROJECT_ROOT / "external" / "dharma" / "tfa-sii-epigraphy"
TEI = "http://www.tei-c.org/ns/1.0"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(REPO.rglob("*.xml"))
    print(f"[files] {len(files)} XML files under {REPO}")

    languages = Counter()
    body_langs = Counter()
    fields = Counter()
    elements = Counter()
    samples = {}
    for path in files:
        root = etree.parse(str(path)).getroot()
        header = root.find(f"{{{TEI}}}teiHeader")
        text = root.find(f"{{{TEI}}}text")
        # language of the edition div(s)
        for div in root.iter(f"{{{TEI}}}div"):
            if div.get("type") == "edition":
                body_langs[div.get("{%s}lang" % "http://www.w3.org/XML/1998/namespace")] += 1
        if text is not None:
            for el in text.iter():
                if isinstance(el.tag, str):
                    elements[etree.QName(el).localname] += 1
        for tag in ("title", "idno", "settlement", "region", "country",
                    "origDate", "date", "repository", "collection"):
            if root.find(f".//{{{TEI}}}{tag}") is not None:
                fields[tag] += 1
        if header is not None and len(samples) < 2:
            samples[path.name] = etree.tostring(header, encoding="unicode")[:2500]

    print("\n=== language codes on <div type='edition'> ===")
    for lang, count in body_langs.most_common():
        print(f"  {lang!r:<16} {count}")

    print("\n=== header metadata presence (files) ===")
    for tag, count in fields.most_common():
        print(f"  {tag:<12} {count}/{len(files)}")

    print("\n=== elements inside <text> ===")
    for tag, count in elements.most_common(25):
        print(f"  {tag:<16} {count}")

    for name, xml in samples.items():
        print(f"\n=== header sample: {name} ===\n{xml}")

    out = PROJECT_ROOT / "results" / "sanskrit" / "dharma_inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "repo": "erc-dharma/tfa-sii-epigraphy",
        "commit": "ee6061138af736912ef91f1cfa5e7829999fd848",
        "n_files": len(files),
        "edition_languages": dict(body_langs),
        "header_fields": dict(fields),
        "text_elements": dict(elements),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
