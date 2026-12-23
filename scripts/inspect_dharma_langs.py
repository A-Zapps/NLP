"""Layer 8: which DHARMA repos actually contain Sanskrit, and how much?

Counts edition-div language tags and <foreign xml:lang> content per repo, and
reports the licence strings found inside the XML files versus the repo
LICENCE.txt, so discrepancies are recorded rather than smoothed over.
"""

from collections import Counter
from pathlib import Path
import re
import sys

from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPOS = {
    "tfa-sii-epigraphy": "ee6061138af736912ef91f1cfa5e7829999fd848",
    "tfb-maitraka-epigraphy": "b7a8ff33acb59c187b05c10e0f99a5a83fa7e116",
    "tfb-licchavi-epigraphy": "10d40ca26784d450537e01dc040cf9bb68293783",
}
TEI = "http://www.tei-c.org/ns/1.0"
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for repo, commit in REPOS.items():
        root_dir = PROJECT_ROOT / "external" / "dharma" / repo
        files = sorted(root_dir.rglob("*.xml"))
        edition_langs = Counter()
        foreign_langs = Counter()
        licences = Counter()
        san_files = 0
        san_chars = 0
        parse_failures = []
        for path in files:
            try:
                root = etree.parse(str(path)).getroot()
            except etree.XMLSyntaxError as exc:
                parse_failures.append(f"{path.name}: {exc}")
                continue
            file_has_san = False
            for div in root.iter(f"{{{TEI}}}div"):
                if div.get("type") != "edition":
                    continue
                lang = div.get(XML_LANG)
                edition_langs[lang] += 1
                if lang and lang.startswith("san"):
                    file_has_san = True
            for foreign in root.iter(f"{{{TEI}}}foreign"):
                lang = foreign.get(XML_LANG)
                foreign_langs[lang] += 1
                if lang and lang.startswith("san"):
                    san_chars += len("".join(foreign.itertext()))
                    file_has_san = True
            for licence in root.iter(f"{{{TEI}}}licence"):
                licences[(licence.text or "").strip()] += 1
            san_files += int(file_has_san)
        licence_txt = root_dir / "LICENCE.txt"
        licence_head = ""
        if licence_txt.exists():
            first = licence_txt.read_text(encoding="utf-8", errors="replace")
            licence_head = re.sub(r"\s+", " ", first[:120])
        print(f"\n=== {repo} @ {commit} ===")
        print(f"  xml files: {len(files)}")
        print(f"  files containing any Sanskrit edition/foreign text: {san_files}")
        print(f"  edition div languages: {dict(edition_langs)}")
        print(f"  foreign xml:lang values: {dict(foreign_langs)}")
        print(f"  Sanskrit characters inside <foreign>: {san_chars}")
        print(f"  in-file licence strings: {dict(licences)}")
        print(f"  LICENCE.txt starts: {licence_head}")
        print(f"  XML parse failures: {len(parse_failures)}")
        for failure in parse_failures[:5]:
            print(f"    {failure}")


if __name__ == "__main__":
    main()
