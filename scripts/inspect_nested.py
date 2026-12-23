"""Layer 8: inspect nested editorial structures before writing the parser.

Answers three concrete questions from the real files:
1. What are the children of <choice> in Siddham (sic/corr pairs vs unclear
   alternatives vs orig/reg)?
2. Are <sic> and <corr> ever outside <choice>?
3. How do DHARMA <app>/<lem>/<rdg> and <choice>/<orig>/<reg>/<abbr>/<expan>
   look, and what extra elements occur inside DHARMA edition divs?
"""

from collections import Counter
from pathlib import Path
import sys

from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEI = "http://www.tei-c.org/ns/1.0"


def child_signature(el):
    return "+".join(etree.QName(c).localname for c in el
                    if isinstance(c.tag, str))


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    # ---- Siddham ----
    siddham_dir = PROJECT_ROOT / "data" / "sanskrit" / "siddham" / "20190221"
    choice_sigs = Counter()
    sic_outside = 0
    corr_outside = 0
    examples = {}
    for path in sorted(siddham_dir.glob("*.xml")):
        root = etree.parse(str(path)).getroot()
        edition = root.find(f".//{{{TEI}}}div[@type='edition']")
        if edition is None:
            continue
        choice_parents = {c: el for el in edition.iter() if isinstance(el.tag, str)
                          for c in el if isinstance(c.tag, str)}
        for el in edition.iter():
            if not isinstance(el.tag, str):
                continue
            tag = etree.QName(el).localname
            if tag == "choice":
                sig = child_signature(el)
                choice_sigs[sig] += 1
                if sig not in examples:
                    examples[sig] = (path.name,
                                     etree.tostring(el, encoding="unicode")[:400])
            elif tag in ("sic", "corr"):
                parent = choice_parents.get(el)
                parent_tag = etree.QName(parent).localname if parent is not None else None
                if parent_tag != "choice":
                    if tag == "sic":
                        sic_outside += 1
                    else:
                        corr_outside += 1
    print("=== Siddham <choice> child signatures ===")
    for sig, count in choice_sigs.most_common():
        print(f"  {sig:<40} {count}")
        name, xml = examples[sig]
        print(f"      e.g. {name}: {xml}")
    print(f"\nSiddham <sic> outside <choice>: {sic_outside}")
    print(f"Siddham <corr> outside <choice>: {corr_outside}")

    # ---- DHARMA maitraka ----
    dharma_dir = PROJECT_ROOT / "external" / "dharma" / "tfb-maitraka-epigraphy"
    elements = Counter()
    dharma_choice = Counter()
    dharma_examples = {}
    app_examples = []
    for path in sorted(dharma_dir.rglob("*.xml")):
        try:
            root = etree.parse(str(path)).getroot()
        except etree.XMLSyntaxError:
            continue
        for div in root.iter(f"{{{TEI}}}div"):
            if div.get("type") != "edition":
                continue
            for el in div.iter():
                if not isinstance(el.tag, str):
                    continue
                tag = etree.QName(el).localname
                elements[tag] += 1
                if tag == "choice":
                    sig = child_signature(el)
                    dharma_choice[sig] += 1
                    if sig not in dharma_examples:
                        dharma_examples[sig] = (
                            path.name, etree.tostring(el, encoding="unicode")[:300])
                if tag == "app" and len(app_examples) < 2:
                    app_examples.append((path.name, etree.tostring(el, encoding="unicode")[:600]))
    print("\n=== DHARMA maitraka elements inside <div type='edition'> ===")
    for tag, count in elements.most_common(40):
        print(f"  {tag:<16} {count}")
    print("\n=== DHARMA maitraka <choice> child signatures ===")
    for sig, count in dharma_choice.most_common(12):
        print(f"  {sig:<40} {count}")
        name, xml = dharma_examples[sig]
        print(f"      e.g. {name}: {xml}")
    print("\n=== DHARMA <app> examples ===")
    for name, xml in app_examples:
        print(f"--- {name} ---\n{xml}")


if __name__ == "__main__":
    main()
