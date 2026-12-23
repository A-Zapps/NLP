"""Layer 8: parse Siddham (Zenodo 2574901, 20190221) and DHARMA Sanskrit
EpiDoc TEI XML into a flat JSONL intermediate.

Every rule below is based on markup observed in the real files (see
logs/layer8_siddham_inventory.log, logs/layer8_siddham_attributes.log,
logs/layer8_nested.log and results/sanskrit/*_inventory.json):

  Siddham edition elements (427 files):
    lb 6409, unclear 5259, l 4943, supplied 4597, lg 3894, sic 2919,
    gap 2777, choice 2290, corr 2237, seg 960, p 869, div 652, space 631,
    surplus 503, num 485, pb 455, ab 133, add 125, g 91, del 81,
    milestone 60, subst 59, damage 6.  NO abbr / expan / orig / reg.
  DHARMA tfb-maitraka edition elements add: abbr 344, orig 210, expan 1,
    reg 2, ex 1 (no app/lem/rdg inside editions).

Two readings are produced for every text:
  text (constituted): editor's corrected reading.
    - choice(sic,corr) -> corr ; standalone sic -> as written
    - supplied -> included ; unclear -> included
    - del -> dropped ; surplus -> dropped ; add -> included
    - gap -> '#' (one marker regardless of quantity)
    - choice(unclear,unclear,...) -> FIRST alternative (documented choice)
    - abbr -> as written ; expan(abbr+ex) -> abbr text + ex text
  text_diplomatic: what is physically on the object.
    - choice(sic,corr) -> sic ; supplied -> dropped
    - unclear/sic/del/surplus/add -> included ; gap -> '#'
Line breaks, page breaks, spaces, milestones and <g> symbols become a single
space. <note>, <bibl>, <ptr>, <listBibl>, <citedRange>, <rdg> are skipped;
<app> keeps its <lem>.

Language is fixed to the edition's own tag: san-Latn (DHARMA has one file
tagged 'san-Ltn', accepted because it starts with 'san'). No transliteration
conversion is applied: the source IAST-like scheme is kept unmixed.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEI = "http://www.tei-c.org/ns/1.0"
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

SIDDHAM_DIR = PROJECT_ROOT / "data" / "sanskrit" / "siddham" / "20190221"
DHARMA_REPOS = {
    "tfb-maitraka-epigraphy":
        "b7a8ff33acb59c187b05c10e0f99a5a83fa7e116",
    "tfa-sii-epigraphy":
        "ee6061138af736912ef91f1cfa5e7829999fd848",
}
OUT_JSONL = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_parsed.jsonl"
OUT_SUMMARY = PROJECT_ROOT / "results" / "sanskrit" / "parse_summary.json"

SKIP_TAGS = {"note", "bibl", "ptr", "listBibl", "citedRange", "rdg"}
BREAK_TAGS = {"lb", "pb", "space", "g", "milestone"}


def local(el):
    return etree.QName(el).localname


def text_of(el):
    return "".join(el.itertext())


def walk(el, mode, stats):
    """Return text for one element under the documented reading rules."""
    if not isinstance(el.tag, str):
        return ""
    tag = local(el)
    if tag in SKIP_TAGS:
        return " "
    if tag in BREAK_TAGS:
        return " "
    if tag == "gap":
        stats["gap_unknown" if el.get("extent") == "unknown"
              else "gap_known"] += 1
        return " # "
    if tag == "supplied":
        stats["supplied"] += 1
        return "" if mode == "diplomatic" else container_text(el, mode, stats)
    if tag == "del":
        stats["del"] += 1
        return container_text(el, mode, stats) if mode == "diplomatic" else ""
    if tag == "surplus":
        stats["surplus"] += 1
        return container_text(el, mode, stats) if mode == "diplomatic" else ""
    if tag == "unclear":
        stats["unclear"] += 1
        return "".join(walk(child, mode, stats) for child in el)
    if tag == "choice":
        children = [c for c in el if isinstance(c.tag, str)]
        tags = [local(c) for c in children]
        if "sic" in tags and "corr" in tags:
            stats["sic_corr"] += 1
            chosen = [c for c in children
                      if local(c) == ("sic" if mode == "diplomatic" else "corr")]
            return "".join(container_text(c, mode, stats) for c in chosen)
        if children and all(t == "unclear" for t in tags):
            stats["ambiguous_choice"] += 1
            return container_text(children[0], mode, stats)
        return "".join(container_text(c, mode, stats) for c in children)
    if tag == "sic":
        stats["sic_standalone"] += 1
        return container_text(el, mode, stats)
    if tag == "app":
        lemma = el.find(f"{{{TEI}}}lem")
        return walk(lemma, mode, stats) if lemma is not None else ""
    if tag == "abbr":
        stats["abbr"] += 1
        return container_text(el, mode, stats)
    if tag in ("orig", "reg", "expan", "ex", "corr", "add", "num", "subst",
               "damage", "hi", "foreign", "seg", "p", "l", "lg", "ab",
               "div", "textpart", "s", "w"):
        return container_text(el, mode, stats)
    # text node or unknown wrapper: keep text, recurse children
    return container_text(el, mode, stats)


def normalise(raw):
    raw = raw.replace("\u00a0", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"(?:#\s*)+", "# ", raw).strip()
    return raw


def container_text(el, mode, stats):
    """Text of a wrapper element, preserving tails around comments/PIs."""
    out = [el.text or ""]
    for child in el:
        if isinstance(child.tag, str):
            out.append(walk(child, mode, stats))
        out.append(child.tail or "")
    return "".join(out)


def extract(edition, stats):
    """Parse both readings; stats are counted once (constituted pass only)."""
    constituted_stats = Counter()
    constituted = normalise(
        container_text(edition, "constituted", constituted_stats))
    diplomatic = normalise(
        container_text(edition, "diplomatic", Counter()))
    stats.update(constituted_stats)
    return constituted, diplomatic


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_siddham():
    rows = []
    for path in sorted(SIDDHAM_DIR.glob("*.xml")):
        root = etree.parse(str(path)).getroot()
        edition = root.find(f".//{{{TEI}}}div[@type='edition']")
        if edition is None:
            continue
        stats = Counter()
        constituted, diplomatic = extract(edition, stats)
        idno = (root.findtext(f".//{{{TEI}}}idno[@type='filename']")
                or path.stem)
        title = root.findtext(f".//{{{TEI}}}title") or ""
        rows.append({
            "id": f"siddham:{idno}",
            "source": "siddham_20190221",
            "text": constituted,
            "language": "san-Latn",
            "metadata": {
                "title": title.strip(),
                "idno": idno,
                "text_diplomatic": diplomatic,
                "place": None,
                "date": None,
                "place_date_source": "absent: TEI header is a dummy header "
                                     "(repository='empty'); no spreadsheet in "
                                     "Zenodo record 2574901",
                "license": "CC BY-SA 4.0 (record metadata)",
                "source_record": "https://doi.org/10.5281/zenodo.2574901",
                "source_version": "20190221",
                "source_file": path.name,
                "file_sha256": sha256(path),
                "counts": dict(stats),
            },
        })
    return rows


def parse_dharma():
    rows = []
    skipped = []
    for repo, commit in DHARMA_REPOS.items():
        repo_dir = PROJECT_ROOT / "external" / "dharma" / repo
        by_idno = {}
        for path in sorted(repo_dir.rglob("*.xml")):
            try:
                root = etree.parse(str(path)).getroot()
            except etree.XMLSyntaxError as exc:
                skipped.append({"repo": repo, "file": path.name,
                                "reason": f"XMLSyntaxError: {exc}"})
                continue
            editions = [div for div in root.iter(f"{{{TEI}}}div")
                        if div.get("type") == "edition"
                        and (div.get(XML_LANG) or "").lower().startswith("san")]
            if not editions:
                continue
            idno = (root.findtext(f".//{{{TEI}}}idno[@type='filename']")
                    or path.stem)
            rel = str(path.relative_to(repo_dir)).replace("\\", "/")
            by_idno.setdefault(idno, []).append((rel, path, root, editions))

        for idno, versions in sorted(by_idno.items()):
            # Prefer the edited tree; the repo ships the same inscription in
            # workflow-output/editedxml/ and xml-provisional/ (85 pairs, text
            # similarity ~0.995 in spot checks).
            versions.sort(key=lambda item: (
                0 if "editedxml" in item[0] else 1, item[0]))
            rel, path, root, editions = versions[0]
            stats = Counter()
            texts = []
            for edition in editions:
                constituted, diplomatic = extract(edition, stats)
                texts.append((constituted, diplomatic))
            constituted = normalise(" ".join(t for t, _ in texts))
            diplomatic = normalise(" ".join(d for _, d in texts))
            rows.append({
                "id": f"dharma:{repo}:{idno}",
                "source": f"dharma_{repo}",
                "text": constituted,
                "language": "san-Latn",
                "metadata": {
                    "title": (root.findtext(f".//{{{TEI}}}title") or "").strip(),
                    "idno": idno,
                    "text_diplomatic": diplomatic,
                    "place": root.findtext(
                        f".//{{{TEI}}}msIdentifier/{{{TEI}}}settlement"),
                    "date": root.findtext(f".//{{{TEI}}}origDate"),
                    "place_date_source": "TEI header (settlement/origDate) "
                                         "where present, else null",
                    "license_in_file": "CC BY-SA 4.0 (TEI <licence>)",
                    "license_repo_LICENCE_txt": "CC BY 4.0 (Attribution 4.0 "
                                                "International)",
                    "repo": f"https://github.com/erc-dharma/{repo}",
                    "commit": commit,
                    "source_file": rel,
                    "duplicate_files": [v[0] for v in versions[1:]],
                    "file_sha256": sha256(path),
                    "counts": dict(stats),
                },
            })
    return rows, skipped


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    siddham = parse_siddham()
    dharma, skipped = parse_dharma()
    rows = siddham + dharma
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_source = Counter(row["source"] for row in rows)
    total_chars = sum(len(row["text"]) for row in rows)
    chars_by_source = Counter()
    for row in rows:
        chars_by_source[row["source"]] += len(row["text"])
    gap_rows = [row for row in rows if "#" in row["text"]]
    summary = {
        "total_records": len(rows),
        "by_source": dict(by_source),
        "total_text_chars": total_chars,
        "chars_by_source": dict(chars_by_source),
        "records_with_gap_marker": len(gap_rows),
        "dharma_skipped_xml": skipped,
        "text_len_stats": {
            "min": min(len(r["text"]) for r in rows),
            "max": max(len(r["text"]) for r in rows),
            "mean": round(total_chars / len(rows), 2),
        },
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"[parsed] {len(rows)} records -> {OUT_JSONL}")
    for source, count in by_source.most_common():
        print(f"  {source:<32} {count:>4} texts, "
              f"{chars_by_source[source]:>8} chars")
    print(f"  total chars: {total_chars}, records with '#': {len(gap_rows)}")
    print(f"  DHARMA skipped XML: {len(skipped)}")
    for item in skipped:
        print(f"    {item['repo']}/{item['file']}: {item['reason'][:90]}")
    for label in ("siddham", "dharma"):
        sample = next(r for r in rows if r["source"].startswith(label))
        print(f"\n--- sample {label}: {sample['id']} ---")
        print(f"  constituted: {sample['text'][:220]}")
        print(f"  diplomatic:   {sample['metadata']['text_diplomatic'][:220]}")


if __name__ == "__main__":
    main()
