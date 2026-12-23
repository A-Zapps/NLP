"""Layer 8: duplicate grouping and group-wise 80/10/10 split.

Grouping rule (proposed; waits for user confirmation before splitting):
  A. Copy rule: titles that differ only by copy markers
     ("primary copy", "secondary copy", "duplicate", "primary (...)",
     "secondary (...)") are the same inscription -> same group.
  B. Near-duplicate text rule: char 5-gram Jaccard >= 0.5 on the constituted
     text with '#' gap markers removed -> same group.
     Threshold justification (measured on the 518 parsed texts): only 6 pairs
     score >= 0.5 (0.545-0.708) and the next band is 191 pairs at 0.3-0.5,
     which are ordinary formulaic parallels between different charters.
     0.5 therefore catches copies/seal legends/Badva yupa formulae at the cost
     of merging just 11 of 518 texts.

Run without --confirm to print the 10 example groups and write
results/sanskrit/sanskrit_group_examples.csv only. Run with --confirm to
write data/sanskrit/sanskrit_corpus.jsonl (id, source, text, language,
metadata, group_id, split) and results/sanskrit/sanskrit_split_summary.json.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARSED = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_parsed.jsonl"
CORPUS = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl"
OUT_DIR = PROJECT_ROOT / "results" / "sanskrit"

COPY_MARKERS = re.compile(
    r"(?:[:\s,]+(?:primary\s*\([^)]*\)|secondary\s*\([^)]*\)|"
    r"primary copy|secondary copy|primary|secondary|duplicate|copy))+$",
    re.I)


def title_key(title):
    text = title.strip().lower()
    text = COPY_MARKERS.sub("", text).strip(" ,:")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def shingles(text, n=5):
    text = re.sub(r"[#\s]+", " ", text).strip()
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def build_groups(rows, threshold):
    n = len(rows)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # A. copy-marker titles: only merge when the RAW titles differ (so a copy
    # marker was stripped) but the normalised titles are equal. Distinct
    # inscriptions that merely share a generic title (e.g. three different
    # "Kisipidi Stone Inscription" texts) are NOT merged by this rule.
    by_title = defaultdict(list)
    for i, row in enumerate(rows):
        by_title[title_key(row["metadata"].get("title", ""))].append(i)
    title_links = []
    for key, members in by_title.items():
        raw_titles = {rows[i]["metadata"].get("title", "").strip().lower()
                      for i in members}
        if len(members) > 1 and len(raw_titles) > 1:
            for member in members[1:]:
                union(members[0], member)
            title_links.append([rows[i]["id"] for i in members])

    # B. text similarity
    grams = [shingles(row["text"]) for row in rows]
    index = defaultdict(list)
    for idx, gs in enumerate(grams):
        for gram in gs:
            index[gram].append(idx)
    pairs = Counter()
    for posting in index.values():
        if len(posting) < 2 or len(posting) > 80:
            continue
        for i in range(len(posting)):
            for j in range(i + 1, len(posting)):
                pairs[(posting[i], posting[j])] += 1
    text_links = []
    for (i, j), overlap in pairs.items():
        union_ = len(grams[i]) + len(grams[j]) - overlap
        jac = overlap / union_ if union_ else 0.0
        if jac >= threshold:
            union(i, j)
            text_links.append({"a": rows[i]["id"], "b": rows[j]["id"],
                               "jaccard": round(jac, 4)})

    components = defaultdict(list)
    for i in range(n):
        components[find(i)].append(i)
    group_of = {}
    for members in components.values():
        gid = "g_" + rows[min(members)]["id"].replace(":", "_")
        gid = gid[:120]
        for member in members:
            group_of[rows[member]["id"]] = gid
    return group_of, title_links, text_links, components


def assign_split(group_ids, seed=42):
    """Seeded 80/10/10 by group, stratified roughly by group size order."""
    rng = random.Random(seed)
    ordered = sorted(group_ids)
    rng.shuffle(ordered)
    total = len(group_ids)
    n_valid = max(1, round(total * 0.10))
    n_test = max(1, round(total * 0.10))
    n_train = total - n_valid - n_test
    split = {}
    for idx, gid in enumerate(ordered):
        if idx < n_train:
            split[gid] = "train"
        elif idx < n_train + n_valid:
            split[gid] = "valid"
        else:
            split[gid] = "test"
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirm", action="store_true",
                        help="write the final corpus JSONL and split")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows = [json.loads(line) for line in open(PARSED, encoding="utf-8")]
    group_of, title_links, text_links, components = build_groups(
        rows, args.threshold)
    multi = sorted((m for m in components.values() if len(m) > 1),
                   key=lambda m: (-len(m), min(m)))

    print(f"[groups] {len(components)} groups for {len(rows)} texts; "
          f"{len(multi)} multi-text groups covering "
          f"{sum(len(m) for m in multi)} texts")
    print(f"[title links] {len(title_links)}; [text links] {len(text_links)}")
    for link in text_links:
        print(f"  text link {link['a']} ~ {link['b']} jaccard={link['jaccard']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    example_rows = []
    print("\n=== 10 example groups ===")
    for rank, members in enumerate(multi[:10], start=1):
        gid = group_of[rows[members[0]]["id"]]
        print(f"\nGroup {rank} ({gid}) size={len(members)}")
        for member in members:
            row = rows[member]
            print(f"  - {row['id']}: {row['metadata'].get('title', '')[:90]}")
            print(f"      text[:110]: {row['text'][:110]}")
            example_rows.append({
                "example_rank": rank, "group_id": gid,
                "group_size": len(members), "id": row["id"],
                "source": row["source"],
                "title": row["metadata"].get("title", ""),
                "text_preview": row["text"][:160],
            })
    with open(OUT_DIR / "sanskrit_group_examples.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(example_rows[0].keys()))
        writer.writeheader()
        writer.writerows(example_rows)
    print(f"\n[saved] {OUT_DIR / 'sanskrit_group_examples.csv'}")

    if not args.confirm:
        print("\n[awaiting confirmation] no corpus JSONL or split written. "
              "Re-run with --confirm after the grouping rule is approved.")
        return

    group_ids = sorted(set(group_of.values()))
    split_of = assign_split(group_ids, args.seed)
    with open(CORPUS, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            gid = group_of[row["id"]]
            metadata = dict(row["metadata"])
            metadata["group_id"] = gid
            metadata["split"] = split_of[gid]
            metadata["usable"] = (
                len(row["text"].replace("#", "").strip()) >= 40
                and row["text"].count("#") / max(1, len(row["text"])) <= 0.2)
            out = {
                "id": row["id"],
                "source": row["source"],
                "text": row["text"],
                "language": row["language"],
                "metadata": metadata,
                "group_id": gid,
                "split": split_of[gid],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    text_split = Counter()
    group_split = defaultdict(set)
    for row in rows:
        gid = group_of[row["id"]]
        text_split[split_of[gid]] += 1
        group_split[gid].add(split_of[gid])
    leakage = [gid for gid, splits in group_split.items() if len(splits) > 1]
    summary = {
        "n_texts": len(rows),
        "n_groups": len(group_ids),
        "n_multi_text_groups": len(multi),
        "texts_in_multi_groups": sum(len(m) for m in multi),
        "threshold_jaccard": args.threshold,
        "seed": args.seed,
        "texts_by_split": dict(text_split),
        "groups_by_split": dict(Counter(split_of.values())),
        "groups_in_multiple_splits": leakage,
        "title_links": title_links,
        "text_links": text_links,
    }
    (OUT_DIR / "sanskrit_split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {CORPUS}")
    print(f"[split] texts={dict(text_split)} groups={summary['groups_by_split']}")
    print(f"[leakage] groups in more than one split: {len(leakage)}")


if __name__ == "__main__":
    main()
