"""Layer 8: evidence for the duplicate-grouping rule.

1. Lists Siddham titles that look like primary/secondary/duplicate copies.
2. Computes char 5-gram Jaccard for every pair of texts that share at least
   one shingle, and prints the similarity distribution so the threshold is
   chosen from data rather than guessed.
3. Shows the candidate groups at a few thresholds.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARSED = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_parsed.jsonl"

COPY_PATTERN = re.compile(
    r"\b(primary copy|secondary copy|duplicate|primary|secondary|copy)\b", re.I)


def shingles(text, n=5):
    text = re.sub(r"[#\s]+", " ", text).strip()
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(line) for line in open(PARSED, encoding="utf-8")]
    print(f"[loaded] {len(rows)} texts")

    print("\n=== titles containing copy/duplicate/primary/secondary ===")
    for row in rows:
        title = row["metadata"].get("title", "")
        if COPY_PATTERN.search(title):
            print(f"  {row['id']:<34} {title}")

    grams = [shingles(row["text"]) for row in rows]
    index = defaultdict(list)
    for idx, gs in enumerate(grams):
        for g in gs:
            index[g].append(idx)
    pairs = Counter()
    for posting in index.values():
        if len(posting) < 2 or len(posting) > 60:
            continue
        for i in range(len(posting)):
            for j in range(i + 1, len(posting)):
                pairs[(posting[i], posting[j])] += 1
    scored = []
    for (i, j), overlap in pairs.items():
        union = len(grams[i]) + len(grams[j]) - overlap
        jac = overlap / union if union else 0.0
        scored.append((jac, i, j))
    scored.sort(reverse=True)

    print(f"\n[pairs] {len(scored)} candidate pairs sharing >=1 shingle")
    buckets = Counter()
    for jac, _, _ in scored:
        if jac >= 0.9:
            buckets[">=0.9"] += 1
        elif jac >= 0.8:
            buckets["0.8-0.9"] += 1
        elif jac >= 0.7:
            buckets["0.7-0.8"] += 1
        elif jac >= 0.6:
            buckets["0.6-0.7"] += 1
        elif jac >= 0.5:
            buckets["0.5-0.6"] += 1
        elif jac >= 0.3:
            buckets["0.3-0.5"] += 1
        else:
            buckets["<0.3"] += 1
    print("=== Jaccard distribution of candidate pairs ===")
    for key in (">=0.9", "0.8-0.9", "0.7-0.8", "0.6-0.7", "0.5-0.6",
                "0.3-0.5", "<0.3"):
        print(f"  {key:<10} {buckets.get(key, 0)}")

    for threshold in (0.5, 0.6, 0.7, 0.8):
        parent = list(range(len(rows)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for jac, i, j in scored:
            if jac >= threshold:
                union(i, j)
        sizes = Counter(find(i) for i in range(len(rows)))
        multi = [s for s in sizes.values() if s > 1]
        print(f"\n[threshold {threshold}] groups>1: {len(multi)}, "
              f"texts in multi-groups: {sum(multi)}, max group: {max(multi, default=1)}")

    print("\n=== top 20 most similar pairs (any threshold) ===")
    for jac, i, j in scored[:20]:
        print(f"  {jac:.3f}  {rows[i]['id']:<34} ~ {rows[j]['id']}")
        print(f"         {rows[i]['metadata'].get('title', '')[:70]}")
        print(f"         {rows[j]['metadata'].get('title', '')[:70]}")

    out = PROJECT_ROOT / "results" / "sanskrit" / "near_duplicate_pairs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "n_texts": len(rows),
        "n_pairs_sharing_shingle": len(scored),
        "buckets": dict(buckets),
        "top_pairs": [{"jaccard": round(j, 4), "a": rows[i]["id"],
                       "b": rows[j]["id"]} for j, i, j in scored[:50]],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
