"""Layer 7b item 4: near-duplicate queries and their effect on retrieval.

A query is flagged if the training pool contains an inscription with character
5-gram Jaccard similarity >= 0.9 (or an exactly equal normalised text).
Justification: 0.9 Jaccard means the two texts share at least 90% of their
5-gram sets, which catches copies/transcription variants but not ordinary
formulaic parallels. Threshold is configurable.

Outputs
- results/near_duplicates_{tag}.csv              one row per query
- results/near_duplicates_examples_{tag}.csv     top 10 example pairs
- results/retrieval_near_duplicate_impact_{tag}.csv  metrics with/without
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import pickle
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.make_benchmark import normalise_text  # noqa: E402
from evaluation.query_sampling import period_of  # noqa: E402
from evaluation.retrieval_eval import (  # noqa: E402
    AENEAS_NAME,
    TFIDF_NAME,
    candidate_is_relevant,
    score_ranking,
)
from evaluation.stats import (  # noqa: E402
    bootstrap_mean_ci,
    bootstrap_proportion_ci,
)


def shingles(text, n=5):
    if len(text) < n:
        return {text}
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default=str(
        PROJECT_ROOT / "results" / "retrieval_predictions_300.csv"))
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--embeddings", default=str(
        PROJECT_ROOT / "data" / "led_emb_xid117149994.pkl"))
    parser.add_argument("--tag", default="300")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ks", default="1,5,10,20")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",") if k.strip()]

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    records_by_id = {int(r["id"]): r for r in records}
    predictions = list(csv.DictReader(open(args.predictions, newline="",
                                            encoding="utf-8")))
    query_ids = sorted({int(r["query_id"]) for r in predictions})
    query_text = {qid: normalise_text(records_by_id[qid]["text"])
                  for qid in query_ids}
    query_grams = {qid: shingles(text) for qid, text in query_text.items()}
    all_query_grams = set().union(*query_grams.values())
    print(f"[near-dup] {len(query_ids)} queries, threshold Jaccard >= "
          f"{args.threshold} on character 5-grams")

    train = [(int(r["id"]), normalise_text(r["text"])) for r in records
             if int(r["id"]) % 10 not in (3, 4)]
    postings = defaultdict(list)
    train_sizes = []
    train_text = []
    for doc_idx, (candidate_id, text) in enumerate(train):
        grams = shingles(text)
        train_sizes.append(len(grams))
        train_text.append(text)
        for gram in grams & all_query_grams:
            postings[gram].append(doc_idx)
    print(f"[near-dup] scanned {len(train)} training texts")

    query_rows = []
    examples = []
    flagged = set()
    for qid in query_ids:
        grams = query_grams[qid]
        counts = Counter()
        for gram in grams:
            counts.update(postings.get(gram, ()))
        best = (0.0, None)
        near = []
        for doc_idx, overlap in counts.items():
            union = len(grams) + train_sizes[doc_idx] - overlap
            jaccard = overlap / union if union else 0.0
            if jaccard > best[0]:
                best = (jaccard, doc_idx)
            if jaccard >= args.threshold:
                near.append((jaccard, doc_idx))
        exact = train_text[best[1]] == query_text[qid] if best[1] is not None \
            else False
        is_flagged = exact or bool(near)
        if is_flagged:
            flagged.add(qid)
        query_rows.append({
            "query_id": qid,
            "n_near_duplicates": len(near),
            "best_candidate_id": train[best[1]][0] if best[1] is not None else "",
            "best_jaccard": round(best[0], 6),
            "exact_normalised_match": int(exact),
            "flagged": int(is_flagged),
        })
        if is_flagged and best[1] is not None:
            examples.append({
                "query_id": qid,
                "candidate_id": train[best[1]][0],
                "jaccard": round(best[0], 6),
                "exact_normalised_match": int(exact),
                "query_text": query_text[qid][:220],
                "candidate_text": train_text[best[1]][:220],
            })
    examples.sort(key=lambda row: -row["jaccard"])
    write_csv(PROJECT_ROOT / "results" / f"near_duplicates_{args.tag}.csv",
              query_rows)
    write_csv(PROJECT_ROOT / "results"
              / f"near_duplicates_examples_{args.tag}.csv", examples[:10])
    print(f"[near-dup] flagged {len(flagged)}/{len(query_ids)} queries "
          f"({len(flagged) / len(query_ids):.1%}); exact matches: "
          f"{sum(r['exact_normalised_match'] for r in query_rows)}")

    # Metrics with and without flagged queries, reusing saved rankings.
    pool_ids = [int(k) for k in pickle.load(open(args.embeddings, "rb")).keys()
                if int(k) % 10 not in (3, 4)]
    candidates_by_region = defaultdict(list)
    for candidate_id in pool_ids:
        record = records_by_id[candidate_id]
        c_min, c_max = record.get("date_min"), record.get("date_max")
        if record.get("region_sub") is None or c_min is None or c_max is None:
            continue
        if c_min > c_max:
            continue
        candidates_by_region[record["region_sub"]].append(
            (candidate_id, c_min, c_max))

    ranked = defaultdict(list)
    for row in predictions:
        ranked[(int(row["query_id"]), row["system"])].append(
            (int(row["rank"]), int(row["candidate_id"])))
    for key in ranked:
        ranked[key] = [cid for _, cid in sorted(ranked[key])][:args.top_k]

    impact = []
    for group_name, group_ids in (("all", set(query_ids)),
                                  ("without_near_duplicates",
                                   set(query_ids) - flagged)):
        for system in (AENEAS_NAME, TFIDF_NAME):
            base = []
            for qid in sorted(group_ids):
                query = records_by_id[qid]
                relevant = {
                    cid for cid, c_min, c_max in
                    candidates_by_region.get(query["region_sub"], [])
                    if candidate_is_relevant(query, {
                        "region_sub": query["region_sub"],
                        "date_min": c_min, "date_max": c_max})
                }
                if not relevant:
                    continue
                scores = score_ranking(ranked.get((qid, system), []),
                                       relevant, ks)
                base.append({"n_relevant": len(relevant),
                             "recall": {k: scores[k]["recall"] for k in ks},
                             "hit": {k: scores[k]["hit"] for k in ks},
                             "precision": {k: scores[k]["precision"]
                                           for k in ks}})
            for k in ks:
                hit, h_lo, h_hi = bootstrap_proportion_ci(
                    [r["hit"][k] for r in base], args.bootstrap_iterations)
                precision, p_lo, p_hi = bootstrap_mean_ci(
                    [r["precision"][k] for r in base], args.bootstrap_iterations)
                impact.append({
                    "group": group_name, "system": system, "k": k,
                    "n_queries": len(base),
                    "mean_relevant_candidates": round(
                        sum(r["n_relevant"] for r in base) / len(base), 2),
                    "hit_at_k": round(hit, 6),
                    "hit_ci_low": round(h_lo, 6),
                    "hit_ci_high": round(h_hi, 6),
                    "precision_at_k": round(precision, 6),
                    "precision_ci_low": round(p_lo, 6),
                    "precision_ci_high": round(p_hi, 6),
                })
    write_csv(PROJECT_ROOT / "results"
              / f"retrieval_near_duplicate_impact_{args.tag}.csv", impact)
    print("\n=== Retrieval with vs without near-duplicate queries (k=5) ===")
    for row in impact:
        if row["k"] == 5:
            print(f"  {row['group']:<24} {row['system']:<16} "
                  f"n={row['n_queries']:>3} hit@5={row['hit_at_k']:.4f} "
                  f"precision@5={row['precision_at_k']:.4f}")
    print(f"[saved] results/near_duplicates_{args.tag}.csv")
    print(f"[saved] results/near_duplicates_examples_{args.tag}.csv")
    print(f"[saved] results/retrieval_near_duplicate_impact_{args.tag}.csv")


if __name__ == "__main__":
    main()
