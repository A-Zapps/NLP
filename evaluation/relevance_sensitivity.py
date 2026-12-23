"""Layer 7b item 3 sensitivity check: widen query date ranges by +/-50 years.

Reuses the saved top-20 rankings from retrieval_eval.py, so no model calls are
repeated. This is a sensitivity check only; the primary relevance rule remains
strict date-range overlap (margin 0).
"""

import argparse
import csv
import json
from pathlib import Path
import pickle
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.retrieval_eval import (  # noqa: E402
    AENEAS_NAME,
    TFIDF_NAME,
    date_ranges_overlap,
    score_ranking,
)
from evaluation.stats import (  # noqa: E402
    bootstrap_mean_ci,
    bootstrap_proportion_ci,
)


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
    parser.add_argument("--margin", type=int, default=50)
    parser.add_argument("--tag", default="300")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ks", default="1,5,10,20")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "results" / "retrieval_sensitivity_margin50_300.csv"))
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",") if k.strip()]

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    records_by_id = {int(r["id"]): r for r in records}
    pool_ids = [int(k) for k in pickle.load(open(args.embeddings, "rb")).keys()
                if int(k) % 10 not in (3, 4)]

    candidates_by_region = {}
    for candidate_id in pool_ids:
        record = records_by_id[candidate_id]
        c_min, c_max = record.get("date_min"), record.get("date_max")
        if record.get("region_sub") is None or c_min is None or c_max is None:
            continue
        if c_min > c_max:
            continue
        candidates_by_region.setdefault(record["region_sub"], []).append(
            (candidate_id, c_min, c_max))

    predictions = list(csv.DictReader(open(args.predictions, newline="",
                                            encoding="utf-8")))
    ranked = {}
    for row in predictions:
        key = (int(row["query_id"]), row["system"])
        ranked.setdefault(key, []).append(
            (int(row["rank"]), int(row["candidate_id"])))
    for key in ranked:
        ranked[key] = [cid for _, cid in sorted(ranked[key])][:args.top_k]

    metric_rows = []
    for query_id in sorted({int(r["query_id"]) for r in predictions}):
        query = records_by_id[query_id]
        q_min = query["date_min"] - args.margin
        q_max = query["date_max"] + args.margin
        relevant = {
            candidate_id
            for candidate_id, c_min, c_max in candidates_by_region.get(
                query["region_sub"], [])
            if date_ranges_overlap(q_min, q_max, c_min, c_max)
        }
        if not relevant:
            continue
        for system in (AENEAS_NAME, TFIDF_NAME):
            scores = score_ranking(ranked.get((query_id, system), []),
                                   relevant, ks)
            metric_rows.append({
                "query_id": query_id, "system": system,
                "n_relevant": len(relevant),
                "recall": {k: scores[k]["recall"] for k in ks},
                "hit": {k: scores[k]["hit"] for k in ks},
                "precision": {k: scores[k]["precision"] for k in ks},
            })

    rows = []
    for system in (AENEAS_NAME, TFIDF_NAME):
        base = [r for r in metric_rows if r["system"] == system]
        for k in ks:
            recall, r_lo, r_hi = bootstrap_mean_ci(
                [r["recall"][k] for r in base], args.bootstrap_iterations)
            hit, h_lo, h_hi = bootstrap_proportion_ci(
                [r["hit"][k] for r in base], args.bootstrap_iterations)
            precision, p_lo, p_hi = bootstrap_mean_ci(
                [r["precision"][k] for r in base], args.bootstrap_iterations)
            rows.append({
                "system": system, "k": k, "n_queries": len(base),
                "mean_relevant_candidates": round(
                    sum(r["n_relevant"] for r in base) / len(base), 2),
                "hit_at_k": round(hit, 6),
                "hit_ci_low": round(h_lo, 6), "hit_ci_high": round(h_hi, 6),
                "precision_at_k": round(precision, 6),
                "precision_ci_low": round(p_lo, 6),
                "precision_ci_high": round(p_hi, 6),
                "recall_at_k": round(recall, 6),
                "recall_ci_low": round(r_lo, 6),
                "recall_ci_high": round(r_hi, 6),
            })
    write_csv(args.output, rows)
    print(f"[sensitivity] query intervals widened by +/-{args.margin} years; "
          f"{len(metric_rows) // 2} queries")
    print(f"{'k':>3} | {'system':<16} | {'hit@k [CI]':<30} | "
          f"{'precision@k [CI]':<30}")
    for row in rows:
        print(f"{row['k']:>3} | {row['system']:<16} | "
              f"{row['hit_at_k']:.4f} [{row['hit_ci_low']:.4f},"
              f"{row['hit_ci_high']:.4f}]".ljust(47) + " | "
              f"{row['precision_at_k']:.4f} [{row['precision_ci_low']:.4f},"
              f"{row['precision_ci_high']:.4f}]")
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
