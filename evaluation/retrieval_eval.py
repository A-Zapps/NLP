"""Layer 6: retrieval evaluation — Aeneas embeddings vs TF-IDF char n-grams.

Relevance definition (confirmed with the user, see docs/relevance_definition.md):
a candidate inscription is a relevant parallel of the query iff
  1. candidate.region_sub == query.region_sub (same province; non-null), and
  2. their date ranges overlap: candidate.date_min <= query.date_max and
     query.date_min <= candidate.date_max
     (candidate must have non-null dates with date_min <= date_max).

Pools
- Queries: seeded sample of held-out test inscriptions (id % 10 == 3) with
  region_sub, model-valid dates, clean text accepted by Aeneas
  (evaluation/query_sampling.py).
- Candidates: the Aeneas training retrieval pool (retrieval['emb_k'] ids,
  144,196 training inscriptions). TF-IDF scores are masked to exactly the
  same ids. Held-out test ids are never in the pool; the query id is also
  explicitly excluded from both systems' rankings.

Metrics for k in {1, 5, 10, 20}:
- recall@k    = mean over queries of |relevant in top k| / |all relevant|;
- hit@k       = fraction of queries with at least one relevant in top k;
- precision@k = mean over queries of |relevant in top k| / k.

Outputs (three required tables + a detailed predictions log):
- results/retrieval_overall.csv
- results/retrieval_by_period.csv
- results/retrieval_by_region.csv
- results/retrieval_predictions.csv
"""

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.query_sampling import (  # noqa: E402
    period_of,
    select_eval_queries,
)
from evaluation.stats import (  # noqa: E402
    bootstrap_mean_ci,
    bootstrap_proportion_ci,
)

AENEAS_NAME = "aeneas_embedding"
TFIDF_NAME = "tfidf_char35"


def date_ranges_overlap(a_min, a_max, b_min, b_max):
    """Inclusive overlap of two closed date intervals."""
    return a_min <= b_max and b_min <= a_max


def candidate_is_relevant(query, candidate):
    """Relevance rule: same non-null region_sub + overlapping valid dates."""
    if query.get("region_sub") is None:
        return False
    if candidate.get("region_sub") != query["region_sub"]:
        return False
    c_min, c_max = candidate.get("date_min"), candidate.get("date_max")
    if c_min is None or c_max is None or c_min > c_max:
        return False
    return date_ranges_overlap(
        query["date_min"], query["date_max"], c_min, c_max)


def score_ranking(ranked_ids, relevant_ids, ks):
    """Compute recall/hit/precision at each k for one ranked id list."""
    relevant = set(relevant_ids)
    n_relevant = len(relevant)
    scores = {}
    for k in ks:
        top = ranked_ids[:k]
        hits = sum(1 for candidate_id in top if candidate_id in relevant)
        scores[k] = {
            "hits": hits,
            "recall": hits / n_relevant if n_relevant else None,
            "hit": 1 if hits > 0 else 0,
            "precision": hits / k,
        }
    return scores


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, ks, group_field=None, bootstrap_iterations=2000, seed=42):
    """Aggregate per-query metrics into long-format rows with 95% CIs."""
    groups = sorted({row[group_field] for row in rows}) if group_field else [None]
    out = []
    for group in groups:
        for system in (AENEAS_NAME, TFIDF_NAME):
            base = [r for r in rows if r["system"] == system
                    and (group is None or r[group_field] == group)]
            if not base:
                continue
            for k in ks:
                recall_mean, recall_lo, recall_hi = bootstrap_mean_ci(
                    [r["recall"][k] for r in base], bootstrap_iterations, seed)
                hit_mean, hit_lo, hit_hi = bootstrap_proportion_ci(
                    [r["hit"][k] for r in base], bootstrap_iterations, seed)
                precision_mean, precision_lo, precision_hi = bootstrap_mean_ci(
                    [r["precision"][k] for r in base], bootstrap_iterations, seed)
                out.append({
                    (group_field or "group"): (
                        group if group is not None else "all"),
                    "system": system,
                    "k": k,
                    "n_queries": len(base),
                    "mean_relevant_candidates": round(
                        sum(r["n_relevant"] for r in base) / len(base), 2),
                    "recall_at_k": round(recall_mean, 6),
                    "recall_ci_low": round(recall_lo, 6),
                    "recall_ci_high": round(recall_hi, 6),
                    "hit_at_k": round(hit_mean, 6),
                    "hit_ci_low": round(hit_lo, 6),
                    "hit_ci_high": round(hit_hi, 6),
                    "precision_at_k": round(precision_mean, 6),
                    "precision_ci_low": round(precision_lo, 6),
                    "precision_ci_high": round(precision_hi, 6),
                })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--tfidf-index", default=str(
        PROJECT_ROOT / "results" / "cache" / "tfidf_char35"))
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ks", default="1,5,10,20")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--tag", default="",
                        help="suffix for output files, e.g. 300")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    if max(ks) > args.top_k:
        raise ValueError("--top-k must be >= max k")

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    records_by_id = {int(r["id"]): r for r in records}
    sample = select_eval_queries(records, args.sample_size, args.seed)
    print(f"[sample] {len(sample)} held-out queries (seed={args.seed})")

    # Late imports keep the pure helper functions testable without JAX.
    from backend.aeneas_api import retrieve_ids
    from backend.model_loader import get_resources
    from baselines.tfidf_retrieval import TfidfCharRetriever

    res = get_resources()
    pool_ids = [int(i) for i in res.retrieval["emb_k"]]
    pool_set = set(pool_ids)
    print(f"[pool] aeneas training retrieval pool: {len(pool_ids)} ids")

    # TF-IDF index was trained on led.json train records (id % 10 not 3/4);
    # mask its scores to the identical Aeneas pool (69 train records lack an
    # Aeneas embedding and are therefore removed from the TF-IDF ranking too).
    retriever = TfidfCharRetriever.load(args.tfidf_index)
    train_ids_in_index_order = [
        int(r["id"]) for r in records if int(r["id"]) % 10 not in (3, 4)]
    if len(train_ids_in_index_order) != retriever.n_docs:
        raise ValueError(
            f"TF-IDF index has {retriever.n_docs} docs, train split has "
            f"{len(train_ids_in_index_order)}; rebuild the index")
    tfidf_outside_pool = [
        idx for idx, record_id in enumerate(train_ids_in_index_order)
        if record_id not in pool_set]
    print(f"[tfidf] matrix {retriever.matrix.shape}; masking "
          f"{len(tfidf_outside_pool)} non-pool train docs")

    # Candidate metadata grouped by region_sub for fast relevance lookup.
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

    prediction_rows = []
    metric_rows = []
    excluded = 0
    t0 = time.perf_counter()
    for qi, (query, text) in enumerate(sample, start=1):
        query_id = int(query["id"])
        # Defensive check: held-out query is never in the training pool.
        assert query_id not in pool_set
        relevant_ids = {
            candidate_id
            for candidate_id, c_min, c_max in candidates_by_region.get(
                query["region_sub"], [])
            if date_ranges_overlap(
                query["date_min"], query["date_max"], c_min, c_max)
        }
        if not relevant_ids:
            excluded += 1
            print(f"[skip] query id={query_id}: 0 relevant candidates in pool")
            continue

        aeneas_hits = retrieve_ids(
            text, top_k=args.top_k, include_test=False, exclude_id=query_id)
        aeneas_ranked = [hit["id"] for hit in aeneas_hits]
        aeneas_scores = [hit["score"] for hit in aeneas_hits]

        query_index = train_ids_in_index_order.index(query_id) \
            if query_id in pool_set else None
        exclude_indices = tfidf_outside_pool + (
            [query_index] if query_index is not None else [])
        tfidf_hits = retriever.search(
            text, top_k=args.top_k, exclude_indices=exclude_indices)
        tfidf_ranked = [train_ids_in_index_order[doc_idx]
                        for doc_idx, _ in tfidf_hits]
        tfidf_scores = [score for _, score in tfidf_hits]

        for system, ranked, scores in (
            (AENEAS_NAME, aeneas_ranked, aeneas_scores),
            (TFIDF_NAME, tfidf_ranked, tfidf_scores),
        ):
            if query_id in ranked:
                ranked = [cid for cid in ranked if cid != query_id]
            ranking_scores = score_ranking(ranked, relevant_ids, ks)
            metric_rows.append({
                "query_id": query_id,
                "region_sub": query["region_sub"],
                "period": period_of(query),
                "system": system,
                "n_relevant": len(relevant_ids),
                "recall": {k: ranking_scores[k]["recall"] for k in ks},
                "hit": {k: ranking_scores[k]["hit"] for k in ks},
                "precision": {k: ranking_scores[k]["precision"] for k in ks},
            })
            for rank, (candidate_id, score) in enumerate(
                    zip(ranked, scores), start=1):
                prediction_rows.append({
                    "query_id": query_id, "system": system, "rank": rank,
                    "candidate_id": candidate_id, "score": round(float(score), 6),
                    "relevant": int(candidate_id in relevant_ids),
                    "query_region_sub": query["region_sub"],
                    "query_date_min": query["date_min"],
                    "query_date_max": query["date_max"],
                    "query_period": period_of(query),
                })

        if qi % 10 == 0 or qi == len(sample):
            print(f"[progress] {qi}/{len(sample)} evaluated={len(metric_rows) // 2} "
                  f"excluded={excluded} elapsed={time.perf_counter() - t0:.1f}s",
                  flush=True)

    out_dir = Path(args.output_dir)
    suffix = f"_{args.tag}" if args.tag else ""
    overall = aggregate(metric_rows, ks,
                        bootstrap_iterations=args.bootstrap_iterations,
                        seed=args.seed)
    by_period = aggregate(metric_rows, ks, group_field="period",
                          bootstrap_iterations=args.bootstrap_iterations,
                          seed=args.seed)
    by_region = aggregate(metric_rows, ks, group_field="region_sub",
                          bootstrap_iterations=args.bootstrap_iterations,
                          seed=args.seed)

    # Query date-range widths (requested in Layer 7b item 3).
    query_stats = []
    groups = [("all", sample)] + [
        (period, [pair for pair in sample if period_of(pair[0]) == period])
        for period in sorted({period_of(q) for q, _ in sample})
    ]
    for group, pairs in groups:
        widths = [q["date_max"] - q["date_min"] for q, _ in pairs]
        query_stats.append({
            "group": group,
            "n_queries": len(widths),
            "mean_date_range_width_years": round(sum(widths) / len(widths), 2),
            "median_date_range_width_years": round(
                sorted(widths)[len(widths) // 2], 2),
            "min_date_range_width_years": min(widths),
            "max_date_range_width_years": max(widths),
            "mean_relevant_candidates": round(
                sum(r["n_relevant"] for r in metric_rows
                    if r["query_id"] in {q["id"] for q, _ in pairs})
                / (2 * len(pairs)), 2),
        })

    write_csv(out_dir / f"retrieval_overall{suffix}.csv", overall)
    write_csv(out_dir / f"retrieval_by_period{suffix}.csv", by_period)
    write_csv(out_dir / f"retrieval_by_region{suffix}.csv", by_region)
    write_csv(out_dir / f"retrieval_predictions{suffix}.csv", prediction_rows)
    write_csv(out_dir / f"retrieval_query_stats{suffix}.csv", query_stats)

    print(f"\n[evaluated] {len(metric_rows) // 2} queries, "
          f"excluded (no relevant candidates): {excluded}")
    print("\n=== Headline retrieval metrics: hit@k and precision@k "
          "(95% bootstrap CI) ===")
    print(f"{'k':>3} | {'system':<16} | {'hit@k [CI]':<24} | "
          f"{'precision@k [CI]':<26} | {'n':>4}")
    for row in overall:
        print(f"{row['k']:>3} | {row['system']:<16} | "
              f"{row['hit_at_k']:.4f} [{row['hit_ci_low']:.4f},"
              f"{row['hit_ci_high']:.4f}]".ljust(39) + " | "
              f"{row['precision_at_k']:.4f} [{row['precision_ci_low']:.4f},"
              f"{row['precision_ci_high']:.4f}]".ljust(41)
              + f" | {row['n_queries']:>4}")
    print("\n[note] recall@k is stored in the CSV only; it is tiny because "
          "the relevance proxy has thousands of relevant candidates per query.")
    print("\n=== By period (k=5, hit/precision) ===")
    for row in by_period:
        if row["k"] == 5:
            print(f"  {row['period']:<38} {row['system']:<16} "
                  f"n={row['n_queries']:>3} "
                  f"hit@5={row['hit_at_k']:.4f} "
                  f"[{row['hit_ci_low']:.4f},{row['hit_ci_high']:.4f}] "
                  f"precision@5={row['precision_at_k']:.4f}")
    print("\n=== Query date-range width ===")
    for row in query_stats:
        print(f"  {row['group']:<38} n={row['n_queries']:>3} "
              f"mean={row['mean_date_range_width_years']:.1f}y "
              f"median={row['median_date_range_width_years']:.1f}y")
    print(f"\n[saved] {out_dir / f'retrieval_overall{suffix}.csv'}")
    print(f"[saved] {out_dir / f'retrieval_by_period{suffix}.csv'}")
    print(f"[saved] {out_dir / f'retrieval_by_region{suffix}.csv'}")
    print(f"[saved] {out_dir / f'retrieval_predictions{suffix}.csv'}")
    print(f"[saved] {out_dir / f'retrieval_query_stats{suffix}.csv'}")


if __name__ == "__main__":
    main()
