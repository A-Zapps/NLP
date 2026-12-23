"""Layer 9: Sanskrit character n-gram baseline -- OWN MODEL, NOT Aeneas.

Protocol (mirrors the Latin Layer 4/5 benchmark):
- Trained ONLY on the seeded grouped `train` split of
  `data/sanskrit/sanskrit_corpus.jsonl` (groups never cross splits).
- Interpolated add-k character n-gram, max order 6.  Orders 3..6 are scored
  on the validation and test splits; the order with the lowest validation
  perplexity is used for restoration.
- Gap sizes 1, 3, 5, 10, 20; gap types known ('?' * N) and unknown ('#').
  Only usable `test` texts without existing gap markers are used.  The gap
  start is seeded and identical for known and unknown, exactly as in Layer 4.
- Known gaps are filled left-to-right; unknown gaps pick the length in
  1..20 that maximises the left-context + right-window log-probability.  The
  model is never told the true gap length.
- Every output row carries the label "own model, NOT Aeneas".

Outputs:
  results/sanskrit_perplexity.csv          (per inscription, orders 3..6)
  results/sanskrit_perplexity_summary.csv  (aggregate per split and order)
  results/sanskrit_restoration.csv         (per benchmark instance)
  results/sanskrit_restoration_summary.csv (mean CER / exact match + 95% CI)
  results/sanskrit_restoration_config.json
"""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (  # noqa: E402
    character_error_rate,
    exact_match,
    levenshtein_distance,
)
from evaluation.stats import bootstrap_mean_ci, bootstrap_proportion_ci  # noqa: E402
from sanskrit.ngram_lm import (  # noqa: E402
    FastCharNgramLM,
    SANSKRIT_MODEL_LABEL,
    normalise_sanskrit_text,
)

CORPUS = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "cache" / "sanskrit_char_ngram.pkl"
GAP_SIZES = (1, 3, 5, 10, 20)
GAP_TYPES = ("known", "unknown")
ORDERS = (3, 4, 5, 6)
CONTEXT_MARGIN = 10
BENCHMARK_MARKERS = ("#", "_", "?")
SPLITS = ("train", "valid", "test")


def load_corpus(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return rows


def split_groups(rows):
    """Return {split: set(group_id)} and assert no group leaks across splits."""
    groups = {split: set() for split in SPLITS}
    for row in rows:
        groups[row["split"]].add(row["group_id"])
    overlap = (groups["train"] & groups["valid"]) | (
        groups["train"] & groups["test"]) | (groups["valid"] & groups["test"])
    assert not overlap, f"group leakage between splits: {sorted(overlap)}"
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)), "duplicate corpus ids"
    return groups


def usable_rows(rows, split):
    return [row for row in rows
            if row["split"] == split and row["metadata"].get("usable")]


def select_benchmark_rows(rows, min_len):
    """Held-out test texts without existing gap markers, sorted by id."""
    chosen = []
    for row in usable_rows(rows, "test"):
        raw = row["text"]
        if any(marker in raw for marker in BENCHMARK_MARKERS):
            continue
        truth = normalise_sanskrit_text(raw)
        if len(truth) >= min_len:
            chosen.append((row, truth))
    chosen.sort(key=lambda pair: pair[0]["id"])
    return chosen


def choose_start(text, gap_size, seed, record_id, margin=CONTEXT_MARGIN):
    if len(text) < gap_size + 2 * margin:
        return None
    rng = random.Random(f"{seed}:{record_id}:{gap_size}")
    return rng.randint(margin, len(text) - gap_size - margin)


def build_instances(sample, gap_sizes, seed):
    instances = []
    for row, truth in sample:
        for gap_size in gap_sizes:
            start = choose_start(truth, gap_size, seed, row["id"])
            if start is None:
                continue
            for gap_type in GAP_TYPES:
                marker = "?" * gap_size if gap_type == "known" else "#"
                instances.append({
                    "id": row["id"],
                    "source": row["source"],
                    "group_id": row["group_id"],
                    "gap_size": gap_size,
                    "gap_type": gap_type,
                    "gap_start": start,
                    "gap_truth": truth[start:start + gap_size],
                    "context_before": truth[max(0, start - 20):start],
                    "context_after": truth[
                        start + gap_size:start + gap_size + 20],
                    "damaged_text": truth[:start] + marker + truth[
                        start + gap_size:],
                    "truth": truth,
                    "text_length": len(truth),
                    "seed": seed,
                })
    return instances


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def score_perplexity(lm, rows, orders):
    per_text, summary = [], []
    by_split = {"valid": usable_rows(rows, "valid"),
                "test": usable_rows(rows, "test")}
    for split in ("valid", "test"):
        texts = [(row["id"], row["source"],
                  normalise_sanskrit_text(row["text"]))
                 for row in by_split[split]]
        for order in orders:
            total_lp, total_n, ppls = 0.0, 0, []
            for row_id, source, text in texts:
                lp, n, ppl = lm.score_text(text, order=order)
                total_lp += lp
                total_n += n
                ppls.append(ppl)
                per_text.append({
                    "model": SANSKRIT_MODEL_LABEL, "split": split,
                    "id": row_id, "source": source, "order": order,
                    "n_symbols": n, "total_logprob": round(lp, 4),
                    "perplexity": round(ppl, 4),
                })
            aggregate = math.exp(-total_lp / total_n)
            summary.append({
                "model": SANSKRIT_MODEL_LABEL, "split": split, "order": order,
                "n_inscriptions": len(texts), "n_symbols": total_n,
                "total_logprob": round(total_lp, 4),
                "aggregate_perplexity": round(aggregate, 4),
                "mean_inscription_perplexity": round(
                    sum(ppls) / len(ppls), 4),
                "selected_for_restoration": 0,
            })
    best = min((row for row in summary if row["split"] == "valid"),
               key=lambda row: row["aggregate_perplexity"])
    for row in summary:
        if row["split"] == "valid" and row["order"] == best["order"]:
            row["selected_for_restoration"] = 1
    return per_text, summary, best["order"]


def run_benchmark(lm, instances, order, max_gap_len):
    result = []
    for inst in instances:
        prediction = lm.restore(inst["damaged_text"], inst["gap_type"],
                                max_gap_len=max_gap_len, order=order)
        # Prediction = common prefix + fill + common suffix, so the global
        # edit distance equals distance(gap_truth, fill).  gap_cer measures
        # only the restored span (comparable across text lengths).
        suffix_len = len(inst["truth"]) - (inst["gap_start"]
                                           + inst["gap_size"])
        fill = prediction[inst["gap_start"]:
                          len(prediction) - suffix_len if suffix_len else None]
        gap_edits = levenshtein_distance(inst["gap_truth"], fill)
        result.append({
            "model": SANSKRIT_MODEL_LABEL,
            **inst,
            "prediction": prediction,
            "cer": round(character_error_rate(inst["truth"], prediction), 6),
            "exact_match": int(exact_match(inst["truth"], prediction)),
            "fill": fill,
            "fill_length": len(fill),
            "gap_edit_distance": gap_edits,
            "gap_cer": round(gap_edits / len(inst["gap_truth"]), 6),
            "order": order, "max_gap_len": max_gap_len,
        })
    return result


def summarise_restoration(rows, iterations, seed):
    summary = []
    for gap_type in GAP_TYPES:
        for gap_size in sorted({int(r["gap_size"]) for r in rows}):
            subset = [r for r in rows if r["gap_type"] == gap_type
                      and int(r["gap_size"]) == gap_size]
            cers = [float(r["cer"]) for r in subset]
            gap_cers = [float(r["gap_cer"]) for r in subset]
            exacts = [float(r["exact_match"]) for r in subset]
            length_errors = [abs(int(r["fill_length"]) - gap_size)
                             for r in subset]
            mean_cer, cer_low, cer_high = bootstrap_mean_ci(
                cers, iterations=iterations, seed=seed)
            mean_gap, gap_low, gap_high = bootstrap_mean_ci(
                gap_cers, iterations=iterations, seed=seed)
            mean_exact, ex_low, ex_high = bootstrap_proportion_ci(
                exacts, iterations=iterations, seed=seed)
            summary.append({
                "model": SANSKRIT_MODEL_LABEL, "gap_type": gap_type,
                "gap_size": gap_size, "n": len(subset),
                "mean_cer": round(mean_cer, 6),
                "cer_ci_low": round(cer_low, 6),
                "cer_ci_high": round(cer_high, 6),
                "median_cer": round(statistics.median(cers), 6),
                "mean_gap_cer": round(mean_gap, 6),
                "gap_cer_ci_low": round(gap_low, 6),
                "gap_cer_ci_high": round(gap_high, 6),
                "exact_match_rate": round(mean_exact, 6),
                "exact_ci_low": round(ex_low, 6),
                "exact_ci_high": round(ex_high, 6),
                "fill_length_abs_error_mean": round(
                    sum(length_errors) / len(length_errors), 4),
                "fill_length_exact_rate": round(
                    sum(1 for e in length_errors if e == 0)
                    / len(length_errors), 6),
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(CORPUS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--orders", default=",".join(map(str, ORDERS)))
    parser.add_argument("--active-order", type=int, default=5,
                        help="fallback active order if cache is reused")
    parser.add_argument("--max-order", type=int, default=6)
    parser.add_argument("--add-k", type=float, default=0.1)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--max-gap-len", type=int, default=20)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    orders = [int(x) for x in args.orders.split(",") if x.strip()]
    assert max(orders) <= args.max_order

    rows = load_corpus(args.corpus)
    groups = split_groups(rows)
    train_rows = usable_rows(rows, "train")
    train_texts = [normalise_sanskrit_text(r["text"]) for r in train_rows]
    train_texts = [t for t in train_texts if t]
    test_ids = {r["id"] for r in rows if r["split"] == "test"}
    train_ids = {r["id"] for r in rows if r["split"] == "train"}
    assert train_ids.isdisjoint(test_ids), "train/test id overlap"
    print(f"[{SANSKRIT_MODEL_LABEL}]")
    print(f"[split] texts train={len(train_ids)} valid="
          f"{len(groups['valid'])} groups; groups train={len(groups['train'])} "
          f"valid={len(groups['valid'])} test={len(groups['test'])}; leakage=0")
    print(f"[train] {len(train_texts)} usable train inscriptions "
          f"({sum(len(t) for t in train_texts):,} chars); test ids excluded")

    cache = Path(CACHE)
    if cache.exists() and not args.rebuild:
        lm = FastCharNgramLM.load(cache, args.active_order, args.add_k,
                                  args.lam)
        if lm.max_order != args.max_order:
            print(f"[cache] max_order={lm.max_order} differs; refitting")
            lm = FastCharNgramLM(active_order=args.active_order,
                                 max_order=args.max_order,
                                 add_k=args.add_k, lam=args.lam).fit(train_texts)
            lm.save(cache)
        else:
            print(f"[cache] loaded n-gram counts from {cache}")
    else:
        t0 = time.perf_counter()
        lm = FastCharNgramLM(active_order=args.active_order,
                             max_order=args.max_order,
                             add_k=args.add_k, lam=args.lam).fit(train_texts)
        lm.save(cache)
        print(f"[fit] orders=1..{lm.max_order} in "
              f"{time.perf_counter() - t0:.1f}s; cached at {cache}")

    # ---- perplexity on validation and test ----
    t0 = time.perf_counter()
    ppl_rows, ppl_summary, best_order = score_perplexity(lm, rows, orders)
    write_csv(RESULTS / "sanskrit_perplexity.csv", ppl_rows)
    write_csv(RESULTS / "sanskrit_perplexity_summary.csv", ppl_summary)
    print(f"[perplexity] orders={orders} in {time.perf_counter() - t0:.1f}s")
    for split in ("valid", "test"):
        cells = [r for r in ppl_summary if r["split"] == split]
        print(f"  {split:>5}: " + " | ".join(
            f"order {r['order']}={r['aggregate_perplexity']:.3f}"
            for r in cells))
    print(f"[order] selected by validation perplexity: {best_order}")

    # ---- restoration benchmark on held-out test texts ----
    sample = select_benchmark_rows(rows, max(GAP_SIZES) + 2 * CONTEXT_MARGIN)
    print(f"[benchmark] {len(sample)} eligible held-out test texts "
          f"(usable, no existing #/_/?, all 10 gap cells)")
    instances = build_instances(sample, GAP_SIZES, args.seed)
    assert len(instances) == len(sample) * len(GAP_SIZES) * len(GAP_TYPES), (
        "some test texts were too short for a gap cell")
    t0 = time.perf_counter()
    result = run_benchmark(lm, instances, best_order, args.max_gap_len)
    write_csv(RESULTS / "sanskrit_restoration.csv", result)
    summary = summarise_restoration(result, args.bootstrap_iterations,
                                    args.seed)
    write_csv(RESULTS / "sanskrit_restoration_summary.csv", summary)
    config = {
        "model": SANSKRIT_MODEL_LABEL, "is_aeneas": False,
        "corpus": str(Path(args.corpus).relative_to(PROJECT_ROOT)),
        "split_rule": "seeded 80/10/10 by group (seed 42, Layer 8)",
        "seed": args.seed, "orders_scored": orders,
        "selected_order": best_order,
        "active_order_fallback": args.active_order,
        "max_order": args.max_order, "add_k": args.add_k, "lam": args.lam,
        "gap_sizes": list(GAP_SIZES), "gap_types": list(GAP_TYPES),
        "context_margin": CONTEXT_MARGIN, "max_gap_len": args.max_gap_len,
        "n_train_inscriptions": len(train_texts),
        "n_valid_inscriptions": len(usable_rows(rows, "valid")),
        "n_test_inscriptions": len(usable_rows(rows, "test")),
        "n_benchmark_texts": len(sample), "n_instances": len(result),
        "bootstrap_iterations": args.bootstrap_iterations,
        "unknown_length_stopping_rule": (
            "pick length k in 1..max_gap_len maximising log P(generated | "
            "left context) + log P(right window | prefix + generated); "
            "true length is never passed to the model"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (RESULTS / "sanskrit_restoration_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")

    print(f"[restore] {len(result)} instances -> "
          f"{RESULTS / 'sanskrit_restoration.csv'}")
    print("\n=== Mean CER (whole text): Sanskrit char n-gram "
          "(OWN MODEL, NOT Aeneas) ===")
    print(f"{'gap_size':>8} | {'known CER [95% CI]':>34} | "
          f"{'unknown CER [95% CI]':>34}")
    for gap_size in GAP_SIZES:
        cells = []
        for gap_type in GAP_TYPES:
            r = next(s for s in summary if s["gap_size"] == gap_size
                     and s["gap_type"] == gap_type)
            cells.append(
                f"{r['mean_cer']:.4f} [{r['cer_ci_low']:.4f},"
                f"{r['cer_ci_high']:.4f}] (n={r['n']})")
        print(f"{gap_size:>8} | {cells[0]:>34} | {cells[1]:>34}")
    print("\n=== Mean gap-span CER (edit distance on restored span / "
          "true gap length) ===")
    for gap_type in GAP_TYPES:
        cells = [next(s for s in summary if s["gap_size"] == gap_size
                      and s["gap_type"] == gap_type) for gap_size in GAP_SIZES]
        print(f"  {gap_type:>7}: " + " | ".join(
            f"N={r['gap_size']} {r['mean_gap_cer']:.3f}"
            f" [{r['gap_cer_ci_low']:.3f},{r['gap_cer_ci_high']:.3f}]"
            for r in cells))
    print("[saved] sanskrit_perplexity.csv, sanskrit_perplexity_summary.csv, "
          "sanskrit_restoration.csv, sanskrit_restoration_summary.csv, "
          "sanskrit_restoration_config.json")


if __name__ == "__main__":
    main()
