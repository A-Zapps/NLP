"""Layer 6: held-out attribution evaluation for Aeneas.

For each sampled held-out inscription (see evaluation/query_sampling.py) we
run the model's region/date head via backend.aeneas_api.attribute_scores
(same predictions as inference.attribute, without saliency gradients) and score:

- province (= the model's 62-way `region_sub` label):
    top-1 accuracy and top-5 accuracy.
- date:
    predicted year = expected value of the 160-way softmax over bin centres
    (-795, -785, ..., 795), matching train/experiment.py's L1 target and the
    mean returned by eval_util.predicted_dates().
    date error = distance in years from the predicted year to the inscribed
    [date_min, date_max] interval: 0 if inside the range, else positive.
    The argmax-bin ("mode") year and its error are also recorded.

Outputs
- results/attribution_eval.csv       one row per query
- results/attribution_summary.csv    overall metrics
"""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.query_sampling import (  # noqa: E402
    DATE_MAX,
    DATE_MIN,
    period_of,
    select_eval_queries,
)
from evaluation.stats import (  # noqa: E402
    bootstrap_mean_ci,
    bootstrap_proportion_ci,
)

DATE_INTERVAL = 10
# 160 bin centres: -795, -785, ..., 795 (last bin = unknown/out-of-range).
YEAR_BIN_CENTRES = np.arange(
    DATE_MIN + DATE_INTERVAL / 2,
    DATE_MAX + DATE_INTERVAL / 2,
    DATE_INTERVAL,
)
assert len(YEAR_BIN_CENTRES) == 160


def predicted_years(year_scores):
    """Return (expected_year, mode_year) from the 160 date probabilities."""
    probs = np.asarray(year_scores, dtype=np.float64)
    expected = float(np.dot(probs, YEAR_BIN_CENTRES))
    mode = float(YEAR_BIN_CENTRES[int(np.argmax(probs))])
    return expected, mode


def date_error(predicted_year, true_min, true_max):
    """Distance in years to [true_min, true_max]; 0 when inside the range."""
    if true_min <= predicted_year <= true_max:
        return 0.0
    return min(abs(predicted_year - true_min), abs(predicted_year - true_max))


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
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "results" / "attribution_eval.csv"))
    parser.add_argument("--summary-output", default=str(
        PROJECT_ROOT / "results" / "attribution_summary.csv"))
    parser.add_argument("--tag", default="",
                        help="suffix for output files, e.g. 300")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    output_path = Path(args.output)
    if args.tag and output_path.name == "attribution_eval.csv":
        output_path = output_path.with_name(f"attribution_eval{suffix}.csv")
    summary_path = Path(args.summary_output)
    if args.tag and summary_path.name == "attribution_summary.csv":
        summary_path = summary_path.with_name(
            f"attribution_summary{suffix}.csv")

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    sample = select_eval_queries(records, args.sample_size, args.seed)
    print(f"[sample] {len(sample)} held-out queries "
          f"(id % 10 == 3, region_sub + valid dates, clean text 25..767)")

    # Imported late so the pure helper functions above stay importable in
    # tests without loading JAX.
    from backend.aeneas_api import attribute_scores
    from backend.model_loader import get_resources

    res = get_resources()
    region_names = res.region_map["names"]

    rows = []
    for i, (record, text) in enumerate(sample, start=1):
        t0 = time.perf_counter()
        result = attribute_scores(text)
        runtime = time.perf_counter() - t0

        predicted_regions = [region_names[loc["location_id"]]
                             for loc in result["locations"]]
        truth_region = record["region_sub"]
        top1 = int(predicted_regions[0] == truth_region)
        top5 = int(truth_region in predicted_regions[:5])

        expected_year, mode_year = predicted_years(result["year_scores"])
        err_expected = date_error(expected_year, record["date_min"],
                                  record["date_max"])
        err_mode = date_error(mode_year, record["date_min"], record["date_max"])
        rows.append({
            "id": record["id"],
            "record_number": record.get("record_number"),
            "period": period_of(record),
            "text_length": len(text),
            "truth_region": truth_region,
            "predicted_region_top1": predicted_regions[0],
            "top1_score": round(result["locations"][0]["score"], 6),
            "province_top1": top1,
            "province_top5": top5,
            "true_date_min": record["date_min"],
            "true_date_max": record["date_max"],
            "predicted_year": round(expected_year, 3),
            "date_error_years": round(err_expected, 3),
            "in_date_range": int(err_expected == 0.0),
            "predicted_year_mode": mode_year,
            "date_error_mode_years": round(err_mode, 3),
            "seed": args.seed,
            "runtime_seconds": round(runtime, 3),
        })
        if i % 10 == 0 or i == len(sample):
            print(f"[progress] {i}/{len(sample)} "
                  f"top1={np.mean([r['province_top1'] for r in rows]):.3f} "
                  f"mean_date_err={np.mean([r['date_error_years'] for r in rows]):.1f}y "
                  f"(last {runtime:.2f}s)", flush=True)

    write_csv(output_path, rows)

    errors = [r["date_error_years"] for r in rows]
    mode_errors = [r["date_error_mode_years"] for r in rows]
    top1, t1_lo, t1_hi = bootstrap_proportion_ci(
        [r["province_top1"] for r in rows], args.bootstrap_iterations, args.seed)
    top5, t5_lo, t5_hi = bootstrap_proportion_ci(
        [r["province_top5"] for r in rows], args.bootstrap_iterations, args.seed)
    err_mean, err_lo, err_hi = bootstrap_mean_ci(
        errors, args.bootstrap_iterations, args.seed)
    in_range, ir_lo, ir_hi = bootstrap_proportion_ci(
        [r["in_date_range"] for r in rows], args.bootstrap_iterations, args.seed)
    mode_mean, mode_lo, mode_hi = bootstrap_mean_ci(
        mode_errors, args.bootstrap_iterations, args.seed)
    summary = [{
        "n_queries": len(rows),
        "province_top1_accuracy": round(top1, 6),
        "province_top1_ci_low": round(t1_lo, 6),
        "province_top1_ci_high": round(t1_hi, 6),
        "province_top5_accuracy": round(top5, 6),
        "province_top5_ci_low": round(t5_lo, 6),
        "province_top5_ci_high": round(t5_hi, 6),
        "date_mean_error_years": round(err_mean, 3),
        "date_mean_error_ci_low": round(err_lo, 3),
        "date_mean_error_ci_high": round(err_hi, 3),
        "date_median_error_years": round(float(statistics.median(errors)), 3),
        "date_in_range_rate": round(in_range, 6),
        "date_in_range_ci_low": round(ir_lo, 6),
        "date_in_range_ci_high": round(ir_hi, 6),
        "date_mean_error_mode_years": round(mode_mean, 3),
        "date_mean_error_mode_ci_low": round(mode_lo, 3),
        "date_mean_error_mode_ci_high": round(mode_hi, 3),
        "date_median_error_mode_years": round(float(statistics.median(mode_errors)), 3),
        "seed": args.seed,
    }]
    write_csv(summary_path, summary)

    print("\n=== Attribution summary (95% bootstrap CI) ===")
    for key, value in summary[0].items():
        print(f"  {key}: {value}")
    print(f"\n[saved] {output_path}")
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
