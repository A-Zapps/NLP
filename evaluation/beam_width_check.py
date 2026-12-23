"""Layer 7b item 2: does beam width change the unknown-length conclusion?

Re-runs a seeded subset of the Layer 4 unknown-length instances with beam
widths 1, 3 and 5, on the identical damaged texts, and reports mean CER with
bootstrap 95% CIs. The main benchmark used greedy beam_width=1.

Outputs
- results/aeneas_unknown_beam_subset.csv   per-instance rows
- results/aeneas_unknown_beam_summary.csv  per gap size x beam width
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

from evaluation.metrics import character_error_rate, exact_match  # noqa: E402
from evaluation.stats import bootstrap_mean_ci, bootstrap_proportion_ci  # noqa: E402

FIELDS = ["id", "gap_size", "beam_width", "gap_truth", "prediction", "cer",
          "exact_match", "runtime_seconds"]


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
    parser.add_argument("--instances", default=str(
        PROJECT_ROOT / "results" / "latin_benchmark_instances.csv"))
    parser.add_argument("--sample-ids", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gap-sizes", default="3,5,10")
    parser.add_argument("--beams", default="1,3,5")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "results" / "aeneas_unknown_beam_subset.csv"))
    parser.add_argument("--summary-output", default=str(
        PROJECT_ROOT / "results" / "aeneas_unknown_beam_summary.csv"))
    args = parser.parse_args()

    from backend.aeneas_api import restore_fast  # late import: no JAX in tests

    gap_sizes = {int(s) for s in args.gap_sizes.split(",") if s.strip()}
    beams = [int(b) for b in args.beams.split(",") if b.strip()]
    instances = list(csv.DictReader(open(args.instances, newline="",
                                          encoding="utf-8")))
    ids = sorted({int(r["id"]) for r in instances})
    rng = random.Random(args.seed)
    chosen_ids = sorted(rng.sample(ids, min(args.sample_ids, len(ids))))
    subset = [r for r in instances
              if int(r["id"]) in chosen_ids and r["gap_type"] == "unknown"
              and int(r["gap_size"]) in gap_sizes]
    print(f"[subset] {len(chosen_ids)} ids, {len(subset)} unknown-gap instances, "
          f"gap sizes {sorted(gap_sizes)}, beams {beams}")

    rows = []
    for i, instance in enumerate(subset, start=1):
        for beam in beams:
            t0 = time.perf_counter()
            result = restore_fast(instance["damaged_text"], beam_width=beam,
                                  max_restoration_len=20)
            runtime = time.perf_counter() - t0
            prediction = result["top_prediction"]
            rows.append({
                "id": int(instance["id"]),
                "gap_size": int(instance["gap_size"]),
                "beam_width": beam,
                "gap_truth": instance["gap_truth"],
                "prediction": prediction,
                "cer": round(character_error_rate(instance["truth"], prediction), 6),
                "exact_match": int(exact_match(instance["truth"], prediction)),
                "runtime_seconds": round(runtime, 2),
            })
            print(f"[{i}/{len(subset)}] id={instance['id']} "
                  f"N={instance['gap_size']} beam={beam} "
                  f"cer={rows[-1]['cer']:.4f} time={runtime:.1f}s", flush=True)

    write_csv(args.output, rows, FIELDS)
    summary = []
    for gap_size in sorted(gap_sizes):
        for beam in beams:
            cell = [r for r in rows if r["gap_size"] == gap_size
                    and r["beam_width"] == beam]
            mean_cer, lo, hi = bootstrap_mean_ci(
                [r["cer"] for r in cell], args.bootstrap_iterations, args.seed)
            mean_em, em_lo, em_hi = bootstrap_proportion_ci(
                [r["exact_match"] for r in cell], args.bootstrap_iterations,
                args.seed)
            summary.append({
                "gap_size": gap_size, "beam_width": beam, "n": len(cell),
                "mean_cer": round(mean_cer, 6),
                "cer_ci_low": round(lo, 6), "cer_ci_high": round(hi, 6),
                "exact_match_rate": round(mean_em, 6),
                "exact_ci_low": round(em_lo, 6),
                "exact_ci_high": round(em_hi, 6),
            })
    write_csv(args.summary_output, summary)

    print("\n=== Unknown-length CER by beam width (subset, paired texts) ===")
    print(f"{'N':>3} | " + " | ".join(
        f"beam={b}: CER [95% CI]".ljust(28) for b in beams))
    for gap_size in sorted(gap_sizes):
        cells = []
        for beam in beams:
            row = next(r for r in summary
                       if r["gap_size"] == gap_size and r["beam_width"] == beam)
            cells.append(f"{row['mean_cer']:.4f} "
                         f"[{row['cer_ci_low']:.4f},{row['cer_ci_high']:.4f}]")
        print(f"{gap_size:>3} | " + " | ".join(cell.ljust(28) for cell in cells))
    print(f"\n[saved] {args.output}")
    print(f"[saved] {args.summary_output}")


if __name__ == "__main__":
    main()
