"""Layer 14: compute Latin gap-span CER for Aeneas and the char n-gram baseline.

No model is re-run and no source restoration CSV is modified. Reads:
  - results/latin_benchmark_instances.csv (for damaged_text and pairing check)
  - results/latin_restoration.csv         (Aeneas, beam_width=1)
  - results/baseline_restoration.csv      (Layer 5 char n-gram, order 5)

Writes NEW outputs next to the old ones:
  - results/latin_restoration_gap_span.csv
  - results/baseline_restoration_gap_span.csv
  - results/latin_restoration_gap_span_summary.csv
  - results/restoration_comparison_whole_text_only.csv (one-time backup of old comparison CSV if not already saved)
  - results/restoration_comparison.csv (rebuilt with gap-span CER & exact match as headline columns, whole-text CER secondary)
"""

import csv
from pathlib import Path
import shutil
import statistics
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (  # noqa: E402
    extract_gap_fill,
    gap_span_cer,
    split_damaged_text,
)
from evaluation.stats import bootstrap_mean_ci, bootstrap_proportion_ci  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 42


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def score_system(
    system: str,
    instances: list[dict[str, str]],
    rows: list[dict[str, str]],
) -> tuple[list[dict], list[dict]]:
    if len(instances) != len(rows):
        raise ValueError(
            f"{system}: row count mismatch ({len(rows)} vs {len(instances)} instances)"
        )
    scored = []
    failures = []
    for idx, (inst, row) in enumerate(zip(instances, rows)):
        for key in ("id", "record_number", "gap_size", "gap_type", "gap_start"):
            if inst[key] != row[key]:
                raise ValueError(
                    f"{system} row {idx}: mismatch on {key}: {row[key]!r} != {inst[key]!r}"
                )
        damaged_text = inst["damaged_text"]
        if "damaged_text" in row and row["damaged_text"] != damaged_text:
            raise ValueError(f"{system} row {idx}: damaged_text differs from benchmark CSV")

        prefix, _, suffix = split_damaged_text(damaged_text, row["gap_type"])
        prediction = row["prediction"]
        gap_truth = inst["gap_truth"]
        prefix_ok = prediction.startswith(prefix)
        suffix_ok = (len(suffix) == 0) or prediction.endswith(suffix)
        length_ok = len(prediction) >= len(prefix) + len(suffix)

        if prefix_ok and suffix_ok and length_ok:
            fill = extract_gap_fill(damaged_text, prediction, row["gap_type"])
            raw_gap_cer = gap_span_cer(gap_truth, fill)
            g_cer = round(raw_gap_cer, 6)
            g_cer_capped = round(min(1.0, raw_gap_cer), 6)
            g_exact = int(fill == gap_truth)
            fill_len = len(fill)
            fill_len_abs_err = abs(fill_len - len(gap_truth))
            fill_len_exact = int(fill_len == len(gap_truth))
            error_msg = ""
        else:
            fill = ""
            g_cer = ""
            g_cer_capped = ""
            g_exact = 0
            fill_len = ""
            fill_len_abs_err = ""
            fill_len_exact = 0
            error_msg = (
                f"prefix_ok={prefix_ok}, suffix_ok={suffix_ok}, length_ok={length_ok}"
            )
            failures.append({
                "system": system,
                "row_index": idx,
                "id": row["id"],
                "gap_size": row["gap_size"],
                "gap_type": row["gap_type"],
                "error": error_msg,
            })

        scored.append({
            "system": system,
            "id": row["id"],
            "record_number": row["record_number"],
            "gap_size": int(row["gap_size"]),
            "gap_type": row["gap_type"],
            "gap_start": int(row["gap_start"]),
            "text_length": int(inst["text_length"]),
            "prefix_len": len(prefix),
            "suffix_len": len(suffix),
            "prefix_preserved": int(prefix_ok),
            "suffix_preserved": int(suffix_ok),
            "gap_truth": gap_truth,
            "gap_fill": fill,
            "gap_cer": g_cer,
            "gap_cer_capped": g_cer_capped,
            "exact_match": int(row["exact_match"]),
            "gap_exact_match": g_exact,
            "fill_len": fill_len,
            "fill_length_abs_error": fill_len_abs_err,
            "fill_length_exact": fill_len_exact,
            "cer": float(row["cer"]),  # secondary: whole-text CER
            "damaged_text": damaged_text,
            "truth": row["truth"],
            "prediction": prediction,
            "extraction_error": error_msg,
        })
    return scored, failures


def summarise_system(system: str, scored_rows: list[dict]) -> list[dict]:
    gap_sizes = sorted({r["gap_size"] for r in scored_rows})
    summary = []
    for gap_type in ("known", "unknown"):
        for gap_size in gap_sizes:
            subset = [
                r for r in scored_rows
                if r["gap_type"] == gap_type and r["gap_size"] == gap_size
            ]
            valid = [r for r in subset if r["extraction_error"] == ""]
            gap_cers = [float(r["gap_cer"]) for r in valid]
            gap_cers_capped = [float(r["gap_cer_capped"]) for r in valid]
            whole_cers = [float(r["cer"]) for r in subset]
            exacts = [int(r["exact_match"]) for r in subset]
            fill_abs_errs = [int(r["fill_length_abs_error"]) for r in valid]
            fill_len_exacts = [int(r["fill_length_exact"]) for r in valid]

            g_mean, g_lo, g_hi = bootstrap_mean_ci(
                gap_cers, iterations=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED
            )
            gc_mean, gc_lo, gc_hi = bootstrap_mean_ci(
                gap_cers_capped, iterations=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED
            )
            e_mean, e_lo, e_hi = bootstrap_proportion_ci(
                exacts, iterations=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED
            )
            w_mean, w_lo, w_hi = bootstrap_mean_ci(
                whole_cers, iterations=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED
            )
            summary.append({
                "system": system,
                "gap_type": gap_type,
                "gap_size": gap_size,
                "n": len(subset),
                "mean_gap_cer": round(g_mean, 6),
                "gap_cer_ci_low": round(g_lo, 6),
                "gap_cer_ci_high": round(g_hi, 6),
                "median_gap_cer": round(statistics.median(gap_cers), 6) if gap_cers else "",
                "mean_gap_cer_capped": round(gc_mean, 6),
                "gap_cer_capped_ci_low": round(gc_lo, 6),
                "gap_cer_capped_ci_high": round(gc_hi, 6),
                "exact_match_rate": round(e_mean, 6),
                "exact_ci_low": round(e_lo, 6),
                "exact_ci_high": round(e_hi, 6),
                "fill_length_abs_error_mean": round(
                    sum(fill_abs_errs) / len(fill_abs_errs), 6
                ) if fill_abs_errs else "",
                "fill_length_exact_rate": round(
                    sum(fill_len_exacts) / len(fill_len_exacts), 6
                ) if fill_len_exacts else "",
                # Secondary metric: whole-text CER
                "mean_cer": round(w_mean, 6),
                "cer_ci_low": round(w_lo, 6),
                "cer_ci_high": round(w_hi, 6),
                "prefix_suffix_failures": len(subset) - len(valid),
            })
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    instances = read_csv(RESULTS / "latin_benchmark_instances.csv")
    aeneas_raw = read_csv(RESULTS / "latin_restoration.csv")
    baseline_raw = read_csv(RESULTS / "baseline_restoration.csv")

    aeneas_scored, aeneas_fails = score_system("aeneas_beam1", instances, aeneas_raw)
    baseline_scored, baseline_fails = score_system("char_ngram", instances, baseline_raw)

    all_failures = aeneas_fails + baseline_fails
    print(f"[check] aeneas_beam1: {len(aeneas_scored)} rows, {len(aeneas_fails)} prefix/suffix failures")
    print(f"[check] char_ngram:   {len(baseline_scored)} rows, {len(baseline_fails)} prefix/suffix failures")
    if all_failures:
        for fail in all_failures:
            print(f"  FAILURE: {fail}")
    # Assert gap exact match agrees with whole-text exact match whenever extraction succeeded
    for system, rows in (("aeneas_beam1", aeneas_scored), ("char_ngram", baseline_scored)):
        mismatches = [
            r for r in rows
            if r["extraction_error"] == "" and r["gap_exact_match"] != r["exact_match"]
        ]
        assert not mismatches, f"{system}: {len(mismatches)} gap vs whole-text exact_match mismatches"

    row_fields = list(aeneas_scored[0].keys())
    write_csv(RESULTS / "latin_restoration_gap_span.csv", aeneas_scored, row_fields)
    write_csv(RESULTS / "baseline_restoration_gap_span.csv", baseline_scored, row_fields)
    print("[saved] results/latin_restoration_gap_span.csv")
    print("[saved] results/baseline_restoration_gap_span.csv")

    summary_rows = (
        summarise_system("aeneas_beam1", aeneas_scored)
        + summarise_system("char_ngram", baseline_scored)
    )
    summary_fields = list(summary_rows[0].keys())
    write_csv(RESULTS / "latin_restoration_gap_span_summary.csv", summary_rows, summary_fields)
    print("[saved] results/latin_restoration_gap_span_summary.csv")

    # Preserve the original whole-text-only restoration_comparison.csv once,
    # then rebuild results/restoration_comparison.csv with gap-span CER and
    # exact match as headline columns (and whole-text CER secondary).
    comparison_path = RESULTS / "restoration_comparison.csv"
    legacy_path = RESULTS / "restoration_comparison_whole_text_only.csv"
    if comparison_path.exists() and not legacy_path.exists():
        shutil.copy2(comparison_path, legacy_path)
        print(f"[backup] preserved original comparison at {legacy_path.name}")

    comparison_fields = [
        "system", "gap_size", "gap_type", "n",
        "mean_gap_cer", "gap_cer_ci_low", "gap_cer_ci_high", "median_gap_cer",
        "mean_gap_cer_capped", "gap_cer_capped_ci_low", "gap_cer_capped_ci_high",
        "exact_match_rate", "exact_ci_low", "exact_ci_high",
        "fill_length_abs_error_mean", "fill_length_exact_rate",
        "mean_cer", "cer_ci_low", "cer_ci_high",
        "prefix_suffix_failures",
    ]
    write_csv(comparison_path, summary_rows, comparison_fields)
    print(f"[saved] results/restoration_comparison.csv ({len(summary_rows)} rows)")

    print("\n=== Latin gap-span CER: median, capped@1.0, uncapped, exact match ===")
    for gap_type in ("known", "unknown"):
        print(f"\n-- {gap_type} gap --")
        print(
            f"{'N':>3} | {'Aen med':>7} {'ng med':>7} | {'Aen cap1 [95% CI]':>24} | "
            f"{'ng cap1 [95% CI]':>24} | {'Aen raw':>7} {'ng raw':>7} | {'Aen EM':>6} {'ng EM':>6}"
        )
        for gap_size in sorted({r["gap_size"] for r in summary_rows}):
            a = next(
                r for r in summary_rows
                if r["system"] == "aeneas_beam1" and r["gap_type"] == gap_type and r["gap_size"] == gap_size
            )
            b = next(
                r for r in summary_rows
                if r["system"] == "char_ngram" and r["gap_type"] == gap_type and r["gap_size"] == gap_size
            )
            print(
                f"{gap_size:>3} | "
                f"{a['median_gap_cer']:>7.4f} {b['median_gap_cer']:>7.4f} | "
                f"{a['mean_gap_cer_capped']:.4f} [{a['gap_cer_capped_ci_low']:.4f}, {a['gap_cer_capped_ci_high']:.4f}] | "
                f"{b['mean_gap_cer_capped']:.4f} [{b['gap_cer_capped_ci_low']:.4f}, {b['gap_cer_capped_ci_high']:.4f}] | "
                f"{a['mean_gap_cer']:>7.4f} {b['mean_gap_cer']:>7.4f} | "
                f"{a['exact_match_rate']:>6.2f} {b['exact_match_rate']:>6.2f}"
            )


if __name__ == "__main__":
    main()
