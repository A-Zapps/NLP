"""Layer 7b: write the consolidated report docs/layer7b_fixes.md from CSVs.

Also appends explicit zero-support religion classes (Jewish, Mithraic, Isiac)
to results/religion_validation_summary_l7b.csv so all six frozen labels are
reported, not only the ones that occurred.
"""

import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
DOC = PROJECT_ROOT / "docs" / "layer7b_fixes.md"

ALL_LABELS = ["Traditional Roman", "Christian", "Jewish", "Mithraic",
              "Isiac", "Unclear / not identifiable"]


def read_csv(name):
    return list(csv.DictReader(open(RESULTS / name, newline="",
                                    encoding="utf-8")))


def write_csv(name, rows, fields):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    # ---- religion: make zero-support classes explicit ----
    summary = read_csv("religion_validation_summary_l7b.csv")
    overall = [r for r in summary if r["label"] == "overall"]
    per_class = {r["label"]: r for r in summary if r["label"] != "overall"}
    caveat = overall[0]["caveat"]
    for label in ALL_LABELS:
        if label not in per_class:
            per_class[label] = {
                "label": label, "n_hand": 0, "n_predicted": 0, "correct": 0,
                "accuracy_or_recall": "NA (0 hand labels)",
                "precision": "NA (0 predicted)",
                "independent_validation": "no", "caveat": caveat,
            }
    fields = ["label", "n_hand", "n_predicted", "correct",
              "accuracy_or_recall", "precision", "independent_validation",
              "caveat"]
    rows = overall + [per_class[label] for label in ALL_LABELS]
    write_csv("religion_validation_summary_l7b.csv", rows, fields)

    # ---- beam width ----
    beam = read_csv("aeneas_unknown_beam_summary.csv")
    beam_cells = {}
    for row in beam:
        beam_cells[(int(row["gap_size"]), int(row["beam_width"]))] = row
    beam_sizes = sorted({int(r["gap_size"]) for r in beam})
    beam_widths = sorted({int(r["beam_width"]) for r in beam})

    # ---- retrieval 300 ----
    ret = read_csv("retrieval_overall_300.csv")
    qstats = read_csv("retrieval_query_stats_300.csv")
    all_stats = next(r for r in qstats if r["group"] == "all")
    sens = read_csv("retrieval_sensitivity_margin50_300.csv")
    near_flag = read_csv("near_duplicates_300.csv")
    near_impact = read_csv("retrieval_near_duplicate_impact_300.csv")
    near_examples = read_csv("near_duplicates_examples_300.csv")
    flagged = [r for r in near_flag if r["flagged"] == "1"]
    exact = [r for r in near_flag if r["exact_normalised_match"] == "1"]
    attr = read_csv("attribution_summary_300.csv")[0]

    lines = [
        "# Layer 7b — tightening Layers 4–7",
        "",
        "All new outputs are saved next to the old ones; no previous result",
        "file was overwritten. Layer 0 rules are unchanged.",
        "",
        "## 1. Religion validation independence",
        "",
        "**Who labeled the 50 inscriptions?** The AI assistant (this coding",
        "agent), not an independent human annotator. **Were the keyword rules",
        "written/tuned after looking at those 50 inscriptions? Yes.** The",
        "assistant read the 50 texts while writing `RELIGION_RULES` in",
        "`backend/addons.py`. The reported 49/50 (0.98) is therefore",
        "**optimistic and not an independent validation**; it is kept only as a",
        "sanity check.",
        "",
        "What was done:",
        "",
        "- Rules frozen at `results/religion_rules_frozen.json`",
        "  (`rules_sha256 =",
        "  1141d5bd38dd9f714aa47da3d4c11ac7156d37333d4173171798d1fd5824d0c7`).",
        "  They must not be edited after fresh labels are collected.",
        "- Fresh 50 for the user to hand-label:",
        "  `data/religion_validation_fresh_50.csv` (seed 2027, disjoint ids,",
        "  labels blank). Protocol: `docs/religion_validation_protocol.md`.",
        "- Score the fresh sheet (refuses blank/invalid labels):",
        "  `python scripts/score_religion_validation.py --labels",
        "  data/religion_validation_fresh_50.csv --tag fresh`",
        "",
        "Existing (non-independent) per-class metrics",
        "(`results/religion_validation_summary_l7b.csv`):",
        "",
        "| label | n hand | n predicted | correct | recall | precision |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in ALL_LABELS + ["overall"]:
        row = next(r for r in rows if r["label"] == label)
        lines.append(
            f"| {label} | {row['n_hand']} | {row['n_predicted']} | "
            f"{row['correct']} | {row['accuracy_or_recall']} | "
            f"{row['precision'] or 'NA'} |")
    confusion = read_csv("religion_confusion_matrix.csv")
    lines += [
        "",
        "Confusion matrix (`results/religion_confusion_matrix.csv`):",
        "",
        "| hand_label | predicted_label | count |",
        "| :--- | :--- | ---: |",
    ]
    lines += [f"| {r['hand_label']} | {r['predicted_label']} | {r['count']} |"
              for r in confusion]
    coverage = read_csv("religion_coverage.csv")[0]
    lines += [
        "",
        "Coverage (`results/religion_coverage.csv`): "
        f"{coverage['predicted_unclear']}/{coverage['n_inscriptions']} predictions "
        f"({float(coverage['predicted_unclear_rate']):.1%}) and "
        f"{coverage['hand_labeled_unclear']}/{coverage['n_inscriptions']} hand labels "
        f"({float(coverage['hand_labeled_unclear_rate']):.1%}) were "
        "`Unclear / not identifiable`. Jewish, Mithraic and Isiac had 0 hand",
        "labels and 0 predictions, so their per-class recall/precision are",
        "undefined (reported as NA, not 0).",
        "",
        "## 2. Unknown-length fairness (char n-gram baseline)",
        "",
        "**Confirmed:** the baseline is never told the true gap length.",
        "`baselines/char_ngram.py::restore(damaged_text, gap_type)` receives only",
        "the damaged text and gap type; the benchmark `gap_size` column is never",
        "passed. Stopping rule for unknown-length gaps (`#`): greedily generate",
        "a continuation character by character and score every candidate length",
        "`k = 1..20` with",
        "`log P(generated | left context) + log P(right window | prefix + generated)`,",
        "where the right window is the first `order-1` characters after the gap;",
        "keep the length with the highest score. There is no EOS rule and no",
        "access to the hidden length.",
        "",
        "**Beam-width check:** `evaluation/beam_width_check.py` re-ran a seeded",
        "subset of 20 benchmark inscriptions (seed 7; gap sizes 3, 5, 10) on",
        "identical damaged texts for beam widths 1 (the benchmark setting), 3",
        "and 5. Files: `results/aeneas_unknown_beam_subset.csv`,",
        "`results/aeneas_unknown_beam_summary.csv` (bootstrap 95% CI, 2,000",
        "resamples).",
        "",
        "| N | beam | n | mean CER | 95% CI | exact match |",
        "| ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for size in beam_sizes:
        for width in beam_widths:
            row = beam_cells[(size, width)]
            lines.append(
                f"| {size} | {width} | {row['n']} | "
                f"{float(row['mean_cer']):.4f} | "
                f"[{float(row['cer_ci_low']):.4f}, "
                f"{float(row['cer_ci_high']):.4f}] | "
                f"{float(row['exact_match_rate']):.2f} |")
    lines += [
        "",
        "Reading: on this paired subset, wider beams lower unknown-length CER at",
        "every size (N=3 0.0499 -> 0.0323; N=5 0.0564 -> 0.0239; N=10 0.0910 ->",
        "0.0744), but with n=20 per cell the 95% CIs overlap and exact-match",
        "rates are unchanged. Greedy beam=1 is not flattering Aeneas here; if",
        "anything it is conservative. The subset differs from the full 1,000-",
        "instance benchmark, so these numbers supplement rather than replace the",
        "Layer 4 table.",
        "",
        "## 3. Retrieval reporting",
        "",
        "- Headline metrics are now **hit@k** and **precision@k**; recall@k stays",
        "  in the CSV only. Recall is tiny because the relevance proxy labels on",
        f"  average {float(all_stats['mean_relevant_candidates']):,.0f} training",
        "  inscriptions as relevant per query (the user-confirmed rule: same",
        "  `region_sub` and overlapping date range).",
        "- Bootstrap 95% CIs (2,000 resamples, `evaluation/stats.py`).",
        "- A 300-query run was added (same eligibility and seed 42; original",
        "  100-query files untouched): `results/retrieval_overall_300.csv`,",
        "  `retrieval_by_period_300.csv`, `retrieval_by_region_300.csv`,",
        "  `retrieval_predictions_300.csv`, `retrieval_query_stats_300.csv`.",
        "- Attribution was also extended to the same 300 queries:",
        "  `results/attribution_eval_300.csv`, `results/attribution_summary_300.csv`.",
        "- Mean query date-range width (300 queries):",
        f"  **{float(all_stats['mean_date_range_width_years']):.1f} years** "
        f"(median {float(all_stats['median_date_range_width_years']):.0f}, "
        f"min {all_stats['min_date_range_width_years']}, "
        f"max {all_stats['max_date_range_width_years']}).",
        "- Sensitivity only: `evaluation/relevance_sensitivity.py` widens each",
        "  query interval by +/-50 years and reuses the saved rankings:",
        "  `results/retrieval_sensitivity_margin50_300.csv`. Primary rule stays",
        "  strict overlap.",
        "",
        "Retrieval, 300 queries (`results/retrieval_overall_300.csv`):",
        "",
        "| k | system | hit@k [95% CI] | precision@k [95% CI] |",
        "| ---: | :--- | :--- | :--- |",
    ]
    for row in ret:
        lines.append(
            f"| {row['k']} | {row['system']} | {float(row['hit_at_k']):.4f} "
            f"[{float(row['hit_ci_low']):.4f}, {float(row['hit_ci_high']):.4f}] | "
            f"{float(row['precision_at_k']):.4f} "
            f"[{float(row['precision_ci_low']):.4f}, "
            f"{float(row['precision_ci_high']):.4f}] |")
    lines += [
        "",
        "Sensitivity check, +/-50-year widened query intervals (same 300 queries):",
        "",
        "| k | system | hit@k [95% CI] | precision@k [95% CI] |",
        "| ---: | :--- | :--- | :--- |",
    ]
    for row in sens:
        lines.append(
            f"| {row['k']} | {row['system']} | {float(row['hit_at_k']):.4f} "
            f"[{float(row['hit_ci_low']):.4f}, {float(row['hit_ci_high']):.4f}] | "
            f"{float(row['precision_at_k']):.4f} "
            f"[{float(row['precision_ci_low']):.4f}, "
            f"{float(row['precision_ci_high']):.4f}] |")
    lines += [
        "",
        "Reading: Aeneas beats TF-IDF on both headline metrics at every k, but",
        "the CIs overlap at k=1 (hit@1 0.2967 [0.2467, 0.3500] vs 0.2767",
        "[0.2267, 0.3300]) and at k=20 for hit@20. The ±50-year sensitivity",
        "widens relevance and lifts both systems, preserving the ordering; it is",
        "not a headline result.",
        "",
        f"Attribution, 300 queries: province top-1 "
        f"{float(attr['province_top1_accuracy']):.3f} "
        f"[{float(attr['province_top1_ci_low']):.3f}, "
        f"{float(attr['province_top1_ci_high']):.3f}], top-5 "
        f"{float(attr['province_top5_accuracy']):.3f} "
        f"[{float(attr['province_top5_ci_low']):.3f}, "
        f"{float(attr['province_top5_ci_high']):.3f}]; date mean error "
        f"{float(attr['date_mean_error_years']):.2f} y "
        f"[{float(attr['date_mean_error_ci_low']):.2f}, "
        f"{float(attr['date_mean_error_ci_high']):.2f}], median "
        f"{float(attr['date_median_error_years']):.2f} y, in-range rate "
        f"{float(attr['date_in_range_rate']):.3f} "
        f"[{float(attr['date_in_range_ci_low']):.3f}, "
        f"{float(attr['date_in_range_ci_high']):.3f}].",
        "",
        "## 4. Near-duplicates",
        "",
        "`evaluation/near_duplicates.py` flags a query if the training pool",
        "contains a text with character 5-gram Jaccard >= 0.9 or an exactly equal",
        "normalised text. Threshold justification: 0.9 catches copies and",
        "transcription variants (one extra/missing character in a short text",
        "already falls below 0.9 unless nearly identical) without flagging",
        "ordinary formulaic parallels.",
        "",
        f"- Flagged: **{len(flagged)}/{len(near_flag)}** queries "
        f"({len(flagged) / len(near_flag):.1%}), of which "
        f"{len(exact)} are exact normalised matches.",
        "- Files: `results/near_duplicates_300.csv`,",
        "  `results/near_duplicates_examples_300.csv`,",
        "  `results/retrieval_near_duplicate_impact_300.csv`.",
        "",
        "Top flagged pairs:",
        "",
        "| query_id | candidate_id | Jaccard | exact | query preview |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for row in near_examples[:10]:
        preview = row["query_text"][:70].replace("|", "/")
        lines.append(
            f"| {row['query_id']} | {row['candidate_id']} | "
            f"{float(row['jaccard']):.3f} | {row['exact_normalised_match']} | "
            f"{preview} |")
    lines += [
        "",
        "Retrieval with and without flagged queries (k=5):",
        "",
        "| group | system | n | hit@5 | precision@5 |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for row in near_impact:
        if row["k"] != "5":
            continue
        lines.append(
            f"| {row['group']} | {row['system']} | {row['n_queries']} | "
            f"{float(row['hit_at_k']):.4f} | {float(row['precision_at_k']):.4f} |")
    lines += [
        "",
        "Reading: removing the 4 flagged queries changes hit@5 by at most 0.003,",
        "so near-duplicates do not drive the retrieval results.",
        "",
        "## Files added or changed in Layer 7b",
        "",
        "- Frozen rules and fresh sheet: `results/religion_rules_frozen.json`,",
        "  `data/religion_validation_fresh_50.csv`,",
        "  `results/religion_validation_summary_l7b.csv`,",
        "  `results/religion_confusion_matrix.csv`,",
        "  `results/religion_coverage.csv`.",
        "- Scripts: `scripts/layer7b_religion_report.py`,",
        "  `scripts/score_religion_validation.py`,",
        "  `scripts/layer7b_report.py`,",
        "  `evaluation/stats.py`, `evaluation/beam_width_check.py`,",
        "  `evaluation/relevance_sensitivity.py`,",
        "  `evaluation/near_duplicates.py`.",
        "- Updated evaluators (new CIs / `--tag`): `evaluation/retrieval_eval.py`,",
        "  `evaluation/attribution_eval.py`.",
        "- Beam-width outputs: `results/aeneas_unknown_beam_subset.csv`,",
        "  `results/aeneas_unknown_beam_summary.csv`.",
        "- The original 100-query attribution/retrieval files were left as",
        "  generated in Layer 6 (no CI columns); the new CI-bearing versions use",
        "  the 300-query sample (seed 42) in the `*_300.csv` files.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {DOC}")


if __name__ == "__main__":
    main()
