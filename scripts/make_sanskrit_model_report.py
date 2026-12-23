"""Layer 9: write docs/sanskrit_model_report.md from the Layer 9 CSV files."""

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
DOC = PROJECT_ROOT / "docs" / "sanskrit_model_report.md"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    config = json.loads((RESULTS / "sanskrit_restoration_config.json")
                        .read_text(encoding="utf-8"))
    summary = read_csv(RESULTS / "sanskrit_restoration_summary.csv")
    ppl = read_csv(RESULTS / "sanskrit_perplexity_summary.csv")
    ppl_rows = read_csv(RESULTS / "sanskrit_perplexity.csv")
    rest_rows = read_csv(RESULTS / "sanskrit_restoration.csv")
    label = config["model"]
    by_source = {}
    for row in rest_rows:
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1

    lines = [
        "# Sanskrit model report (Layer 9)",
        "",
        f"**Model label: `{label}`.** This is our own classical character",
        "n-gram language model. It is **not Aeneas**; Aeneas is a Latin",
        "inscription model and was never applied to Sanskrit.",
        "",
        "## Protocol",
        "",
        "- Corpus: `data/sanskrit/sanskrit_corpus.jsonl` (Layer 8, seeded",
        "  80/10/10 split by duplicate group; 0 groups in two splits).",
        f"- Training set: {config['n_train_inscriptions']} usable `train`",
        "  inscriptions, `#` gap markers replaced by spaces. Validation and",
        "  test texts are never used for fitting.",
        f"- Model: interpolated add-k character n-gram (max order",
        f"  {config['max_order']}, add_k={config['add_k']},",
        f"  lam={config['lam']}), reusing the Layer 5 `CharNgramLM` with",
        "  cached prefix totals so probabilities are identical to the parent",
        "  class (unit-tested).",
        f"- Orders scored on validation and test: {config['orders_scored']}.",
        f"  Lowest validation perplexity: order {config['selected_order']}",
        "  (selection never looks at test).",
        "- Restoration benchmark: held-out `test` texts that are usable and",
        "  have no existing `#`, `_` or `?` marker",
        f"  ({config['n_benchmark_texts']} texts; {config['n_instances']}",
        "  instances). Gap sizes 1, 3, 5, 10, 20; gap types `known`",
        "  (`'?' * N`) and `unknown` (`'#'`); seeded gap start (seed",
        f"  {config['seed']}, margin {config['context_margin']}) identical",
        "  for known and unknown, exactly as in the Latin Layer 4 protocol.",
        "- Known-length gaps are filled greedily; unknown-length gaps pick",
        "  the length in 1..20 maximising left-context plus right-window",
        "  log-probability. The model is never told the true gap length.",
        "- 95% CIs: percentile bootstrap, 2,000 resamples, seed 42",
        "  (`evaluation/stats.py`).",
        "- Every CSV row carries the `model` column above, i.e. the label",
        "  `own model, NOT Aeneas`.",
        "",
        "## Perplexity (orders 3-6, validation and test)",
        "",
        "| split | order | inscriptions | characters | aggregate perplexity | mean inscription perplexity |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ppl:
        lines.append(
            f"| {row['split']} | {row['order']} | {row['n_inscriptions']} | "
            f"{int(row['n_symbols']):,} | {row['aggregate_perplexity']} | "
            f"{row['mean_inscription_perplexity']} |")
    lines += [
        "",
        f"Per-inscription rows: {len(ppl_rows)} in",
        "`results/sanskrit_perplexity.csv`. Order 6 is best on validation",
        "and is used for restoration; on test, order 5 has lower aggregate",
        "perplexity than order 6, so the model is slightly overfit to",
        "validation (48 validation texts only).",
        "",
        "## Restoration results (own model, NOT Aeneas)",
        "",
        "Whole-text CER (same headline metric as the Latin benchmark):",
        "",
        "| gap size | gap type | n | mean CER [95% CI] | median CER | exact match [95% CI] |",
        "| ---: | :--- | ---: | :--- | ---: | :--- |",
    ]
    for gap_type in ("known", "unknown"):
        for row in (r for r in summary if r["gap_type"] == gap_type):
            lines.append(
                f"| {row['gap_size']} | {gap_type} | {row['n']} | "
                f"{float(row['mean_cer']):.4f} "
                f"[{float(row['cer_ci_low']):.4f}, "
                f"{float(row['cer_ci_high']):.4f}] | "
                f"{float(row['median_cer']):.4f} | "
                f"{float(row['exact_match_rate']):.2f} "
                f"[{float(row['exact_ci_low']):.2f}, "
                f"{float(row['exact_ci_high']):.2f}] |")
    lines += [
        "",
        "Gap-span CER (edit distance on the restored span divided by the",
        "true gap length; comparable across text lengths):",
        "",
        "| gap size | known gap-span CER [95% CI] | unknown gap-span CER [95% CI] | unknown fill-length exact rate | unknown mean fill-length error |",
        "| ---: | :--- | :--- | ---: | ---: |",
    ]
    for gap_size in (1, 3, 5, 10, 20):
        k = next(r for r in summary if int(r["gap_size"]) == gap_size
                 and r["gap_type"] == "known")
        u = next(r for r in summary if int(r["gap_size"]) == gap_size
                 and r["gap_type"] == "unknown")
        lines.append(
            f"| {gap_size} | {float(k['mean_gap_cer']):.3f} "
            f"[{float(k['gap_cer_ci_low']):.3f}, "
            f"{float(k['gap_cer_ci_high']):.3f}] | "
            f"{float(u['mean_gap_cer']):.3f} "
            f"[{float(u['gap_cer_ci_low']):.3f}, "
            f"{float(u['gap_cer_ci_high']):.3f}] | "
            f"{float(u['fill_length_exact_rate']):.2f} | "
            f"{float(u['fill_length_abs_error_mean']):.2f} |")
    lines += [
        "",
        "Reading: whole-text CER looks tiny (0.0006 to 0.0304) only because",
        "Sanskrit benchmark texts are long (95-4,135 characters, median",
        "1,727; CER divides edit distance by full text length). Gap-span CER",
        "shows the actual difficulty: 0.24 at N=1 rising to 0.75 (known) /",
        "0.86 (unknown) at N=20. Unknown-length gaps also frequently pick",
        "the wrong length (fill-length exact rate falls from 0.92 at N=1 to",
        "0.00 at N=20).",
        "",
        f"- Benchmark texts by source (rows): {by_source}.",
        "- Known and unknown gaps share identical seeded positions, so their",
        "  paired difference is meaningful, but n=25 per cell is small and",
        "  the 95% CIs are wide.",
        "",
        "## Optional items not done",
        "",
        "- **Small neural model (`sanskrit/train_neural.py`)**: skipped. It",
        "  is optional in the Layer 9 prompt, PyTorch is not installed in",
        "  this environment, and the training split has only 405 usable",
        "  inscriptions. No neural comparison is claimed.",
        "- **Pretraining on literary Sanskrit (DCS / SARIT)**: skipped. It is",
        "  optional; doing it responsibly needs live licence verification and",
        "  an explicit transliteration converter, which was not performed.",
        "  No external Sanskrit corpus was downloaded or used.",
        "",
        "## Limitations",
        "",
        "- Only 25 of the 48 usable test inscriptions qualify (no existing",
        "  gap markers); per-cell n=25.",
        "- Whole-text CER is not comparable to the Latin table because text",
        "  lengths differ by an order of magnitude; use gap-span CER for a",
        "  length-fair view.",
        "- No comparison with Aeneas is possible: Aeneas is a Latin model.",
        "- The model is a classical n-gram model trained on 405 inscriptions",
        "  in the source transliteration scheme (IAST-like, kept unmixed).",
        "- The optional neural and literary-pretraining comparisons were",
        "  not run (see above).",
        "",
        "## Files",
        "",
        "- `sanskrit/ngram_lm.py`, `sanskrit/train_ngram.py`",
        "- `tests/test_sanskrit_ngram.py`",
        "- `results/sanskrit_perplexity.csv`",
        "- `results/sanskrit_perplexity_summary.csv`",
        "- `results/sanskrit_restoration.csv`",
        "- `results/sanskrit_restoration_summary.csv`",
        "- `results/sanskrit_restoration_config.json`",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {DOC}")


if __name__ == "__main__":
    main()
