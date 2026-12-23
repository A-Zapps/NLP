"""Build and execute `analysis/experiments.ipynb` (Layer 10).

The notebook reads only CSV files under `results/` for every number, chart
and table.  It is executed top-to-bottom with nbclient so the saved notebook
contains all outputs.
"""

from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "analysis" / "experiments.ipynb"


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbformat.v4.new_code_cell(text.strip("\n"))


CELLS = [
    md(r"""
# Experiments: Latin restoration / attribution and a Sanskrit baseline (Layer 10)

Charts and tables for the Latin inscription pipeline (Layers 4-7b) and the Sanskrit restoration baseline (Layer 9).

**Rules for this notebook**
- Every number is read from a CSV in `results/`; no model is re-run and no metric is hardcoded.
- **Headline restoration metrics (Layer 14):** **gap-span CER** (`edit_distance(gap_truth, fill) / len(gap_truth)`) and **exact match**, with 95% percentile bootstrap CIs (2,000 resamples, seed 42). **Whole-text CER** is kept as a secondary metric.
- `results/latin_restoration_gap_span.csv`, `results/baseline_restoration_gap_span.csv`, `results/latin_restoration_gap_span_summary.csv`, and the rebuilt `results/restoration_comparison.csv` are produced by `scripts/compute_latin_gap_span_cer.py` from existing CSVs (original comparison preserved at `results/restoration_comparison_whole_text_only.csv`).
- `results/latin_restoration_enriched.csv` and `results/worst_restorations_20.csv` are derived tables built by `scripts/prepare_experiment_tables.py` from existing result CSVs (plus inscription dates from `data/led.json` for the period split). They add no model runs.
- Every chart has a title, axis labels, a one-line takeaway printed directly below it, and a limitations note.
- **Sanskrit results are our own character n-gram model, NOT Aeneas, on a much smaller dataset.** They are never presented as Aeneas results.
- Figures are also saved as PNGs under `analysis/figures/`.
"""),
    code(r"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "results").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RESULTS = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "analysis" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

from evaluation.stats import bootstrap_mean_ci


def boot_ci(values, iterations=2000, seed=42):
    mean, low, high = bootstrap_mean_ci(list(values), iterations=iterations, seed=seed)
    return mean, low, high


def save_fig(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def takeaway(text):
    print("TAKEAWAY:", text)


def cell_value(frame, gap_size, gap_type, column="mean_cer"):
    sub = frame[(frame["gap_size"] == gap_size) & (frame["gap_type"] == gap_type)]
    return float(sub[column].iloc[0])


print("Results dir:", RESULTS.relative_to(PROJECT_ROOT))
print("Figures dir:", FIG_DIR.relative_to(PROJECT_ROOT))
"""),
    code(r"""
latin = pd.read_csv(RESULTS / "latin_restoration_enriched.csv")
baseline = pd.read_csv(RESULTS / "baseline_restoration.csv")
latin_gap = pd.read_csv(RESULTS / "latin_restoration_gap_span.csv")
baseline_gap = pd.read_csv(RESULTS / "baseline_restoration_gap_span.csv")
comparison = pd.read_csv(RESULTS / "restoration_comparison.csv")
perplexity = pd.read_csv(RESULTS / "baseline_perplexity.csv")
perplexity_by_order = pd.read_csv(RESULTS / "perplexity_by_order.csv")
retrieval = pd.read_csv(RESULTS / "retrieval_overall_300.csv")
retrieval_sens = pd.read_csv(RESULTS / "retrieval_sensitivity_margin50_300.csv")
near_impact = pd.read_csv(RESULTS / "retrieval_near_duplicate_impact_300.csv")
beam = pd.read_csv(RESULTS / "aeneas_unknown_beam_summary.csv")
attribution = pd.read_csv(RESULTS / "attribution_summary_300.csv")
worst = pd.read_csv(RESULTS / "worst_restorations_20.csv")
religion = pd.read_csv(RESULTS / "religion_validation_summary_l7b.csv")
religion_cov = pd.read_csv(RESULTS / "religion_coverage.csv")
sanskrit = pd.read_csv(RESULTS / "sanskrit_restoration.csv")
sanskrit_summary = pd.read_csv(RESULTS / "sanskrit_restoration_summary.csv")
sanskrit_ppl = pd.read_csv(RESULTS / "sanskrit_perplexity.csv")
sanskrit_ppl_summary = pd.read_csv(RESULTS / "sanskrit_perplexity_summary.csv")

for name, frame in [
    ("latin_restoration_enriched.csv", latin),
    ("baseline_restoration.csv", baseline),
    ("latin_restoration_gap_span.csv", latin_gap),
    ("baseline_restoration_gap_span.csv", baseline_gap),
    ("restoration_comparison.csv", comparison),
    ("baseline_perplexity.csv", perplexity),
    ("retrieval_overall_300.csv", retrieval),
    ("worst_restorations_20.csv", worst),
    ("sanskrit_restoration.csv", sanskrit),
    ("sanskrit_restoration_summary.csv", sanskrit_summary),
    ("sanskrit_perplexity.csv", sanskrit_ppl),
    ("sanskrit_perplexity_summary.csv", sanskrit_ppl_summary),
]:
    print(f"{name:40s} {len(frame):6d} rows  {len(frame.columns):2d} cols")
"""),
    md(r"""
## 1. Latin restoration: known-length vs unknown-length gaps (Aeneas)

**Headline metrics (Layer 14 / 14b):** For **unknown-length gaps**, **exact match** and **median gap-span CER** are the headlines, with per-instance gap-span CER **capped at 1.0** (`mean_gap_cer_capped`) and uncapped `mean_gap_cer` also reported from `results/restoration_comparison.csv` (95% percentile bootstrap CIs, 2,000 resamples, seed 42; 0 prefix/suffix preservation failures across all 2,000 rows). **Whole-text CER** from `results/latin_restoration_enriched.csv` is shown directly below as a secondary metric.
"""),
    code(r"""
aeneas_comp = comparison[comparison["system"] == "aeneas_beam1"].copy()
aeneas_comp["gap_size"] = aeneas_comp["gap_size"].astype(int)
display(aeneas_comp[["gap_type", "gap_size", "n",
                     "exact_match_rate", "exact_ci_low", "exact_ci_high",
                     "median_gap_cer",
                     "mean_gap_cer_capped", "gap_cer_capped_ci_low", "gap_cer_capped_ci_high",
                     "mean_gap_cer", "gap_cer_ci_low", "gap_cer_ci_high",
                     "mean_cer", "prefix_suffix_failures"]].sort_values(["gap_type", "gap_size"]).round(4))

sizes = sorted(aeneas_comp["gap_size"].unique())
x = np.arange(len(sizes))
width = 0.38
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
for offset, gap_type, color in [(-width / 2, "known", "#4C72B0"), (width / 2, "unknown", "#DD8452")]:
    sub = aeneas_comp[aeneas_comp["gap_type"] == gap_type].set_index("gap_size").loc[sizes]
    yerr_em = [sub["exact_match_rate"] - sub["exact_ci_low"], sub["exact_ci_high"] - sub["exact_match_rate"]]
    axes[0].bar(x + offset, sub["exact_match_rate"], width, label=f"{gap_type} gap", color=color,
                yerr=yerr_em, capsize=4, error_kw={"elinewidth": 1.2})
    axes[1].bar(x + offset, sub["median_gap_cer"], width, label=f"{gap_type} gap", color=color)
axes[0].set_xticks(x); axes[0].set_xticklabels([str(s) for s in sizes])
axes[0].set_xlabel("Gap size N (number of hidden characters)")
axes[0].set_ylabel("Exact match rate (higher is better)")
axes[0].set_title("Aeneas: exact match rate (headline)")
axes[0].set_ylim(0, 1.05)
axes[0].legend(title="Gap type")
axes[1].set_xticks(x); axes[1].set_xticklabels([str(s) for s in sizes])
axes[1].set_xlabel("Gap size N (number of hidden characters)")
axes[1].set_ylabel("Median gap-span CER (lower is better)")
axes[1].set_title("Aeneas: median gap-span CER (headline)")
axes[1].set_ylim(0, 1.05)
axes[1].legend(title="Gap type")
fig.suptitle("Latin Aeneas (beam=1): headline exact match and median gap-span CER", y=1.02)
save_fig(fig, "10_latin_known_vs_unknown_gap_span_cer.png")
plt.tight_layout()
plt.show()

def comp_val(system, gap_size, gap_type, col):
    sub = comparison[(comparison["system"] == system) & (comparison["gap_size"] == gap_size) & (comparison["gap_type"] == gap_type)]
    return float(sub[col].iloc[0])

takeaway(
    f"For unknown-length gaps, Aeneas headlines are exact match "
    f"{comp_val('aeneas_beam1', 1, 'unknown', 'exact_match_rate'):.2f} (N=1) to "
    f"{comp_val('aeneas_beam1', 20, 'unknown', 'exact_match_rate'):.2f} (N=20) and median gap-span CER "
    f"{comp_val('aeneas_beam1', 1, 'unknown', 'median_gap_cer'):.2f} to "
    f"{comp_val('aeneas_beam1', 20, 'unknown', 'median_gap_cer'):.2f} "
    f"(capped@1.0 mean {comp_val('aeneas_beam1', 1, 'unknown', 'mean_gap_cer_capped'):.4f} to "
    f"{comp_val('aeneas_beam1', 20, 'unknown', 'mean_gap_cer_capped'):.4f}). "
    f"Uncapped mean at unknown N=1 is {comp_val('aeneas_beam1', 1, 'unknown', 'mean_gap_cer'):.2f} "
    f"due to four runaway length-20 fills."
)
"""),
    md(r"""
> **Runaway fills (unknown-length gaps).** On unknown `N=1`, four Aeneas instances hit the `unk_max_len=20` cap (`gap_cer` 19–20): ids `237713` (`20.0`), `250083` (`20.0`), `26100423` (`19.0`), and `53701583` (`19.0`). Those four rows alone add `0.78` to the uncapped mean (`1.2100`), whereas median gap-span CER is `0.0000`, capped@1.0 mean is `0.1400`, and exact match is `0.86`. Use **exact match** and **median gap-span CER** as headlines for unknown-length gaps.
>
> **Limitations (gap-span CER).** Main benchmark runs use greedy beam=1 and unknown cap 20. Bootstrap CIs reflect sampling variability over the 100 benchmark inscriptions only.
"""),
    code(r"""
rows = []
for (gap_size, gap_type), group in latin.groupby(["gap_size", "gap_type"], sort=True):
    mean, low, high = boot_ci(group["cer"])
    rows.append({"gap_size": int(gap_size), "gap_type": gap_type, "n": len(group),
                 "mean_cer": mean, "ci_low": low, "ci_high": high})
known_unknown_ci = pd.DataFrame(rows)
sizes = sorted(known_unknown_ci["gap_size"].unique())
x = np.arange(len(sizes))
width = 0.38
fig, ax = plt.subplots(figsize=(9, 5))
for offset, gap_type, color in [(-width / 2, "known", "#4C72B0"), (width / 2, "unknown", "#DD8452")]:
    sub = known_unknown_ci[known_unknown_ci["gap_type"] == gap_type].set_index("gap_size").loc[sizes]
    yerr = [sub["mean_cer"] - sub["ci_low"], sub["ci_high"] - sub["mean_cer"]]
    ax.bar(x + offset, sub["mean_cer"], width, label=f"{gap_type} gap", color=color,
           yerr=yerr, capsize=4, error_kw={"elinewidth": 1.2})
    for xi, yi in zip(x + offset, sub["mean_cer"]):
        ax.text(xi, yi + 0.002, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in sizes])
ax.set_xlabel("Gap size N (number of hidden characters)")
ax.set_ylabel("Mean whole-text CER (lower is better; secondary)")
ax.set_title("Aeneas: known-length vs unknown-length whole-text CER (secondary metric)")
ax.legend(title="Gap type")
takeaway(
    f"Secondary whole-text CER: known-length rises from {cell_value(known_unknown_ci, sizes[0], 'known'):.4f} "
    f"(N={sizes[0]}) to {cell_value(known_unknown_ci, sizes[-1], 'known'):.4f} (N={sizes[-1]}); "
    f"unknown-length rises from {cell_value(known_unknown_ci, sizes[0], 'unknown'):.4f} to "
    f"{cell_value(known_unknown_ci, sizes[-1], 'unknown'):.4f}, and unknown CER is higher at "
    f"{sum(cell_value(known_unknown_ci, s, 'unknown') > cell_value(known_unknown_ci, s, 'known') for s in sizes)} "
    f"of {len(sizes)} gap sizes (n={int(known_unknown_ci['n'].iloc[0])} instances per cell; 95% bootstrap CIs)."
)
save_fig(fig, "01_latin_known_vs_unknown_cer.png")
plt.show()
"""),
    md(r"""
> **Limitations (known vs unknown CER).** Whole-text CER divides edit distance by the full inscription length, so it is not comparable across datasets with very different text lengths. The benchmark covers a fixed seeded sample of held-out Latin test inscriptions; the unknown-length restorations are capped and the Aeneas runs use greedy beam search, so these are not the model's best achievable unknown-length numbers. Bootstrap CIs describe sampling variability over the benchmark inscriptions only.
"""),
    md(r"""
## 2. CER by gap position and inscription period

Gap-size CER is Chart 1 above (bars grouped by gap size). The next two charts slice the same Aeneas results by where the gap falls inside the inscription and by the inscription's dated period.
"""),
    code(r"""
position_order = ["early (<1/3)", "middle (1/3-2/3)", "late (>2/3)"]
rows = []
for (bucket, gap_type), group in latin.groupby(["position_bucket", "gap_type"], sort=True):
    mean, low, high = boot_ci(group["cer"])
    rows.append({"position_bucket": bucket, "gap_type": gap_type, "n": len(group),
                 "mean_cer": mean, "ci_low": low, "ci_high": high})
position_ci = pd.DataFrame(rows)
x = np.arange(len(position_order))
width = 0.38
fig, ax = plt.subplots(figsize=(8.5, 5))
for offset, gap_type, color in [(-width / 2, "known", "#4C72B0"), (width / 2, "unknown", "#DD8452")]:
    sub = position_ci[position_ci["gap_type"] == gap_type].set_index("position_bucket").loc[position_order]
    yerr = [sub["mean_cer"] - sub["ci_low"], sub["ci_high"] - sub["mean_cer"]]
    ax.bar(x + offset, sub["mean_cer"], width, label=f"{gap_type} gap", color=color,
           yerr=yerr, capsize=4, error_kw={"elinewidth": 1.2})
    for xi, yi, ni in zip(x + offset, sub["mean_cer"], sub["n"]):
        ax.text(xi, yi + 0.002, f"{yi:.3f}\nn={int(ni)}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(position_order)
ax.set_xlabel("Gap position bucket (gap_start / text_length)")
ax.set_ylabel("Mean whole-text CER (lower is better)")
ax.set_title("Aeneas CER by gap position within the inscription")
ax.set_ylim(0, float(position_ci["ci_high"].max()) * 1.25)
ax.legend(title="Gap type")
overall_pos = latin.groupby("position_bucket")["cer"].mean().reindex(position_order)
takeaway(
    f"Across both gap types, mean CER is lowest for {overall_pos.idxmin()} ({overall_pos.min():.4f}) "
    f"and highest for {overall_pos.idxmax()} ({overall_pos.max():.4f}); instance counts per bucket are "
    f"unbalanced (printed on the bars), so the position effect is confounded with the seeded gap placement."
)
save_fig(fig, "02_latin_cer_by_position.png")
plt.show()
"""),
    md(r"""
> **Limitations (gap position).** Position is computed as `gap_start / text_length` from the benchmark CSV and bucketed into thirds; the seeded gap generator produces unequal bucket sizes, and each inscription contributes multiple correlated rows. Differences between buckets are descriptive and are not a controlled position experiment.
"""),
    code(r"""
periods = ["Republican & Early Empire (<=96)", "High Empire (97-192)",
           "Crisis & Severan (193-284)", "Late Antiquity & later (>=285)"]
short_labels = {
    "Republican & Early Empire (<=96)": "Republican &\nEarly Empire\n(<=96)",
    "High Empire (97-192)": "High Empire\n(97-192)",
    "Crisis & Severan (193-284)": "Crisis & Severan\n(193-284)",
    "Late Antiquity & later (>=285)": "Late Antiquity\n& later\n(>=285)",
}
dated = latin[latin["period"].isin(periods)].copy()
rows = []
for (period, gap_type), group in dated.groupby(["period", "gap_type"], sort=True):
    mean, low, high = boot_ci(group["cer"])
    rows.append({"period": period, "gap_type": gap_type, "n": len(group),
                 "mean_cer": mean, "ci_low": low, "ci_high": high})
period_ci = pd.DataFrame(rows)
x = np.arange(len(periods))
width = 0.38
fig, ax = plt.subplots(figsize=(10, 5))
for offset, gap_type, color in [(-width / 2, "known", "#4C72B0"), (width / 2, "unknown", "#DD8452")]:
    sub = period_ci[period_ci["gap_type"] == gap_type].set_index("period").loc[periods]
    yerr = [sub["mean_cer"] - sub["ci_low"], sub["ci_high"] - sub["mean_cer"]]
    ax.bar(x + offset, sub["mean_cer"], width, label=f"{gap_type} gap", color=color,
           yerr=yerr, capsize=4, error_kw={"elinewidth": 1.2})
    for xi, yi, ni in zip(x + offset, sub["mean_cer"], sub["n"]):
        ax.text(xi, yi + 0.002, f"{yi:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels([short_labels[p] for p in periods])
ax.set_xlabel("Inscription period (midpoint of date range, from data/led.json)")
ax.set_ylabel("Mean whole-text CER (lower is better)")
ax.set_title("Aeneas CER by inscription period (dated held-out inscriptions only)")
ax.set_ylim(0, float(period_ci["ci_high"].max()) * 1.25)
ax.legend(title="Gap type")
print("Instances per period and gap type:")
print(period_ci.pivot(index="period", columns="gap_type", values="n").reindex(periods))
overall_period = dated.groupby("period")["cer"].mean().reindex(periods)
takeaway(
    f"Dated inscriptions only ({dated['id'].nunique()} of {latin['id'].nunique()} benchmark texts; "
    f"{len(dated)} of {len(latin)} instances): mean CER ranges from {overall_period.min():.4f} "
    f"({overall_period.idxmin()}) to {overall_period.max():.4f} ({overall_period.idxmax()}); "
    f"undated texts are excluded and the period groups are small."
)
save_fig(fig, "03_latin_cer_by_period.png")
plt.show()
"""),
    md(r"""
> **Limitations (period).** Only benchmark inscriptions with a complete in-range date were kept; the undated majority is excluded and may differ systematically from dated inscriptions. Period buckets are small and differ in text length, formulaic language, provenance and gap positions, so the chart is descriptive rather than evidence of a causal period effect.
"""),
    md(r"""
## 3. N-gram perplexity vs Aeneas restoration error

Per-inscription perplexity comes from `results/baseline_perplexity.csv` (Layer 5 char n-gram, order 5, scored on the clean held-out truth). Per-inscription Aeneas CER is the mean over the 10 gap instances of each inscription in `results/latin_restoration_enriched.csv`. The code first checks which benchmark ids lack perplexity and would compute them from the cached Layer 5 model; currently none are missing.
"""),
    code(r"""
missing_ids = sorted(set(latin["id"]) - set(perplexity["id"]))
computed_missing = 0
if missing_ids:
    from baselines.char_ngram import CharNgramLM
    from evaluation.make_benchmark import normalise_text
    lm = CharNgramLM.load(RESULTS / "cache" / "char_ngram.pkl", active_order=5, add_k=0.1, lam=0.7)
    extra = []
    for record_id in missing_ids:
        truth = latin.loc[latin["id"] == record_id, "truth"].iloc[0]
        lp, n_symbols, ppl = lm.score_text(normalise_text(truth))
        extra.append({"id": record_id, "record_number": "", "order": 5, "n_symbols": n_symbols,
                      "total_logprob": round(lp, 6), "perplexity": round(ppl, 4)})
    perplexity = pd.concat([perplexity, pd.DataFrame(extra)], ignore_index=True)
    computed_missing = len(extra)
print(f"Per-inscription perplexity rows: {len(perplexity)}; benchmark ids: {latin['id'].nunique()}; missing ids computed now: {computed_missing}")

ins_cer = latin.groupby("id", as_index=False)["cer"].mean().rename(columns={"cer": "mean_aeneas_cer"})
merged = ins_cer.merge(perplexity[["id", "perplexity"]], on="id", how="inner")
assert len(merged) == latin["id"].nunique(), "missing perplexity for a benchmark inscription"
pearson_r, pearson_p = stats.pearsonr(merged["perplexity"], merged["mean_aeneas_cer"])
spearman_rho, spearman_p = stats.spearmanr(merged["perplexity"], merged["mean_aeneas_cer"])
slope, intercept, *_ = stats.linregress(merged["perplexity"], merged["mean_aeneas_cer"])

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.scatter(merged["perplexity"], merged["mean_aeneas_cer"], alpha=0.7, edgecolor="white",
           label=f"Inscriptions (n={len(merged)})")
xs = np.linspace(merged["perplexity"].min(), merged["perplexity"].max(), 100)
ax.plot(xs, intercept + slope * xs, color="#C44E52", linewidth=2,
        label=f"OLS fit (Pearson r={pearson_r:.2f})")
ax.set_xlabel("Per-inscription character n-gram perplexity (order 5)")
ax.set_ylabel("Per-inscription mean Aeneas CER (all gap cells)")
ax.set_title("N-gram perplexity vs Aeneas restoration error (held-out Latin inscriptions)")
ax.legend()
strength = "strong" if abs(pearson_r) >= 0.7 else "moderate" if abs(pearson_r) >= 0.4 else "weak"
takeaway(
    f"Across {len(merged)} held-out inscriptions, n-gram perplexity and mean Aeneas CER show a "
    f"{strength} correlation: Pearson r={pearson_r:.2f} (p={pearson_p:.3g}), "
    f"Spearman rho={spearman_rho:.2f} (p={spearman_p:.3g})."
)
save_fig(fig, "04_perplexity_vs_aeneas_cer.png")
plt.show()
"""),
    md(r"""
> **Limitations (perplexity vs CER).** This is a descriptive correlation over the benchmark inscriptions, not a causal claim: both metrics depend on text length, abbreviation density and formulaic style. Perplexity is from the classical char n-gram (not Aeneas's own language model) and per-inscription CER averages correlated gap instances. The fitted line is shown only as a visual guide.
"""),
    md(r"""
## 4. Aeneas vs the char n-gram baseline, and Aeneas vs TF-IDF retrieval

- **Restoration (headline, Layer 14):** the same 1,000 damaged Latin texts scored by Aeneas (beam=1) and the Layer 5 char n-gram baseline using **gap-span CER** and **exact match** with 95% bootstrap CIs (`results/restoration_comparison.csv`). Whole-text CER is shown below as a secondary view.
- **Retrieval:** hit@k and precision@k are the headline metrics (300 held-out queries, `results/retrieval_overall_300.csv`); recall@k stays in the CSV because the relevance proxy labels thousands of candidates as relevant per query.
"""),
    code(r"""
styles = [("aeneas_beam1", "Aeneas (beam=1)", "#4C72B0", "o"),
          ("char_ngram", "Char n-gram (order 5)", "#55A868", "s")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, gap_type in zip(axes, ["known", "unknown"]):
    for system, label, color, marker in styles:
        sub = comparison[(comparison["system"] == system) &
                         (comparison["gap_type"] == gap_type)].sort_values("gap_size")
        yerr = [sub["mean_gap_cer_capped"] - sub["gap_cer_capped_ci_low"],
                sub["gap_cer_capped_ci_high"] - sub["mean_gap_cer_capped"]]
        ax.errorbar(sub["gap_size"], sub["mean_gap_cer_capped"], yerr=yerr, marker=marker, color=color,
                    capsize=4, linewidth=2, label=label)
    ax.set_title(f"{gap_type.capitalize()}-length gaps")
    ax.set_xlabel("Gap size N (number of hidden characters)")
    ax.set_ylabel("Mean gap-span CER capped at 1.0 (lower is better)")
    ax.set_xticks(sorted(comparison["gap_size"].unique()))
    ax.set_ylim(0, 1.05)
    ax.legend()
fig.suptitle("Latin restoration: Aeneas vs char n-gram gap-span CER capped at 1.0 (95% bootstrap CI)", y=1.02)
save_fig(fig, "11_latin_aeneas_vs_ngram_gap_span_cer.png")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, gap_type in zip(axes, ["known", "unknown"]):
    for system, label, color, marker in styles:
        sub = comparison[(comparison["system"] == system) &
                         (comparison["gap_type"] == gap_type)].sort_values("gap_size")
        yerr = [sub["exact_match_rate"] - sub["exact_ci_low"], sub["exact_ci_high"] - sub["exact_match_rate"]]
        ax.errorbar(sub["gap_size"], sub["exact_match_rate"], yerr=yerr, marker=marker, color=color,
                    capsize=4, linewidth=2, label=label)
    ax.set_title(f"{gap_type.capitalize()}-length gaps")
    ax.set_xlabel("Gap size N (number of hidden characters)")
    ax.set_ylabel("Exact match rate (higher is better; headline)")
    ax.set_xticks(sorted(comparison["gap_size"].unique()))
    ax.set_ylim(0, 1.05)
    ax.legend()
fig.suptitle("Latin restoration (headline): Aeneas vs char n-gram exact match rate (95% bootstrap CI)", y=1.02)
save_fig(fig, "12_latin_exact_match_aeneas_vs_ngram.png")
plt.tight_layout()
plt.show()

piv_em = comparison.pivot_table(index=["gap_type", "gap_size"], columns="system", values="exact_match_rate")
em_wins = int((piv_em["aeneas_beam1"] > piv_em["char_ngram"]).sum())
piv_med = comparison.pivot_table(index=["gap_type", "gap_size"], columns="system", values="median_gap_cer")
med_wins = int((piv_med["aeneas_beam1"] < piv_med["char_ngram"]).sum())
piv_cap = comparison.pivot_table(index=["gap_type", "gap_size"], columns="system", values="mean_gap_cer_capped")
cap_wins = int((piv_cap["aeneas_beam1"] < piv_cap["char_ngram"]).sum())
piv_gap = comparison.pivot_table(index=["gap_type", "gap_size"], columns="system", values="mean_gap_cer")
gap_wins = int((piv_gap["aeneas_beam1"] < piv_gap["char_ngram"]).sum())
ng_gap_better = [
    f"{t} N={int(n)} ({piv_gap.loc[(t, n), 'char_ngram']:.4f} vs {piv_gap.loc[(t, n), 'aeneas_beam1']:.4f})"
    for (t, n) in piv_gap.index
    if piv_gap.loc[(t, n), "char_ngram"] < piv_gap.loc[(t, n), "aeneas_beam1"]
]
takeaway(
    f"Aeneas beats char n-gram in {em_wins}/{len(piv_em)} cells on exact match, "
    f"{med_wins}/{len(piv_med)} on median gap-span CER, and {cap_wins}/{len(piv_cap)} on capped@1.0 mean gap-span CER. "
    f"On uncapped mean gap-span CER, Aeneas is lower in {gap_wins}/{len(piv_gap)}; char n-gram is lower in "
    f"{len(piv_gap) - gap_wins}: {', '.join(ng_gap_better)} (due to runaway fills)."
)
"""),
    code(r"""
rows = []
for system, frame in [("aeneas_beam1", latin), ("char_ngram", baseline)]:
    for gap_type in ("known", "unknown"):
        for gap_size in sorted(frame["gap_size"].unique()):
            group = frame[(frame["gap_type"] == gap_type) & (frame["gap_size"] == gap_size)]
            mean, low, high = boot_ci(group["cer"])
            rows.append({"system": system, "gap_type": gap_type, "gap_size": int(gap_size),
                         "n": len(group), "mean_cer": mean, "ci_low": low, "ci_high": high})
restoration_ci = pd.DataFrame(rows)
styles = [("aeneas_beam1", "Aeneas (beam=1)", "#4C72B0", "o"),
          ("char_ngram", "Char n-gram (order 5)", "#55A868", "s")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, gap_type in zip(axes, ["known", "unknown"]):
    for system, label, color, marker in styles:
        sub = restoration_ci[(restoration_ci["system"] == system) &
                             (restoration_ci["gap_type"] == gap_type)].sort_values("gap_size")
        yerr = [sub["mean_cer"] - sub["ci_low"], sub["ci_high"] - sub["mean_cer"]]
        ax.errorbar(sub["gap_size"], sub["mean_cer"], yerr=yerr, marker=marker, color=color,
                    capsize=4, linewidth=2, label=label)
    ax.set_title(f"{gap_type.capitalize()}-length gaps")
    ax.set_xlabel("Gap size N (number of hidden characters)")
    ax.set_ylabel("Mean whole-text CER (lower is better; secondary)")
    ax.set_xticks(sorted(restoration_ci["gap_size"].unique()))
    ax.legend()
fig.suptitle("Latin restoration (secondary): Aeneas vs character n-gram whole-text CER (95% bootstrap CI)", y=1.02)
save_fig(fig, "05_latin_aeneas_vs_ngram.png")
plt.tight_layout()
plt.show()

piv = restoration_ci.pivot_table(index=["gap_type", "gap_size"], columns="system", values="mean_cer")
wins = int((piv["aeneas_beam1"] < piv["char_ngram"]).sum())
total = len(piv)
ng_better = [
    f"{t} N={int(n)} ({piv.loc[(t, n), 'char_ngram']:.4f} vs {piv.loc[(t, n), 'aeneas_beam1']:.4f})"
    for (t, n) in piv.index
    if piv.loc[(t, n), "char_ngram"] < piv.loc[(t, n), "aeneas_beam1"]
]
takeaway(
    f"Secondary whole-text CER: Aeneas is lower in {wins} of {total} gap cells; char n-gram is lower in "
    f"{total - wins}" + (f": {', '.join(ng_better)}" if ng_better else "") +
    " (the baseline is never told the true gap length)."
)
"""),
    md(r"""
> **Limitations (Aeneas vs char n-gram).** Both systems are scored on the identical damaged texts (paired rows), but the headline is whole-text CER and Aeneas runs greedily (beam=1) with a capped unknown-length restoration. The classical n-gram uses order-5 interpolation over a small Latin training split; it is intentionally simple. CIs are bootstrap intervals over benchmark inscriptions and overlap in several cells, so small differences should not be over-interpreted.
"""),
    code(r"""
retrieval_300 = retrieval.copy()
retrieval_300["k"] = retrieval_300["k"].astype(int)
display(retrieval_300[["k", "system", "n_queries", "mean_relevant_candidates", "hit_at_k",
                       "hit_ci_low", "hit_ci_high", "precision_at_k", "precision_ci_low",
                       "precision_ci_high"]].round(4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, metric, prefix, title in [
    (axes[0], "hit_at_k", "hit", "hit@k (any relevant item in top k)"),
    (axes[1], "precision_at_k", "precision", "precision@k (fraction relevant in top k)"),
]:
    for system, label, color, marker in [("aeneas_embedding", "Aeneas embeddings", "#4C72B0", "o"),
                                         ("tfidf_char35", "TF-IDF char 3-5", "#C44E52", "s")]:
        sub = retrieval_300[retrieval_300["system"] == system].sort_values("k")
        yerr = [sub[metric] - sub[f"{prefix}_ci_low"], sub[f"{prefix}_ci_high"] - sub[metric]]
        ax.errorbar(sub["k"], sub[metric], yerr=yerr, marker=marker, color=color,
                    capsize=4, linewidth=2, label=label)
    ax.set_title(title)
    ax.set_xlabel("k (number of retrieved candidates)")
    ax.set_ylabel("Mean over held-out queries (95% bootstrap CI)")
    ax.set_xticks(sorted(retrieval_300["k"].unique()))
    ax.set_ylim(0, 1.02)
    ax.legend()
fig.suptitle("Latin parallel retrieval: Aeneas vs TF-IDF (300 queries; relevance proxy = same province + overlapping dates)", y=1.02)
save_fig(fig, "06_retrieval_hit_precision.png")
plt.tight_layout()
plt.show()

def ret_val(system, k, column):
    sub = retrieval_300[(retrieval_300["system"] == system) & (retrieval_300["k"] == k)]
    return float(sub[column].iloc[0])

mean_rel = float(retrieval_300["mean_relevant_candidates"].iloc[0])
takeaway(
    f"At k=5, Aeneas beats TF-IDF on hit@5 ({ret_val('aeneas_embedding', 5, 'hit_at_k'):.3f} vs "
    f"{ret_val('tfidf_char35', 5, 'hit_at_k'):.3f}) and precision@5 "
    f"({ret_val('aeneas_embedding', 5, 'precision_at_k'):.3f} vs "
    f"{ret_val('tfidf_char35', 5, 'precision_at_k'):.3f}); at k=20 hit@20 is "
    f"{ret_val('aeneas_embedding', 20, 'hit_at_k'):.3f} vs {ret_val('tfidf_char35', 20, 'hit_at_k'):.3f}. "
    f"Recall@k is tiny because {mean_rel:,.0f} candidates per query are labelled relevant on average, "
    f"so recall stays in the CSV only."
)
"""),
    md(r"""
> **Limitations (retrieval).** Relevance is a proxy (same `region_sub` plus overlapping date range), which marks thousands of training inscriptions as relevant per query; recall@k is therefore tiny and is not a headline metric. Queries are a seeded sample of eligible held-out test inscriptions, not a random sample of all inscriptions. Aeneas and TF-IDF rank the same candidate pool (training records without Aeneas embeddings are masked for TF-IDF). Bootstrap CIs overlap at k=1 and precision@20, and the separate +/-50-year sensitivity check shifts absolute values while preserving the ordering, so modest differences are not strong evidence.
"""),
    md(r"""
## 5. Robustness checks and caveats (tables only)

All tables are read directly from the Layer 7b result CSVs. They supplement the charts above.
"""),
    code(r"""
print("1) Unknown-length beam-width check (paired subset; Aeneas):")
display(beam)

print("2) Near-duplicate query impact at k=5 (300 queries; flagged = char 5-gram Jaccard >= 0.9 or exact normalised match):")
display(near_impact[near_impact["k"] == 5][["group", "system", "n_queries", "hit_at_k",
      "hit_ci_low", "hit_ci_high", "precision_at_k", "precision_ci_low", "precision_ci_high"]])

print("3) Retrieval sensitivity check (query date intervals widened by +/-50 years; NOT a headline result):")
display(retrieval_sens[["k", "system", "n_queries", "mean_relevant_candidates", "hit_at_k",
      "hit_ci_low", "hit_ci_high", "precision_at_k", "precision_ci_low", "precision_ci_high"]])

print("4) Attribution on the same 300-query sample (Aeneas):")
attr_cols = ["n_queries", "province_top1_accuracy", "province_top1_ci_low", "province_top1_ci_high",
             "province_top5_accuracy", "province_top5_ci_low", "province_top5_ci_high",
             "date_mean_error_years", "date_mean_error_ci_low", "date_mean_error_ci_high",
             "date_in_range_rate", "date_in_range_ci_low", "date_in_range_ci_high"]
display(attribution[attr_cols].T)

print("5) Religion validation (NOT independent: AI-labelled and rules written after viewing the same texts):")
display(religion[["label", "n_hand", "n_predicted", "correct", "accuracy_or_recall",
                  "precision", "independent_validation"]])
display(religion_cov)
"""),
    md(r"""
> **Limitations (robustness tables).** The beam-width check uses a small paired subset, so its CIs overlap and it supplements rather than replaces the greedy benchmark. The near-duplicate check is only as good as the 5-gram Jaccard threshold. The retrieval sensitivity check is a sensitivity analysis, not a headline metric. The religion numbers are **not an independent validation** because the hand labels and keyword rules came from the same analyst who had seen the texts; a fresh hand-labelled set and the frozen-rules scoring script exist for a real validation.
"""),
    md(r"""
## 6. The 20 worst Latin restorations, with context and failure groups

Source: `results/worst_restorations_20.csv` (ranked by CER descending with deterministic tie-break; `primary_group` and `tags` were manually reviewed from the text and are stored in that CSV).
"""),
    code(r"""
worst["text_length"] = worst["text_length"].astype(int)
worst["gap_size"] = worst["gap_size"].astype(int)
group_order = ["abbreviations", "formulae", "proper names", "very short text"]
counts = [int((worst["primary_group"] == g).sum()) for g in group_order]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
bars = ax.bar(group_order, counts, color=["#4C72B0", "#55A868", "#C44E52", "#8172B3"])
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, str(count),
            ha="center", va="bottom")
ax.set_xlabel("Manual failure group (primary group of each worst-20 row)")
ax.set_ylabel("Number of rows (out of 20)")
ax.set_title("Failure groups among the 20 worst Latin restorations (Aeneas, beam=1)")
ax.set_ylim(0, max(counts) + 1.2)
save_fig(fig, "07_worst20_groups.png")
plt.show()

unknown_n = int((worst["gap_type"] == "unknown").sum())
known_n = len(worst) - unknown_n
lengths = worst["text_length"]
takeaway(
    f"All {len(worst)} worst rows are very short texts ({lengths.min()}-{lengths.max()} characters); "
    f"{unknown_n} are unknown-length gaps and {known_n} known-length gaps; primary groups: " +
    ", ".join(f"{g}={c}" for g, c in zip(group_order, counts)) + "."
)

worst["context"] = (worst["context_before"] + " [" + worst["gap_truth"] + " -> " +
                    worst["restored_span"] + "] " + worst["context_after"])
print("Worst 20 restorations grouped by primary failure group")
print("Format: ...context_before [gap truth -> Aeneas restored span] context_after...")
for group in group_order:
    sub = worst[worst["primary_group"] == group].sort_values("rank")
    print(f"\n--- {group} ({len(sub)}/{len(worst)}) ---")
    for _, r in sub.iterrows():
        print(f"#{int(r['rank']):2d} id={r['id']} N={int(r['gap_size'])} {r['gap_type']} "
              f"len={int(r['text_length'])} CER={float(r['cer']):.3f} | ...{r['context']}...")
        print(f"     tags: {r['tags']}")
"""),
    md(r"""
> **Limitations (worst 20).** Ranking by whole-text CER favours the shortest texts and unknown-length gaps, because a fixed edit distance is divided by a small text length; the top-20 tail is therefore a diagnostic sample, not a representative error distribution. Failure groups are qualitative single-analyst labels and rows often fit several groups (the `tags` column records secondary themes). Ties in CER are broken deterministically by id, gap size and gap type.
"""),
    md(r"""
## 7. Sanskrit results beside Latin: own model, NOT Aeneas, much smaller dataset

Source: `results/sanskrit_restoration_summary.csv`, `results/sanskrit_restoration.csv`, `results/sanskrit_perplexity_summary.csv`. Every row carries the model label `sanskrit_char_ngram (own model, NOT Aeneas)`. The Sanskrit benchmark has only the held-out test texts that are usable and contain no existing source gap markers, so each cell has far fewer instances than Latin and the texts are much longer. **No Aeneas result exists for Sanskrit.**
"""),
    code(r"""
san = sanskrit_summary.copy()
san["gap_size"] = san["gap_size"].astype(int)
print("Sanskrit model labels in results:", sorted(sanskrit["model"].unique()))
assert sanskrit["model"].str.contains("NOT Aeneas").all()
print(f"Sanskrit per-inscription perplexity rows: {len(sanskrit_ppl)}")

def san_val(gap_type, gap_size, column):
    sub = san[(san["gap_type"] == gap_type) & (san["gap_size"] == gap_size)]
    return float(sub[column].iloc[0])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for gap_type, color, marker in [("known", "#4C72B0", "o"), ("unknown", "#DD8452", "s")]:
    sub = san[san["gap_type"] == gap_type].sort_values("gap_size")
    axes[0].errorbar(sub["gap_size"], sub["mean_cer"],
                     yerr=[sub["mean_cer"] - sub["cer_ci_low"], sub["cer_ci_high"] - sub["mean_cer"]],
                     marker=marker, color=color, capsize=4, linewidth=2, label=f"{gap_type} gap")
    axes[1].errorbar(sub["gap_size"], sub["mean_gap_cer"],
                     yerr=[sub["mean_gap_cer"] - sub["gap_cer_ci_low"],
                           sub["gap_cer_ci_high"] - sub["mean_gap_cer"]],
                     marker=marker, color=color, capsize=4, linewidth=2, label=f"{gap_type} gap")
sub_u = san[san["gap_type"] == "unknown"].sort_values("gap_size")
axes[2].plot(sub_u["gap_size"], sub_u["fill_length_exact_rate"], marker="o", color="#8172B3", linewidth=2,
             label="unknown gap")
axes[0].set_title("Whole-text CER (same metric as Latin)")
axes[0].set_xlabel("Gap size N (number of hidden characters)")
axes[0].set_ylabel("Mean whole-text CER (lower is better)")
axes[1].set_title("Gap-span CER (edits / true gap length)")
axes[1].set_xlabel("Gap size N (number of hidden characters)")
axes[1].set_ylabel("Mean gap-span CER (lower is better)")
axes[2].set_title("Unknown-gap fill-length exact rate")
axes[2].set_xlabel("Gap size N (number of hidden characters)")
axes[2].set_ylabel("Fraction with exact fill length")
axes[2].set_ylim(0, 1.05)
for ax in axes:
    ax.set_xticks(sorted(san["gap_size"].unique()))
    ax.legend(fontsize=8)
san_n_texts = sanskrit["id"].nunique()
san_n_cell = int(san["n"].iloc[0])
fig.suptitle(f"Sanskrit character n-gram (OWN MODEL, NOT Aeneas; n={san_n_cell} held-out texts per cell; 95% CI)", y=1.03)
save_fig(fig, "08_sanskrit_own_model_cer.png")
plt.tight_layout()
plt.show()

takeaway(
    f"Sanskrit own char n-gram (NOT Aeneas), {san_n_cell} test texts per cell: whole-text CER rises from "
    f"{san_val('known', 1, 'mean_cer'):.4f} to {san_val('known', 20, 'mean_cer'):.4f} (known) and "
    f"{san_val('unknown', 1, 'mean_cer'):.4f} to {san_val('unknown', 20, 'mean_cer'):.4f} (unknown), "
    f"but gap-span CER is much higher ({san_val('known', 1, 'mean_gap_cer'):.2f} to "
    f"{san_val('known', 20, 'mean_gap_cer'):.2f} known; {san_val('unknown', 1, 'mean_gap_cer'):.2f} to "
    f"{san_val('unknown', 20, 'mean_gap_cer'):.2f} unknown); the unknown-gap fill length is exact in only "
    f"{san_val('unknown', 20, 'fill_length_exact_rate'):.0%} of N=20 cases."
)

print("\nSanskrit perplexity (own char n-gram, NOT Aeneas):")
display(sanskrit_ppl_summary[["split", "order", "n_inscriptions", "n_symbols", "aggregate_perplexity",
                              "mean_inscription_perplexity", "selected_for_restoration"]])
print(f"Sanskrit benchmark texts: {san_n_texts} unique inscriptions (source counts in CSV).")
"""),
    md(r"""
> **Limitations (Sanskrit own model).** The Sanskrit numbers come from our own classical character n-gram model (**not Aeneas**) trained only on the grouped training split, evaluated on the small set of held-out test texts that contain no source gap markers. Whole-text CER is dominated by the long text length and is not comparable with Latin; gap-span CER is the fairer within-Sanskrit view. The optional small neural model and optional literary-Sanskrit pretraining were not run, so no neural or pretrained Sanskrit comparison is claimed.
"""),
    code(r"""
latin_n_texts = latin["id"].nunique()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for gap_type, color, marker in [("known", "#4C72B0", "o"), ("unknown", "#DD8452", "s")]:
    sub = known_unknown_ci[known_unknown_ci["gap_type"] == gap_type].sort_values("gap_size")
    axes[0].errorbar(sub["gap_size"], sub["mean_cer"],
                     yerr=[sub["mean_cer"] - sub["ci_low"], sub["ci_high"] - sub["mean_cer"]],
                     marker=marker, color=color, capsize=4, linewidth=2, label=f"{gap_type} gap")
    sub2 = san[san["gap_type"] == gap_type].sort_values("gap_size")
    axes[1].errorbar(sub2["gap_size"], sub2["mean_cer"],
                     yerr=[sub2["mean_cer"] - sub2["cer_ci_low"], sub2["cer_ci_high"] - sub2["mean_cer"]],
                     marker=marker, color=color, capsize=4, linewidth=2, label=f"{gap_type} gap")
axes[0].set_title(f"Latin: Aeneas (beam=1), n={latin_n_texts} texts per cell")
axes[1].set_title(f"Sanskrit: OWN char n-gram, NOT Aeneas, n={san_n_cell} texts per cell")
for ax in axes:
    ax.set_xlabel("Gap size N (number of hidden characters)")
    ax.set_ylabel("Mean whole-text CER (lower is better; separate y-axes)")
    ax.set_xticks(sorted(known_unknown_ci["gap_size"].unique()))
    ax.legend()
fig.suptitle("Different models and datasets - whole-text CER is NOT directly comparable (Sanskrit texts are much longer)", y=1.03)
save_fig(fig, "09_latin_vs_sanskrit_whole_text_cer.png")
plt.tight_layout()
plt.show()

latin_med = float(latin.drop_duplicates("id")["text_length"].median())
san_med = float(sanskrit.drop_duplicates("id")["text_length"].median())
takeaway(
    f"Sanskrit whole-text CER looks much smaller than Latin (max {san['mean_cer'].max():.4f} vs "
    f"{known_unknown_ci['mean_cer'].max():.4f}) because Sanskrit benchmark texts are far longer "
    f"(median {san_med:.0f} vs {latin_med:.0f} characters) and it is a different model and language; "
    f"this is NOT an Aeneas comparison. The length-fair Sanskrit gap-span CER reaches {san['mean_gap_cer'].max():.2f}."
)
"""),
    md(r"""
> **Limitations (Latin vs Sanskrit side-by-side).** The two panels show different models (Aeneas vs our own char n-gram, NOT Aeneas), different languages/scripts, different text-length distributions, and very different sample sizes (per-cell n printed in the panel titles). The whole-text CER panels are therefore for context only; do not read the lower Sanskrit bars as the Sanskrit model beating Aeneas. There is no Aeneas inference for Sanskrit to compare against.
"""),
    md(r"""
## Reproducing this notebook

1. Ensure the result CSVs exist (`results/*.csv`, `results/sanskrit/*.csv`).
2. Regenerate the two derived tables: `python scripts/prepare_experiment_tables.py`.
3. Execute top-to-bottom: `python scripts/build_experiments_notebook.py` (or `jupyter nbconvert --to notebook --execute analysis/experiments.ipynb --inplace`).

Figures are written to `analysis/figures/`. Every statistic printed above is computed from the CSV files listed in the loading cell; no model is re-run here.
"""),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    nb = nbformat.v4.new_notebook(
        cells=CELLS,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(
        nb, timeout=600, kernel_name="python3",
        resources={"metadata": {"path": str(OUT.parent)}},
    )
    client.execute()
    nbformat.write(nb, OUT)
    print(f"[saved] {OUT} ({len(nb.cells)} cells, executed)")


if __name__ == "__main__":
    main()
