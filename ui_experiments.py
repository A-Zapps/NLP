"""Experiments page: charts and tables from `results/*.csv` only (Layer 12)."""

import pandas as pd
from scipy import stats
import streamlit as st

from ui_common import limitation, load_csv, show_figure

PERIODS = [
    "Republican & Early Empire (<=96)",
    "High Empire (97-192)",
    "Crisis & Severan (193-284)",
    "Late Antiquity & later (>=285)",
]
RETRIEVAL_COLS = [
    "k", "system", "n_queries", "mean_relevant_candidates",
    "hit_at_k", "hit_ci_low", "hit_ci_high",
    "precision_at_k", "precision_ci_low", "precision_ci_high",
]


def _section_known_vs_unknown():
    st.header("1. Latin restoration: known-length vs unknown-length gaps (Aeneas)")
    comp = load_csv("restoration_comparison.csv")
    aeneas = comp[comp["system"] == "aeneas_beam1"].sort_values(
        ["gap_type", "gap_size"])
    headline_cols = [
        "gap_type", "gap_size", "n",
        "exact_match_rate", "exact_ci_low", "exact_ci_high",
        "median_gap_cer",
        "mean_gap_cer_capped", "gap_cer_capped_ci_low", "gap_cer_capped_ci_high",
        "mean_gap_cer", "gap_cer_ci_low", "gap_cer_ci_high",
        "mean_cer", "prefix_suffix_failures",
    ]
    st.markdown(
        "**Headline: exact match and median gap-span CER** (with capped@1.0 "
        "`mean_gap_cer_capped`, uncapped `mean_gap_cer`, and secondary "
        "whole-text `mean_cer`; from `results/restoration_comparison.csv`)")
    st.dataframe(aeneas[headline_cols].round(4), hide_index=True)
    show_figure("10_latin_known_vs_unknown_gap_span_cer.png")
    st.info(
        "**Runaway fills (unknown N=1):** Four Aeneas instances hit the "
        "`unk_max_len=20` cap (`237713`, `250083`, `26100423`, `53701583`; "
        "`gap_cer` 19–20), inflating the uncapped mean to `1.2100` while "
        "median gap-span CER is `0.0000`, capped@1.0 mean is `0.1400`, and "
        "exact match is `0.86`.")
    with st.expander("Secondary metric: whole-text CER (legacy view)"):
        latin = load_csv("latin_restoration_enriched.csv")
        grouped = (latin.groupby(["gap_size", "gap_type"])["cer"]
                   .agg(["count", "mean"]).reset_index())
        pivot = grouped.pivot(index="gap_size", columns="gap_type", values="mean")
        pivot = pivot.rename(columns=lambda c: f"mean CER ({c})").round(4)
        pivot["instances per cell"] = (grouped.groupby("gap_size")["count"]
                                       .max().astype(int))
        st.markdown("**Mean whole-text CER by gap size and gap type** "
                    "(from `results/latin_restoration_enriched.csv`)")
        st.dataframe(pivot)
        show_figure("01_latin_known_vs_unknown_cer.png")
    limitation(
        "Gap-span CER (`edit_distance(gap_truth, fill) / len(gap_truth)`) and "
        "exact match are the headline restoration metrics; whole-text CER is "
        "secondary because dividing by full inscription length masks error on "
        "longer texts. On tiny unknown-length gaps (N=1, 3), a few long "
        "over-insertions inflate mean gap-span CER relative to the median and "
        "exact match. The Aeneas benchmark runs greedy beam search (beam=1) "
        "with unknown cap 20; 0 prefix/suffix preservation failures occurred "
        "across all 2,000 paired rows.")


def _section_position_period():
    st.header("2. CER by gap position and inscription period (Aeneas)")
    latin = load_csv("latin_restoration_enriched.csv")
    position = (latin.groupby(["position_bucket", "gap_type"])["cer"]
                .agg(["count", "mean"]).reset_index())
    st.markdown("**CER by gap position** (`gap_start / text_length`, thirds)")
    st.dataframe(position.round(4))
    show_figure("02_latin_cer_by_position.png")
    limitation(
        "Position is computed from `gap_start / text_length` and bucketed into "
        "thirds; the seeded gap generator produces unequal bucket sizes and "
        "each inscription contributes multiple correlated rows. Differences "
        "between buckets are descriptive, not a controlled position "
        "experiment.")

    dated = latin[latin["period"].isin(PERIODS)]
    n_all = latin["id"].nunique()
    n_dated = dated["id"].nunique()
    n_undated = latin.loc[~latin["period"].isin(PERIODS), "id"].nunique()
    period_table = (dated.groupby(["period", "gap_size", "gap_type"])["cer"]
                    .agg(["count", "mean"]).reset_index())
    st.markdown(
        f"**CER by period** (dated in-range inscriptions only: {n_dated} of "
        f"{n_all} benchmark texts, {len(dated)} of {len(latin)} instances; "
        f"{n_undated} undated/out-of-range texts excluded)")
    st.dataframe(period_table.round(4))
    show_figure("03_latin_cer_by_period.png")
    limitation(
        "Only benchmark inscriptions with a complete in-range date are kept; "
        "the undated majority is excluded and may differ systematically from "
        "dated inscriptions. Period buckets are small and differ in text "
        "length, formulaic language, provenance and gap positions, so the "
        "chart is descriptive rather than evidence of a causal period effect.")


def _section_perplexity_vs_cer():
    st.header("3. N-gram perplexity vs Aeneas restoration error")
    latin = load_csv("latin_restoration_enriched.csv")
    perplexity = load_csv("baseline_perplexity.csv")
    per_inscription = (latin.groupby("id", as_index=False)["cer"].mean()
                       .rename(columns={"cer": "mean_aeneas_cer"}))
    merged = per_inscription.merge(perplexity[["id", "perplexity"]], on="id",
                                   how="inner")
    if len(merged) != latin["id"].nunique():
        raise ValueError("missing per-inscription perplexity for a benchmark id")
    pearson_r, pearson_p = stats.pearsonr(merged["perplexity"],
                                          merged["mean_aeneas_cer"])
    spearman_rho, spearman_p = stats.spearmanr(merged["perplexity"],
                                               merged["mean_aeneas_cer"])
    st.markdown(
        f"Across **{len(merged)}** held-out inscriptions, order-5 char n-gram "
        f"perplexity and mean Aeneas CER have Pearson **r = {pearson_r:.2f}** "
        f"(p = {pearson_p:.3g}) and Spearman **rho = {spearman_rho:.2f}** "
        f"(p = {spearman_p:.3g}).")
    show_figure("04_perplexity_vs_aeneas_cer.png")
    limitation(
        "This is a descriptive correlation over benchmark inscriptions, not a "
        "causal claim: both metrics depend on text length, abbreviation "
        "density and formulaic style. Perplexity is from the classical char "
        "n-gram (not Aeneas's own language model) and per-inscription CER "
        "averages correlated gap instances. The fitted line is a visual guide "
        "only.")


def _section_restoration_comparison():
    st.header("4. Latin restoration: Aeneas vs char n-gram baseline")
    comp = load_csv("restoration_comparison.csv")
    comp_cols = [
        "system", "gap_type", "gap_size", "n",
        "exact_match_rate", "exact_ci_low", "exact_ci_high",
        "median_gap_cer",
        "mean_gap_cer_capped", "gap_cer_capped_ci_low", "gap_cer_capped_ci_high",
        "mean_gap_cer", "gap_cer_ci_low", "gap_cer_ci_high",
        "mean_cer", "prefix_suffix_failures",
    ]
    st.markdown(
        "**Headline: exact match and median gap-span CER on the same 1,000 "
        "damaged texts** (`results/restoration_comparison.csv`; capped@1.0 and "
        "uncapped means plus secondary whole-text `mean_cer`)")
    st.dataframe(comp[comp_cols].sort_values(
        ["gap_type", "gap_size", "system"]).round(4), hide_index=True)
    show_figure("11_latin_aeneas_vs_ngram_gap_span_cer.png")
    show_figure("12_latin_exact_match_aeneas_vs_ngram.png")
    with st.expander("Secondary metric: whole-text CER comparison"):
        latin = load_csv("latin_restoration_enriched.csv")
        baseline = load_csv("baseline_restoration.csv")
        combined = pd.concat(
            [latin.assign(system="aeneas_beam1"),
             baseline.assign(system="char_ngram")],
            ignore_index=True)
        table = (combined.groupby(["gap_type", "gap_size", "system"])["cer"]
                 .agg(["count", "mean"]).reset_index())
        pivot = (table.pivot_table(index=["gap_type", "gap_size"],
                                   columns="system", values="mean").round(4))
        st.markdown("**Mean whole-text CER (secondary)** "
                    "(`latin_restoration_enriched.csv` + `baseline_restoration.csv`)")
        st.dataframe(pivot)
        show_figure("05_latin_aeneas_vs_ngram.png")
    limitation(
        "Both systems are scored on identical damaged texts (paired rows), "
        "with exact match and median gap-span CER as headlines for "
        "unknown-length gaps, plus capped@1.0 and uncapped means (whole-text "
        "CER secondary). Aeneas beats char n-gram in 10/10 cells on exact "
        "match, 10/10 on median gap-span CER, and 10/10 on capped@1.0 mean "
        "gap-span CER. On uncapped mean gap-span CER, Aeneas is lower in "
        "7/10 cells (char n-gram lower in unknown N=1, 3, 5 due to runaway "
        "fills such as ids `237713`, `250083`, `26100423`, `53701583` at N=1). "
        "Aeneas runs greedily (beam=1) with unknown cap 20; the char n-gram "
        "is never told the true unknown gap length.")


def _section_retrieval():
    st.header("5. Latin parallel retrieval: Aeneas vs TF-IDF (300 queries)")
    retrieval = load_csv("retrieval_overall_300.csv")
    st.markdown("**Headline retrieval metrics (hit@k and precision@k)** "
                "(`results/retrieval_overall_300.csv`, 95% bootstrap CIs)")
    st.dataframe(retrieval[RETRIEVAL_COLS].round(4), hide_index=True)
    show_figure("06_retrieval_hit_precision.png")
    st.caption(
        "Recall@k is stored in `results/retrieval_overall_300.csv` but is not "
        "a headline metric: relevance is a proxy that labels thousands of "
        "training records as relevant per query (`mean_relevant_candidates`), "
        "so recall is tiny.")
    with st.expander("Sensitivity check: query date intervals widened by "
                     "+/-50 years (NOT a headline result)"):
        sens = load_csv("retrieval_sensitivity_margin50_300.csv")
        st.dataframe(sens[RETRIEVAL_COLS].round(4), hide_index=True)
    with st.expander("Near-duplicate held-out queries impact at k=5"):
        near = load_csv("retrieval_near_duplicate_impact_300.csv")
        cols = ["group", "system", "n_queries", "hit_at_k", "hit_ci_low",
                "hit_ci_high", "precision_at_k", "precision_ci_low",
                "precision_ci_high"]
        st.dataframe(near[near["k"] == 5][cols].round(4), hide_index=True)
    with st.expander("Unknown-length beam-width check (paired Aeneas subset)"):
        st.dataframe(load_csv("aeneas_unknown_beam_summary.csv").round(4),
                     hide_index=True)
    with st.expander("Attribution on the same 300-query sample (Aeneas)"):
        st.dataframe(load_csv("attribution_summary_300.csv").round(4),
                     hide_index=True)
    with st.expander("Religion validation (NOT independent: AI-labelled and "
                     "rules written after viewing the same texts)"):
        st.dataframe(load_csv("religion_validation_summary_l7b.csv"),
                     hide_index=True)
    limitation(
        "Relevance is a proxy (same `region_sub` plus overlapping date range), "
        "which marks thousands of training inscriptions as relevant per "
        "query. Queries are a seeded sample of eligible held-out test "
        "inscriptions, not a random sample of all inscriptions. Aeneas and "
        "TF-IDF rank the same candidate pool (training records lacking Aeneas "
        "embeddings are masked for TF-IDF). Bootstrap CIs overlap at k=1 and "
        "precision@20, and the +/-50-year sensitivity check shifts absolute "
        "values while preserving ordering, so modest differences are not "
        "strong evidence. The religion table is NOT an independent validation.")


def _section_worst():
    st.header("6. The 20 worst Latin restorations, with context")
    worst = load_csv("worst_restorations_20.csv")
    worst["text_length"] = worst["text_length"].astype(int)
    worst["gap_size"] = worst["gap_size"].astype(int)
    counts = (worst["primary_group"].value_counts()
              .rename_axis("primary_group").reset_index(name="rows"))
    st.markdown("**Manual failure groups among the 20 worst rows**")
    st.dataframe(counts, hide_index=True)
    show_figure("07_worst20_groups.png")
    st.markdown("**Worst 20 rows** (`results/worst_restorations_20.csv`; full "
                "context columns are stored in the CSV)")
    cols = ["rank", "id", "gap_size", "gap_type", "text_length", "cer",
            "primary_group", "tags", "gap_truth", "restored_span"]
    st.dataframe(worst[cols], hide_index=True)
    limitation(
        "Ranking by whole-text CER favours the shortest texts and "
        "unknown-length gaps, because a fixed edit distance is divided by a "
        "small text length; the top-20 tail is a diagnostic sample, not a "
        "representative error distribution. Failure groups are qualitative "
        "single-analyst labels and rows often fit several groups (the `tags` "
        "column records secondary themes). Ties in CER are broken "
        "deterministically by id, gap size and gap type.")


def _section_sanskrit():
    st.header("7. Sanskrit: own character n-gram, NOT Aeneas, much smaller dataset")
    san = load_csv("sanskrit_restoration_summary.csv")
    san_ppl = load_csv("sanskrit_perplexity_summary.csv")
    labels = sorted(san["model"].astype(str).unique())
    if not all("NOT Aeneas" in label for label in labels):
        raise ValueError("Sanskrit results must be labelled as own model, NOT Aeneas")
    st.warning(
        "These numbers come from our own classical character n-gram model - "
        "**NOT Aeneas** - evaluated on a much smaller, much longer-text "
        "Sanskrit dataset. No Aeneas result exists for Sanskrit.")
    st.markdown(f"**Model label in results:** `{'; '.join(labels)}`")
    st.markdown("**Sanskrit restoration summary** "
                "(`results/sanskrit_restoration_summary.csv`)")
    st.dataframe(san.round(4), hide_index=True)
    show_figure("08_sanskrit_own_model_cer.png")
    show_figure("09_latin_vs_sanskrit_whole_text_cer.png")
    st.markdown("**Sanskrit perplexity** "
                "(`results/sanskrit_perplexity_summary.csv`)")
    st.dataframe(san_ppl.round(4), hide_index=True)
    limitation(
        "The Sanskrit numbers come from our own classical character n-gram "
        "model (NOT Aeneas) trained only on the grouped training split and "
        "evaluated on the small set of held-out test texts that contain no "
        "source gap markers. Whole-text CER is dominated by the long text "
        "length and is not comparable with Latin; gap-span CER is the fairer "
        "within-Sanskrit view. The optional small neural model and optional "
        "literary-Sanskrit pretraining were not run, so no neural or "
        "pretrained Sanskrit comparison is claimed.")


def render():
    st.title("Experiments")
    st.caption(
        "Every table below is computed from CSV files in `results/`; every "
        "figure is generated from those same CSVs by the Layer 10 notebook "
        "(`analysis/experiments.ipynb`, figures in `analysis/figures/`). No "
        "model is re-run on this page.")
    for section in (_section_known_vs_unknown, _section_position_period,
                    _section_perplexity_vs_cer,
                    _section_restoration_comparison, _section_retrieval,
                    _section_worst, _section_sanskrit):
        try:
            section()
        except FileNotFoundError as exc:
            st.error(f"Missing results file: {exc}")
