"""Layer 14 tests: Latin gap-span CER extraction, summary, and comparison CSV."""

import csv
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (  # noqa: E402
    extract_gap_fill,
    gap_span_cer,
    split_damaged_text,
)

RESULTS = PROJECT_ROOT / "results"


def _read_rows(name: str) -> list[dict[str, str]]:
    with open(RESULTS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_split_and_extract_gap_fill_valid_cases():
    # Known gap in middle
    damaged = "dis manibus ??? sacrum"
    prefix, marker, suffix = split_damaged_text(damaged, "known")
    assert (prefix, marker, suffix) == ("dis manibus ", "???", " sacrum")
    fill = extract_gap_fill(damaged, "dis manibus hic sacrum", "known")
    assert fill == "hic"
    assert gap_span_cer("hic", fill) == 0.0
    assert gap_span_cer("hoc", fill) == pytest.approx(1 / 3)

    # Unknown gap with variable-length fill (including empty prefix/suffix)
    assert extract_gap_fill("# end", "hello end", "unknown") == "hello"
    assert extract_gap_fill("start #", "start world", "unknown") == "world"
    assert extract_gap_fill("a#b", "ab", "unknown") == ""  # empty fill allowed


def test_extract_gap_fill_rejects_broken_prefix_or_suffix():
    with pytest.raises(ValueError, match="prefix/suffix not preserved"):
        extract_gap_fill("abc??def", "abxXXdef", "known")
    with pytest.raises(ValueError, match="prefix/suffix not preserved"):
        extract_gap_fill("abc#def", "abcXXdeg", "unknown")
    with pytest.raises(ValueError, match="prefix/suffix not preserved"):
        extract_gap_fill("abc#def", "abcdef"[:-1], "unknown")
    with pytest.raises(ValueError, match="more than one"):
        split_damaged_text("a?b?c", "known")
    with pytest.raises(ValueError, match="more than one"):
        split_damaged_text("a#b#c", "unknown")
    with pytest.raises(ValueError, match="unexpectedly contains"):
        split_damaged_text("a?#b", "known")


def test_latin_gap_span_outputs_and_comparison_csv():
    instances = _read_rows("latin_benchmark_instances.csv")
    aeneas_gap = _read_rows("latin_restoration_gap_span.csv")
    baseline_gap = _read_rows("baseline_restoration_gap_span.csv")
    summary = _read_rows("latin_restoration_gap_span_summary.csv")
    comparison = _read_rows("restoration_comparison.csv")
    legacy = _read_rows("restoration_comparison_whole_text_only.csv")

    assert len(instances) == 1000
    assert len(aeneas_gap) == 1000
    assert len(baseline_gap) == 1000
    assert len(legacy) == 20
    assert len(comparison) == 20
    assert len(summary) == 20

    # Verify zero prefix/suffix preservation failures and exact-match consistency
    for label, rows in (("aeneas_beam1", aeneas_gap), ("char_ngram", baseline_gap)):
        for inst, row in zip(instances, rows):
            assert row["id"] == inst["id"]
            assert row["gap_size"] == inst["gap_size"]
            assert row["gap_type"] == inst["gap_type"]
            assert int(row["prefix_preserved"]) == 1, f"{label} prefix fail on {row['id']}"
            assert int(row["suffix_preserved"]) == 1, f"{label} suffix fail on {row['id']}"
            assert row["extraction_error"] == ""
            recomputed_fill = extract_gap_fill(
                inst["damaged_text"], row["prediction"], row["gap_type"]
            )
            assert row["gap_fill"] == recomputed_fill
            assert float(row["gap_cer"]) == pytest.approx(
                gap_span_cer(inst["gap_truth"], recomputed_fill), abs=1e-6
            )
            assert float(row["gap_cer_capped"]) == pytest.approx(
                min(1.0, float(row["gap_cer"])), abs=1e-6
            )
            assert 0.0 <= float(row["gap_cer_capped"]) <= 1.0
            assert int(row["gap_exact_match"]) == int(row["exact_match"])

    # Headline columns appear before secondary whole-text mean_cer
    comp_cols = list(comparison[0].keys())
    assert comp_cols.index("mean_gap_cer") < comp_cols.index("mean_cer")
    assert comp_cols.index("exact_match_rate") < comp_cols.index("mean_cer")
    for required in (
        "median_gap_cer",
        "mean_gap_cer_capped", "gap_cer_capped_ci_low", "gap_cer_capped_ci_high",
        "gap_cer_ci_low", "gap_cer_ci_high",
        "exact_ci_low", "exact_ci_high",
        "prefix_suffix_failures",
    ):
        assert required in comp_cols

    # Verify every CI brackets its point estimate and systems match
    assert {r["system"] for r in comparison} == {"aeneas_beam1", "char_ngram"}
    for row in comparison:
        assert int(row["n"]) == 100
        assert int(row["prefix_suffix_failures"]) == 0
        assert float(row["gap_cer_ci_low"]) <= float(row["mean_gap_cer"]) <= float(row["gap_cer_ci_high"])
        assert float(row["gap_cer_capped_ci_low"]) <= float(row["mean_gap_cer_capped"]) <= float(row["gap_cer_capped_ci_high"])
        assert 0.0 <= float(row["mean_gap_cer_capped"]) <= 1.0
        assert float(row["exact_ci_low"]) <= float(row["exact_match_rate"]) <= float(row["exact_ci_high"])
        assert float(row["cer_ci_low"]) <= float(row["mean_cer"]) <= float(row["cer_ci_high"])

    # Secondary whole-text mean_cer in rebuilt CSV matches legacy table
    legacy_map = {
        (r["system"], int(r["gap_size"]), r["gap_type"]): float(r["mean_cer"])
        for r in legacy
    }
    for row in comparison:
        key = (row["system"], int(row["gap_size"]), row["gap_type"])
        assert float(row["mean_cer"]) == pytest.approx(legacy_map[key], abs=1e-6)


def test_layer14_hygiene_and_licenses():
    assert (PROJECT_ROOT / "DATA_LICENSES.md").is_file()
    for name in ("attribute.json", "restore.json", "contextualize.json"):
        assert not (PROJECT_ROOT / name).exists(), f"{name} should be moved out of root"
        assert (PROJECT_ROOT / "results" / "smoke" / name).is_file()
    assert not (
        PROJECT_ROOT / "data" / "sanskrit" / "siddham" / "20190221" / "desktop.ini"
    ).exists()


def test_char_ngram_default_does_not_overwrite_restoration_comparison():
    source = (PROJECT_ROOT / "baselines" / "char_ngram.py").read_text(encoding="utf-8")
    assert '"restoration_comparison_whole_text_only.csv"' in source
    assert 'default=str(\n        PROJECT_ROOT / "results" / "restoration_comparison.csv")' not in source
