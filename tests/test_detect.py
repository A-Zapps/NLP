"""Unit tests for automatic gap-type and language detection."""

import csv
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.detect import (  # noqa: E402
    detect_gap_type,
    detect_gap_type_detail,
    detect_language,
)

LATIN_BASE = (
    "dis manibus sacrum {gap} monumentum fecit filius carissimus "
    "patri bene merenti"
)
SANSKRIT_BASE = (
    "svasti valabhītaḥ prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabala "
    "{gap} maṇḍalābhogasaṁsakta"
)


def latin(gap=""):
    return LATIN_BASE.format(gap=gap)


def sanskrit(gap=""):
    return SANSKRIT_BASE.format(gap=gap)


@pytest.mark.parametrize("text,expected", [
    # Latin: no gap, known '?', unknown '#', mixed, invalid marker, empty.
    (latin(), "none"),
    (latin("h??"), "known"),
    (latin("h#c"), "unknown"),
    (latin("h?#c"), "invalid"),
    (latin("h*c"), "invalid"),
    ("", "invalid"),
    # Sanskrit: no gap, known, unknown, mixed, invalid marker, empty.
    (sanskrit(), "none"),
    (sanskrit("ta??kaṃ"), "known"),
    (sanskrit("ta#kaṃ"), "unknown"),
    (sanskrit("ta?#kaṃ"), "invalid"),
    (sanskrit("ta*kaṃ"), "invalid"),
    ("   ", "invalid"),
])
def test_detect_gap_type_cases(text, expected):
    assert detect_gap_type(text) == expected
    status, message = detect_gap_type_detail(text)
    assert status == expected
    if expected == "invalid":
        assert message
    else:
        assert message == ""


def test_detect_gap_type_invalid_messages_are_clear():
    status, message = detect_gap_type_detail(latin("h?#c"))
    assert status == "invalid"
    assert "both '?' and '#'" in message

    status, message = detect_gap_type_detail(latin("h*c"))
    assert status == "invalid"
    assert "'*'" in message

    status, message = detect_gap_type_detail("")
    assert status == "invalid"
    assert "empty" in message.lower()

    status, message = detect_gap_type_detail(sanskrit("ta*kaṃ"))
    assert status == "invalid"
    assert "'*'" in message


def test_detect_gap_type_requires_real_pipeline_validation():
    # A text that is valid Sanskrit but invalid Latin (diacritics) must still
    # get its gap type from the Sanskrit validator; an unsupported character
    # is rejected by both validators even though the marker looks fine.
    assert detect_gap_type(sanskrit("ta??kaṃ")) == "known"
    assert detect_gap_type("dis manibus sacrum h?? monumentum !!! fecit "
                           "filius carissimus") == "invalid"


def test_detect_language_latin_and_sanskrit():
    label, confidence, reason = detect_language(latin("h??"))
    assert label == "latin"
    assert 0.0 <= confidence <= 1.0
    assert "n-gram" in reason

    label, confidence, reason = detect_language(
        latin("h??") + " qui zelat")
    assert label == "latin"
    assert "q" in reason or "z" in reason

    label, confidence, reason = detect_language(sanskrit("ta??kaṃ"))
    assert label == "sanskrit"
    assert 0.0 <= confidence <= 1.0
    assert "transliteration" in reason


@pytest.mark.parametrize("text", [
    "",
    "   ",
    "dis manibus sacrum",            # short
    "a" * 30,                        # weak n-gram evidence
    "a" * 28 + "??",                 # weak n-gram evidence with a gap
    "dis manibus q?? śrī monumentum fecit filius carissimus",  # conflict
    "नमो बुद्धाय नमो धर्माय नमो संघाय बुद्धं शरणं गच्छामि",  # unseen script
])
def test_detect_language_uncertain_cases_never_force_a_guess(text):
    label, confidence, reason = detect_language(text)
    assert label == "uncertain"
    assert 0.0 <= confidence <= 1.0
    assert reason


def test_language_detection_results_csv_exists_and_covers_both_languages():
    path = PROJECT_ROOT / "results" / "language_detection.csv"
    assert path.exists(), "run scripts/evaluate_language_detection.py"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows
    for method in ("rule_only", "final"):
        for language in ("latin", "sanskrit"):
            overall = [row for row in rows
                       if row["method"] == method
                       and row["true_language"] == language
                       and row["length_bucket"] == "all"]
            assert len(overall) == 1, (method, language)
            row = overall[0]
            for column in ("n", "pred_latin", "pred_sanskrit",
                           "pred_uncertain", "correct", "accuracy",
                           "decided_accuracy", "uncertain_share"):
                assert column in row
    # The held-out Sanskrit benchmark is caught by the character rule alone.
    skt_rule = [row for row in rows if row["method"] == "rule_only"
                and row["true_language"] == "sanskrit"
                and row["length_bucket"] == "all"][0]
    assert skt_rule["accuracy"] == "1.0"
    # The final detector is not worse than the rule-only baseline on Latin.
    lat_rule = [row for row in rows if row["method"] == "rule_only"
                and row["true_language"] == "latin"
                and row["length_bucket"] == "all"][0]
    lat_final = [row for row in rows if row["method"] == "final"
                 and row["true_language"] == "latin"
                 and row["length_bucket"] == "all"][0]
    assert float(lat_final["accuracy"]) > float(lat_rule["accuracy"])
