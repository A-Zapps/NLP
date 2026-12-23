"""Unit tests for the pure evaluation helpers (no model loading needed)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.attribution_eval import (  # noqa: E402
    YEAR_BIN_CENTRES,
    date_error,
    predicted_years,
)
from evaluation.make_benchmark import (  # noqa: E402
    choose_start,
    make_instance,
    normalise_text,
    select_inscriptions,
)
from evaluation.metrics import (  # noqa: E402
    character_error_rate,
    exact_match,
    levenshtein_distance,
    top_k_match,
)
from evaluation.query_sampling import (  # noqa: E402
    is_valid_region_date,
    period_of,
    select_eval_queries,
)
from evaluation.retrieval_eval import (  # noqa: E402
    candidate_is_relevant,
    date_ranges_overlap,
    score_ranking,
)


def test_levenshtein_and_cer():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("same", "same") == 0
    assert character_error_rate("abcd", "abxd") == 0.25
    assert exact_match("a", "a") and not exact_match("a", "b")
    assert top_k_match(["x", "truth"], "truth", 2)
    assert not top_k_match(["x", "truth"], "truth", 1)


def test_benchmark_gap_generator():
    assert normalise_text("  AbC, de?  F ") == "abc de f"
    text = "a" * 20 + "abcdefghij" + "b" * 20
    start1 = choose_start(text, 5, seed=42, record_id=13)
    start2 = choose_start(text, 5, seed=42, record_id=13)
    assert start1 == start2
    assert choose_start("short", 5, seed=42, record_id=13) is None
    known = make_instance(13, "HD1", text, 5, "known", start1, 42)
    unknown = make_instance(13, "HD1", text, 5, "unknown", start1, 42)
    assert known["damaged_text"][start1:start1 + 5] == "?????"
    assert unknown["damaged_text"][start1:start1 + 1] == "#"
    assert known["gap_truth"] == text[start1:start1 + 5]
    assert known["truth"] == text


def test_benchmark_selection_is_held_out():
    long_text = "dis manibus sacrum " * 4  # length > 50, no gaps
    records = [
        {"id": 13, "record_number": "A", "text": long_text},
        {"id": 14, "record_number": "B", "text": long_text},  # valid split
        {"id": 23, "record_number": "C", "text": long_text + " _"},
        {"id": 3, "record_number": "D", "text": "too short"},
        {"id": 9000000003, "record_number": "E", "text": long_text},
    ]
    chosen = select_inscriptions(records, sample_size=10, seed=42)
    ids = sorted(record["id"] for record, _ in chosen)
    assert ids == [13, 9000000003]
    again = select_inscriptions(records, sample_size=10, seed=42)
    assert ids == sorted(record["id"] for record, _ in again)


def test_year_prediction_and_date_error():
    assert abs(YEAR_BIN_CENTRES[0] + 795) < 1e-9
    assert abs(YEAR_BIN_CENTRES[-1] - 795) < 1e-9
    scores = [0.0] * 160
    scores[100] = 1.0  # bin centre -800 + 100*10 + 5 = 205
    expected, mode = predicted_years(scores)
    assert abs(expected - 205.0) < 1e-9 and mode == 205.0
    assert date_error(205.0, 100, 200) == 5.0
    assert date_error(150.0, 100, 200) == 0.0
    assert date_error(90.0, 100, 200) == 10.0


def test_date_overlap_and_relevance_rule():
    assert date_ranges_overlap(100, 200, 200, 300)  # inclusive endpoint
    assert not date_ranges_overlap(100, 200, 201, 300)
    query = {"region_sub": "Roma", "date_min": 100, "date_max": 200}
    same = {"region_sub": "Roma", "date_min": 150, "date_max": 250}
    other_region = {"region_sub": "Baetica", "date_min": 150, "date_max": 250}
    too_late = {"region_sub": "Roma", "date_min": 201, "date_max": 250}
    no_date = {"region_sub": "Roma", "date_min": None, "date_max": None}
    inverted = {"region_sub": "Roma", "date_min": 250, "date_max": 150}
    assert candidate_is_relevant(query, same)
    assert not candidate_is_relevant(query, other_region)
    assert not candidate_is_relevant(query, too_late)
    assert not candidate_is_relevant(query, no_date)
    assert not candidate_is_relevant(query, inverted)


def test_ranking_metrics():
    scores = score_ranking([1, 2, 3, 4], {2, 5, 6}, ks=[1, 2, 4])
    assert scores[1]["hits"] == 0 and scores[1]["hit"] == 0
    assert scores[2]["hits"] == 1 and scores[2]["hit"] == 1
    assert abs(scores[2]["recall"] - 1 / 3) < 1e-9
    assert abs(scores[2]["precision"] - 0.5) < 1e-9
    assert abs(scores[4]["precision"] - 0.25) < 1e-9
    assert score_ranking([], set(), ks=[1])[1]["recall"] is None


def test_query_sampling_and_periods():
    valid = {"id": 13, "region_sub": "Roma", "date_min": 100, "date_max": 200,
             "text": "dis manibus sacrum " * 4}
    assert is_valid_region_date(valid)
    assert not is_valid_region_date({**valid, "region_sub": None})
    assert not is_valid_region_date({**valid, "date_min": None})
    assert not is_valid_region_date({**valid, "date_min": 250, "date_max": 200})
    assert not is_valid_region_date({**valid, "date_max": 800})
    assert not is_valid_region_date({**valid, "date_min": -801})
    assert period_of({"date_min": -100, "date_max": 0}) == \
        "Republican & Early Empire (<=96)"
    assert period_of({"date_min": 97, "date_max": 97}) == "High Empire (97-192)"
    assert period_of({"date_min": 193, "date_max": 284}) == \
        "Crisis & Severan (193-284)"
    assert period_of({"date_min": 285, "date_max": 300}) == \
        "Late Antiquity & later (>=285)"
    records = [
        valid,
        {**valid, "id": 14},  # validation split
        {**valid, "id": 23, "text": valid["text"] + " _"},  # existing gap
        {**valid, "id": 33, "region_sub": None},
        {**valid, "id": 43, "date_min": -900, "date_max": 0},
        {**valid, "id": 53, "text": "short text"},
    ]
    chosen = select_eval_queries(records, sample_size=10, seed=42)
    assert [record["id"] for record, _ in chosen] == [13]
    assert chosen == select_eval_queries(records, sample_size=10, seed=42)
