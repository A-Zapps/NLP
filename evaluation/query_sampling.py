"""Layer 6: shared held-out query selection for attribution and retrieval.

All evaluation queries come from the official held-out test split
(id % 10 == 3, see docs/schema_report.md) and must satisfy:
- non-null `region_sub` (the model's 62-way province label),
- model-valid date range: both dates present, date_min <= date_max,
  -800 <= date_min and date_max < 800 (same rule as train/dataloader.py),
- no existing corpus gap markers (#, -, _),
- normalised text length accepted by Aeneas (25 <= len < 768).
"""

import random

from evaluation.make_benchmark import normalise_text

TEST_MOD = 3
DATE_MIN = -800
DATE_MAX = 800
MIN_TEXT_LEN = 25
MAX_TEXT_LEN_EXCL = 768
FORBIDDEN_MARKERS = ("#", "-", "_")

# Roman chronology bins on the query's date-range midpoint (documented in
# docs/relevance_definition.md).
PERIOD_BINS = (
    (None, 96, "Republican & Early Empire (<=96)"),
    (97, 192, "High Empire (97-192)"),
    (193, 284, "Crisis & Severan (193-284)"),
    (285, None, "Late Antiquity & later (>=285)"),
)


def is_valid_region_date(record: dict) -> bool:
    """True if the record has a province and a model-valid date range."""
    date_min = record.get("date_min")
    date_max = record.get("date_max")
    if record.get("region_sub") is None:
        return False
    if date_min is None or date_max is None:
        return False
    return DATE_MIN <= date_min <= date_max < DATE_MAX


def period_of(record: dict) -> str:
    """Assign a record to a period bin using its date-range midpoint."""
    mid = (record["date_min"] + record["date_max"]) / 2.0
    for low, high, label in PERIOD_BINS:
        if (low is None or mid >= low) and (high is None or mid <= high):
            return label
    raise ValueError(f"midpoint {mid} outside all period bins")


def select_eval_queries(records, sample_size=100, seed=42):
    """Return [(record, normalised_text)] for an evaluation query sample.

    Deterministic for a given seed; returned in ascending id order.
    """
    eligible = []
    for record in records:
        if record["id"] % 10 != TEST_MOD:
            continue
        if not is_valid_region_date(record):
            continue
        raw = record["text"]
        if any(marker in raw for marker in FORBIDDEN_MARKERS):
            continue
        text = normalise_text(raw)
        if not (MIN_TEXT_LEN <= len(text) < MAX_TEXT_LEN_EXCL):
            continue
        eligible.append((record, text))

    rng = random.Random(seed)
    rng.shuffle(eligible)
    chosen = eligible[:sample_size]
    chosen.sort(key=lambda pair: pair[0]["id"])
    return chosen
