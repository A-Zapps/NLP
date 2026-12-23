"""Layer 13: explicit leakage / retrieval-pool exclusion assertions."""

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.char_ngram import TRAIN_EXCLUDED_MODS  # noqa: E402
from backend.aeneas_api import retrieve_ids  # noqa: E402
from backend.model_loader import get_resources  # noqa: E402

RESULTS = PROJECT_ROOT / "results"


def _read_rows(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_latin_results_are_held_out_and_never_in_char_ngram_training():
    latin = _read_rows("latin_restoration.csv")
    baseline = _read_rows("baseline_restoration.csv")
    perplexity = _read_rows("baseline_perplexity.csv")
    assert len(latin) == 1000 and len(baseline) == 1000
    latin_ids = {int(row["id"]) for row in latin}
    baseline_ids = {int(row["id"]) for row in baseline}
    perplexity_ids = {int(row["id"]) for row in perplexity}
    assert latin_ids == baseline_ids == perplexity_ids
    # Official split: id % 10 == 3 is test, == 4 is validation, else train.
    assert all(record_id % 10 == 3 for record_id in latin_ids)
    # The char n-gram trains on id % 10 not in {3, 4}; no benchmark id can
    # ever satisfy that training predicate.
    assert TRAIN_EXCLUDED_MODS == (3, 4)
    assert not any(record_id % 10 not in TRAIN_EXCLUDED_MODS
                   for record_id in latin_ids)
    # Every benchmark id exists once in led.json.
    led = json.loads((PROJECT_ROOT / "data" / "led.json").read_text(encoding="utf-8"))
    by_id = {int(record["id"]): record for record in led}
    assert latin_ids <= set(by_id)
    assert all(record_id % 10 == 3 for record_id in (latin_ids & set(by_id)))


def test_retrieval_predictions_exclude_query_and_held_out_items():
    predictions = _read_rows("retrieval_predictions_300.csv")
    resources = get_resources()
    pool = {int(k) for k in resources.retrieval["emb_k"]}
    assert len(pool) == 144196
    assert all(candidate_id % 10 not in (3, 4) for candidate_id in pool)
    systems = {row["system"] for row in predictions}
    assert systems == {"aeneas_embedding", "tfidf_char35"}
    query_ids = {int(row["query_id"]) for row in predictions}
    assert len(query_ids) == 300
    assert all(query_id % 10 == 3 for query_id in query_ids)
    for row in predictions:
        query_id = int(row["query_id"])
        candidate_id = int(row["candidate_id"])
        assert candidate_id != query_id, "query returned itself"
        assert candidate_id % 10 not in (3, 4), "held-out item in ranking"
        assert candidate_id not in query_ids, "query set item in ranking"
        assert candidate_id in pool, "candidate outside training pool"
    # Same checks for the earlier 100-query run.
    predictions_100 = _read_rows("retrieval_predictions.csv")
    for row in predictions_100:
        query_id = int(row["query_id"])
        candidate_id = int(row["candidate_id"])
        assert query_id % 10 == 3
        assert candidate_id != query_id
        assert candidate_id % 10 not in (3, 4)
        assert candidate_id in pool


def test_retrieve_ids_excludes_own_query_and_never_returns_test_items():
    resources = get_resources()
    pool = {int(k) for k in resources.retrieval["emb_k"]}
    # Pick a training record that is present in the retrieval pool.
    own_id = next(int(k) for k in resources.retrieval["emb_k"])
    own_text = resources.dataset[own_id]["text"]
    # Make the text valid for the embedding model (>= 25 chars, < 768).
    query_text = " ".join(own_text.split())[:500]
    if len(query_text) < 25:
        query_text = (query_text + " dis manibus sacrum hoc monumentum fecit")[:500]
    results = retrieve_ids(query_text, top_k=5, include_test=False,
                           exclude_id=own_id)
    returned_ids = [item["id"] for item in results]
    assert len(returned_ids) == 5
    assert own_id not in returned_ids, "exclude_id was not honoured"
    assert all(cid in pool for cid in returned_ids)
    assert all(cid % 10 not in (3, 4) for cid in returned_ids)
