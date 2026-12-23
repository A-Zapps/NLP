"""Tests for the Layer 9 Sanskrit character n-gram model (OWN, NOT Aeneas)."""

import csv
import json
import math
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.char_ngram import CharNgramLM, EOS  # noqa: E402
from evaluation.metrics import character_error_rate, levenshtein_distance  # noqa: E402
from sanskrit.ngram_lm import (  # noqa: E402
    FastCharNgramLM,
    SANSKRIT_MODEL_LABEL,
    normalise_sanskrit_text,
)

CORPUS = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl"
RESULTS = PROJECT_ROOT / "results"
TEXTS = [
    "svasti śrī valabhītaḥ prasabhapraṇatāmitrāṇāṁ maitrakāṇām",
    "svasti vijayaskandhāvārād bharukacchavāsakāt prasabha",
    "svasti śrī maitrakāṇāṁ atulabalasampannamaṇḍalā",
    "dattā sāsanavidhinā brāhmaṇānāṁ bahubhir gobhih",
]


def fitted_pair():
    ref = CharNgramLM(active_order=4, max_order=5, add_k=0.1, lam=0.7)
    ref.fit(TEXTS)
    fast = FastCharNgramLM(active_order=4, max_order=5, add_k=0.1, lam=0.7)
    fast.fit(TEXTS)
    return ref, fast


def test_fast_lm_matches_reference_probabilities():
    ref, fast = fitted_pair()
    context = "śrī"
    for symbol in ("a", "k", " ", EOS):
        assert abs(ref.prob_symbol(symbol, context)
                   - fast.prob_symbol(symbol, context)) < 1e-12
    ref_dist = ref.next_char_distribution(context)
    fast_dist = fast.next_char_distribution(context)
    assert ref.symbols == fast.symbols
    for symbol in ref.symbols:
        assert abs(ref_dist[symbol] - fast_dist[symbol]) < 1e-12
    lp_ref, n_ref, ppl_ref = ref.score_text(TEXTS[0])
    lp_fast, n_fast, ppl_fast = fast.score_text(TEXTS[0])
    assert n_ref == n_fast
    assert abs(lp_ref - lp_fast) < 1e-9
    assert abs(ppl_ref - ppl_fast) < 1e-9
    assert math.isfinite(ppl_fast) and ppl_fast > 0


def test_known_gap_restores_exact_length():
    _, lm = fitted_pair()
    damaged = "svasti " + "?????" + " valabhītaḥ"
    restored = lm.restore(damaged, "known")
    assert "?" not in restored
    assert len(restored) == len(damaged)
    assert restored.startswith("svasti ") and restored.endswith(" valabhītaḥ")


def test_unknown_gap_stopping_rule_never_told_true_length():
    _, lm = fitted_pair()
    prefix, suffix = "svasti ", "śrī valabhītaḥ"
    damaged = prefix + "#" + suffix
    # restore() accepts only the damaged text and gap type; max_gap_len is a
    # cap, not the hidden length.
    restored = lm.restore(damaged, "unknown", max_gap_len=4)
    assert restored.startswith(prefix) and restored.endswith(suffix)
    inserted = restored[len(prefix):len(restored) - len(suffix)]
    assert 1 <= len(inserted) <= 4
    assert lm.restore(damaged, "unknown", max_gap_len=4) == restored
    # Same damaged text with a different cap is free to choose differently.
    longer = lm.restore(damaged, "unknown", max_gap_len=12)
    longer_inserted = longer[len(prefix):len(longer) - len(suffix)]
    assert 1 <= len(longer_inserted) <= 12


def test_normalise_replaces_gap_marker():
    assert normalise_sanskrit_text("  svasti #  śrī\n# vala ") == \
        "svasti śrī vala"


@pytest.mark.skipif(not CORPUS.exists(), reason="corpus not built yet")
def test_sanskrit_split_groups_and_train_test_disjoint():
    rows = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
    split_of_group = {}
    for row in rows:
        previous = split_of_group.setdefault(row["group_id"], row["split"])
        assert previous == row["split"]
    train_ids = {r["id"] for r in rows if r["split"] == "train"}
    test_ids = {r["id"] for r in rows if r["split"] == "test"}
    valid_ids = {r["id"] for r in rows if r["split"] == "valid"}
    assert train_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(valid_ids)
    assert valid_ids.isdisjoint(test_ids)


def read_csv(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


@pytest.mark.skipif(not (RESULTS / "sanskrit_restoration.csv").exists(),
                    reason="Layer 9 results not generated yet")
def test_sanskrit_restoration_results_are_labelled_own_model():
    rows = read_csv(RESULTS / "sanskrit_restoration.csv")
    assert rows
    assert "NOT Aeneas" in SANSKRIT_MODEL_LABEL
    assert all("NOT Aeneas" in r["model"] and "own model" in r["model"]
               for r in rows)
    summary = read_csv(RESULTS / "sanskrit_restoration_summary.csv")
    assert all("NOT Aeneas" in r["model"] for r in summary)
    ppl = read_csv(RESULTS / "sanskrit_perplexity.csv")
    assert all("NOT Aeneas" in r["model"] for r in ppl)
    ppl_summary = read_csv(RESULTS / "sanskrit_perplexity_summary.csv")
    assert all("NOT Aeneas" in r["model"] for r in ppl_summary)

    cells = {(int(r["gap_size"]), r["gap_type"]) for r in rows}
    expected_cells = {(n, t) for n in (1, 3, 5, 10, 20)
                      for t in ("known", "unknown")}
    assert cells == expected_cells
    for cell in summary:
        n, gap_type = int(cell["gap_size"]), cell["gap_type"]
        subset = [r for r in rows if int(r["gap_size"]) == n
                  and r["gap_type"] == gap_type]
        assert int(cell["n"]) == len(subset) == 25
        assert abs(float(cell["mean_cer"])
                   - sum(float(r["cer"]) for r in subset) / len(subset)) < 1e-5
        assert float(cell["cer_ci_low"]) <= float(cell["cer_ci_high"])
    # Spot-check CER and gap CER recomputation on every row.
    for row in rows:
        n = int(row["gap_size"])
        start = int(row["gap_start"])
        truth = row["truth"]
        prediction = row["prediction"]
        if row["gap_type"] == "known":
            assert row["damaged_text"][start:start + n] == "?" * n
        else:
            assert row["damaged_text"][start:start + 1] == "#"
        cer = character_error_rate(truth, prediction)
        assert abs(cer - float(row["cer"])) < 1e-5
        gap_cer = levenshtein_distance(row["gap_truth"], row["fill"]) / len(
            row["gap_truth"])
        assert abs(gap_cer - float(row["gap_cer"])) < 1e-5
        assert abs(cer - gap_cer * len(row["gap_truth"]) / len(truth)) < 1e-5


@pytest.mark.skipif(not (RESULTS / "sanskrit_restoration.csv").exists(),
                    reason="Layer 9 results not generated yet")
def test_sanskrit_benchmark_uses_only_held_out_test_texts():
    corpus = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
    row_by_id = {r["id"]: r for r in corpus}
    rows = read_csv(RESULTS / "sanskrit_restoration.csv")
    used_ids = {r["id"] for r in rows}
    assert used_ids
    for row_id in used_ids:
        record = row_by_id[row_id]
        assert record["split"] == "test"
        assert record["metadata"]["usable"] is True
        assert not any(m in record["text"] for m in ("#", "_", "?"))


@pytest.mark.skipif(not (RESULTS / "sanskrit_perplexity.csv").exists(),
                    reason="Layer 9 results not generated yet")
def test_sanskrit_perplexity_covers_valid_and_test_orders_3_to_6():
    corpus = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
    split_of = {r["id"]: r["split"] for r in corpus}
    ppl = read_csv(RESULTS / "sanskrit_perplexity.csv")
    assert {r["split"] for r in ppl} == {"valid", "test"}
    assert {int(r["order"]) for r in ppl} == {3, 4, 5, 6}
    for row in ppl:
        assert split_of[row["id"]] == row["split"]
        n = int(row["n_symbols"])
        lp = float(row["total_logprob"])
        assert abs(math.exp(-lp / n) - float(row["perplexity"])) < 0.01
    summary = read_csv(RESULTS / "sanskrit_perplexity_summary.csv")
    for row in summary:
        split, order = row["split"], int(row["order"])
        subset = [r for r in ppl if r["split"] == split
                  and int(r["order"]) == order]
        total_lp = sum(float(r["total_logprob"]) for r in subset)
        total_n = sum(int(r["n_symbols"]) for r in subset)
        expected = math.exp(-total_lp / total_n)
        assert abs(expected - float(row["aggregate_perplexity"])) < 0.01
