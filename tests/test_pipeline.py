"""Layer 11 tests: backend.pipeline.analyze and validation helpers."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import pipeline  # noqa: E402

BASE_TEXT = (
    "dis manibus sacrum hoc monumentum fecit filius carissimus "
    "patri bene merenti"
)
KNOWN_TEXT = BASE_TEXT.replace("hoc", "h??")
UNKNOWN_TEXT = BASE_TEXT.replace("hoc", "h#c")
REQUIRED = ("country", "religion", "restoration", "province", "date",
            "parallels", "predicted_sentence")


@pytest.mark.parametrize(
    "text, gap_type, fragment",
    [
        ("", "known", "empty"),
        ("   \n\t ", "known", "empty"),
        (None, "known", "string"),
        ("dis * manibus " + "x " * 20, "none", "Invalid or unsupported"),
        ("dis manibus " + "x" * 5, "none", "between 25 and 767"),
        ("dis manibus " + "x" * 800, "none", "between 25 and 767"),
        (BASE_TEXT.replace("hoc", "h##"), "known", "requires at least one '?'"),
        (BASE_TEXT.replace("hoc", "h??"), "unknown", "requires at least one '#'"),
        (BASE_TEXT.replace("hoc", "h??"), "none", "cannot be used"),
        (BASE_TEXT, "none", None),  # valid control (returns ok=True)
        (BASE_TEXT.replace("hoc", "h??#"), "auto", "both"),
        (BASE_TEXT, "bogus", "Invalid gap_type"),
    ],
)
def test_latin_input_validation(text, gap_type, fragment):
    if text == BASE_TEXT and gap_type == "none":
        cleaned, resolved = pipeline.validate_latin_input(text, gap_type)
        assert resolved == "none" and cleaned == BASE_TEXT
        return
    with pytest.raises(ValueError, match=fragment):
        pipeline.validate_latin_input(text, gap_type)


def test_analyze_never_crashes_and_keeps_all_keys():
    result = pipeline.analyze("", "known")
    assert result["ok"] is False
    assert result["error"]
    for key in REQUIRED:
        assert key in result
    result2 = pipeline.analyze(BASE_TEXT.replace("hoc", "h*c"), "none")
    assert result2["ok"] is False and "Invalid" in result2["error"]
    for key in REQUIRED:
        assert key in result2


def test_five_required_inputs_and_single_model_load():
    from backend.model_loader import get_resources

    before = get_resources.cache_info()
    # 1. known gap, 2. unknown gap, 3. no gap
    cases = [("known", KNOWN_TEXT, "known"),
             ("unknown", UNKNOWN_TEXT, "unknown"),
             ("none", BASE_TEXT, "none")]
    results = {}
    for name, text, gap_type in cases:
        res = pipeline.analyze(text, gap_type)
        assert res["ok"] is True, res["error"]
        assert res["error"] is None
        assert all(key in res for key in REQUIRED)
        assert res["gap_type"] == gap_type
        # top-3 restoration for gap inputs, empty list when there is no gap
        assert isinstance(res["restoration"], list)
        assert len(res["restoration"]) <= 3
        if gap_type == "none":
            assert res["restoration"] == []
        else:
            assert 1 <= len(res["restoration"]) <= 3
            assert res["restored_text"]
        assert isinstance(res["province"], str) and res["province"]
        # approximate labels on country, religion, province, date
        assert res["country"]["approximate"] is True
        assert res["country"]["modern_country"]
        assert res["country"]["caveat"] == pipeline.addons.CAVEAT
        assert res["religion"]["approximate"] is True
        assert res["religion"]["religion"]
        assert res["province_details"]["approximate"] is True
        assert res["date"]["approximate"] is True
        assert isinstance(res["date"]["predicted_year"], float)
        assert res["date"]["label"].startswith("approx.")
        # parallels table rows
        assert len(res["parallels"]) == 5
        for rank, row in enumerate(res["parallels"], start=1):
            assert row["rank"] == rank
            assert row["id"] and row["text"]
            assert isinstance(row["score"], float)
        # predicted sentence brackets restored text / keeps prefix
        assert res["predicted_sentence"].startswith("Approximate restored text:")
        results[name] = res

    # known gap was actually restored; no-gap sentence is the cleaned text
    assert "h??" not in results["known"]["restoration"][0]["text"]
    assert results["none"]["predicted_sentence"] == \
        "Approximate restored text: " + BASE_TEXT
    assert "[" in results["known"]["predicted_sentence"]
    assert "[" in results["unknown"]["predicted_sentence"]

    after = get_resources.cache_info()
    # The bundle is loaded at most once for the whole process, no matter
    # whether an earlier test already warmed the cache.
    assert after.misses in (before.misses, before.misses + 1)
    assert after.currsize == 1
    assert after.hits >= before.hits + 9, "expected cached reuse across 3 analyses"

    # 4. empty text, 5. invalid marker
    empty = pipeline.analyze("", "known")
    assert empty["ok"] is False and "empty" in empty["error"].lower()
    bad = pipeline.analyze(BASE_TEXT.replace("hoc", "h*c"), "none")
    assert bad["ok"] is False
    assert "Invalid or unsupported character" in bad["error"]
    final = get_resources.cache_info()
    assert final.misses == after.misses == 1, "model bundle was reloaded"


def test_parallels_come_from_training_pool_only():
    from backend.model_loader import get_resources

    res = pipeline.analyze(KNOWN_TEXT, "known")
    assert res["ok"] is True
    resources = get_resources()
    emb_k = {int(k) for k in resources.retrieval["emb_k"]}
    record_number_to_id = {
        record["record_number"]: int(record["id"])
        for record in resources.dataset.values()
    }
    for row in res["parallels"]:
        dataset_id = record_number_to_id[row["id"]]
        assert dataset_id in emb_k, f"{row['id']} is not in the training pool"
        assert dataset_id % 10 not in (3, 4), (
            f"{row['id']} (id {dataset_id}) belongs to the official held-out split")


def test_optional_sanskrit_mode_is_labelled_own_model_not_aeneas():
    import json

    corpus = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl"
    rows = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
    candidates = [
        row for row in rows
        if row["split"] == "test"
        and row["metadata"].get("usable")
        and not any(marker in row["text"] for marker in "#_?")
    ]
    text = min(candidates, key=lambda row: len(row["text"]))["text"]
    pos = min(60, len(text) // 2)
    known = text[:pos] + "???" + text[pos + 3:]
    unknown = text[:pos] + "#" + text[pos + 1:]

    for damaged, gap_type in [(known, "known"), (unknown, "unknown"),
                              (text, "none")]:
        result = pipeline.analyze(damaged, gap_type, language="sanskrit")
        assert result["ok"] is True, result["error"]
        assert result["language"] == "sanskrit"
        assert "NOT Aeneas" in result["model"]
        assert result["is_aeneas"] is False and result["own_model"] is True
        for key in REQUIRED:
            assert key in result
        assert result["predicted_sentence"].startswith("Approximate restored text:")
    # multiple gaps / bad marker rejected cleanly
    multi = pipeline.analyze(known + " " + known, "known", language="sanskrit")
    assert multi["ok"] is False and "single gap" in multi["error"]
    bad = pipeline.analyze(text[:20] + "*" + text[21:], "none", language="sanskrit")
    assert bad["ok"] is False and "Invalid or unsupported" in bad["error"]
    empty = pipeline.analyze("", "known", language="sanskrit")
    assert empty["ok"] is False
