"""Layer 12 tests: Streamlit app pages, result order, single model load."""

import json
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_PATH = str(PROJECT_ROOT / "app.py")
EXPECTED_SUBHEADERS = [
    "Country (approximate)",
    "Religion (approximate)",
    "Restoration (top 3)",
    "Province (approximate)",
    "Date (approximate)",
    "Parallels (training pool)",
    "Predicted sentence",
]
KNOWN_TEXT = (
    "dis manibus sacrum h?? monumentum fecit filius carissimus "
    "patri bene merenti"
)
UNKNOWN_TEXT = (
    "dis manibus sacrum h#c monumentum fecit filius carissimus "
    "patri bene merenti"
)
NO_GAP_TEXT = (
    "dis manibus sacrum hoc monumentum fecit filius carissimus "
    "patri bene merenti"
)


def test_all_three_pages_open_without_errors():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Restore & Analyze"
    radio = at.sidebar.radio[0]
    assert list(radio.options) == ["Restore & Analyze", "Experiments", "About"]

    at.sidebar.radio[0].set_value("Experiments").run()
    assert not at.exception
    assert not at.error
    headers = [header.value for header in at.header]
    assert len(headers) == 7
    assert any("known-length vs unknown-length" in h for h in headers)
    assert any("Sanskrit" in h and "NOT Aeneas" in h for h in headers)
    # tables loaded from results CSVs (dataframes exist, no error boxes)
    assert len(at.dataframe) > 0

    at.sidebar.radio[0].set_value("About").run()
    assert not at.exception
    assert not at.error
    about_headers = [header.value for header in at.header]
    assert about_headers == ["Method", "Limitations", "Dataset licenses",
                             "Citations"]
    about_text = "\n".join(markdown.value for markdown in at.markdown)
    for needle in ["Assael", "LED", "Siddham", "DHARMA", "CC BY-SA 4.0",
                   "2574901", "Automatic detection",
                   "Character rule only", "Final detector (rule + n-gram)",
                   "Latin", "Sanskrit", "0.992"]:
        assert needle in about_text, f"About page missing {needle!r}"


def selectbox_labels(at):
    return [box.label for box in at.selectbox]


def markdown_text(at):
    return "\n".join(m.value for m in at.markdown)


def test_page1_has_no_manual_gap_or_language_selectors():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    labels = selectbox_labels(at)
    assert labels == ["Load an example"]
    assert not any(box.key in ("gap_label", "language_label")
                   for box in at.selectbox)


def test_page1_returns_result_in_order_and_loads_model_once():
    from backend.model_loader import get_resources

    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    assert not at.exception
    miss_counts = []
    for text, gap_type, expected_restorations in [
        (KNOWN_TEXT, "known", True),
        (UNKNOWN_TEXT, "unknown", True),
        (NO_GAP_TEXT, "none", False),
    ]:
        at.text_area[0].set_value(text)
        at.button[0].click().run()
        assert not at.exception
        assert not at.error
        result = at.session_state["result"]
        assert result["ok"] is True and result["error"] is None
        assert result["detected_language"] == "latin"
        assert result["detected_gap_type"] == gap_type
        if gap_type == "unknown":
            assert "Detected: Latin, unknown-length gap" in markdown_text(at)
        for key in ("country", "religion", "restoration", "province",
                    "date", "parallels", "predicted_sentence"):
            assert key in result
        # sections are shown in the exact required order
        assert [header.value for header in at.subheader] == EXPECTED_SUBHEADERS
        if expected_restorations:
            assert 1 <= len(result["restoration"]) <= 3
        else:
            assert result["restoration"] == []
        # approximate labels visible for country and religion (and others)
        markdown_body = markdown_text(at)
        assert result["country"]["modern_country"] in markdown_body
        assert "approximate" in at.subheader[0].value.lower()
        assert "approximate" in at.subheader[1].value.lower()
        assert result["religion"]["religion"] in markdown_body
        assert result["province"] in markdown_body
        assert result["date"]["label"] in markdown_body
        assert len(result["parallels"]) == 5
        assert result["predicted_sentence"].startswith(
            "Approximate restored text:")
        miss_counts.append(get_resources.cache_info().misses)

    # Model bundle loaded exactly once across the three analyses.
    info = get_resources.cache_info()
    assert info.currsize == 1
    assert set(miss_counts) == {1}
    assert info.misses == 1

    # Empty text and invalid marker: friendly error, no exception, no crash,
    # and the model must not be run for invalid gap markers.
    for bad_text in ("", KNOWN_TEXT.replace("h??", "h*c")):
        at.text_area[0].set_value(bad_text)
        at.button[0].click().run()
        assert not at.exception
        result = at.session_state["result"]
        assert result["ok"] is False and result["error"]
        assert result["detected_gap_type"] == "invalid"
        error_text = "\n".join(e.value for e in at.error)
        assert "Could not analyze the inscription" in error_text
    assert get_resources.cache_info().misses == 1


def test_page1_sanskrit_mode_labelled_not_aeneas():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    corpus = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl"
    rows = [json.loads(line) for line in
            corpus.read_text(encoding="utf-8").splitlines()]
    candidates = [
        row for row in rows
        if row["split"] == "test" and row["metadata"].get("usable")
        and not any(marker in row["text"] for marker in "#_?")
    ]
    text = min(candidates, key=lambda row: len(row["text"]))["text"]
    pos = min(60, len(text) // 2)
    damaged = text[:pos] + "???" + text[pos + 3:]
    at.text_area[0].set_value(damaged)
    at.button[0].click().run()
    assert not at.exception
    result = at.session_state["result"]
    assert result["ok"] is True, result["error"]
    assert result["language"] == "sanskrit"
    assert result["detected_language"] == "sanskrit"
    assert result["detected_gap_type"] == "known"
    assert "Detected: Sanskrit, known-length gap" in markdown_text(at)
    assert "NOT Aeneas" in result["model"]
    assert [header.value for header in at.subheader] == EXPECTED_SUBHEADERS
    warning_text = "\n".join(w.value for w in at.warning)
    assert "NOT Aeneas" in warning_text
    assert "Sanskrit (own model, NOT Aeneas)" in warning_text


def test_page1_uncertain_language_blocks_model_and_shows_fallback():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    # Ambiguous plain-ASCII text: no language-specific characters and the
    # n-gram evidence is weak, so the detector must return uncertain.
    ambiguous = "a" * 28 + "??"
    at.text_area[0].set_value(ambiguous)
    at.button[0].click().run()
    assert not at.exception
    result = at.session_state["result"]
    assert result["ok"] is False
    assert result["blocked"] == "uncertain_language"
    assert result["detected_language"] == "uncertain"
    assert result["detected_gap_type"] == "known"
    assert "Detected: uncertain language, known-length gap" in markdown_text(at)
    assert not at.subheader
    assert not at.error
    info_text = "\n".join(item.value for item in at.info)
    assert "not run" in info_text
    boxes = selectbox_labels(at)
    assert "Choose the language" in boxes
    fallback = at.selectbox(key="manual_language")
    assert list(fallback.options) == [
        "Latin (Aeneas)", "Sanskrit (own model, NOT Aeneas)"]

    # Choosing a language continues with the pipeline and the detected gap.
    fallback.select("Sanskrit (own model, NOT Aeneas)").run()
    assert not at.exception
    result = at.session_state["result"]
    assert result["ok"] is True, result.get("error")
    assert result["language"] == "sanskrit"
    assert result["manual_language"] == "sanskrit"
    assert "NOT Aeneas" in result["model"]
    assert [header.value for header in at.subheader] == EXPECTED_SUBHEADERS
    assert "Choose the language" not in selectbox_labels(at)


def test_page1_invalid_gap_blocks_without_language_fallback():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    at.text_area[0].set_value(KNOWN_TEXT.replace("h??", "h?#c"))
    at.button[0].click().run()
    assert not at.exception
    result = at.session_state["result"]
    assert result["ok"] is False
    assert result["blocked"] == "invalid_gap"
    assert result["detected_gap_type"] == "invalid"
    error_text = "\n".join(e.value for e in at.error)
    assert "both '?' and '#'" in error_text
    assert "Choose the language" not in selectbox_labels(at)
    assert not at.subheader
