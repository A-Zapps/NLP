"""Tests for the Page 1 "Load an example" dropdown and data/demo_examples.json."""

import json
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_PATH = str(PROJECT_ROOT / "app.py")
EXAMPLES_PATH = PROJECT_ROOT / "data" / "demo_examples.json"
GAP_DETECTED_TEXT = {
    "known": "known-length gap",
    "unknown": "unknown-length gap",
    "none": "no gap",
}


def load_examples():
    return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))


def example_labels(examples):
    """Same label format as app.py (kept here so the test is independent)."""
    labels = []
    for index, example in enumerate(examples, start=1):
        gap = {
            "known": f"known gap ({example.get('gap_size')} '?' chars)",
            "unknown": "unknown gap ('#')",
            "none": "no gap",
        }[example["gap_type"]]
        labels.append(f"Example {index}: id {example['id']} ({gap})")
    return labels


def test_demo_examples_json_loads_five_held_out_examples():
    examples = load_examples()
    assert isinstance(examples, list) and len(examples) == 5
    for example in examples:
        # Held-out split: official test rule id % 10 == 3.
        assert example["id"] % 10 == 3, example["id"]
        for key in ("id", "damaged_text", "original_text", "gap_type"):
            assert key in example
        assert example["damaged_text"] and example["original_text"]
        assert example["gap_type"] in GAP_DETECTED_TEXT
    gap_types = [example["gap_type"] for example in examples]
    assert gap_types.count("known") == 2
    assert gap_types.count("unknown") == 2
    assert gap_types.count("none") == 1

    records = {record["id"]: record
               for record in json.loads(
                   (PROJECT_ROOT / "data" / "led.json").read_text(encoding="utf-8"))}
    for example in examples:
        record = records[example["id"]]
        assert record["region_sub"] and record["date_min"] is not None
        assert record["date_max"] is not None
        if example["gap_type"] == "none":
            assert example["damaged_text"] == example["original_text"]
        elif example["gap_type"] == "known":
            assert "?" in example["damaged_text"]
            assert example["damaged_text"] != example["original_text"]
        else:
            assert "#" in example["damaged_text"]
            assert example["damaged_text"] != example["original_text"]


def test_selecting_each_example_fills_inputs_and_analyze_shows_original():
    examples = load_examples()
    labels = example_labels(examples)
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    assert not at.exception

    dropdown = at.selectbox(key="example_choice")
    assert dropdown.label == "Load an example"
    assert list(dropdown.options)[1:] == labels

    for label, example in zip(labels, examples):
        at.selectbox(key="example_choice").select(label).run()
        assert not at.exception
        # Selecting fills the text box only but does NOT analyze; the manual
        # gap/language selectors no longer exist.
        assert at.text_area[0].value == example["damaged_text"]
        assert [box.label for box in at.selectbox] == ["Load an example"]
        assert not any(box.key in ("gap_label", "language_label")
                       for box in at.selectbox)
        assert at.session_state["result"] is None
        assert len(at.subheader) == 0

        at.button[0].click().run()
        assert not at.exception
        result = at.session_state["result"]
        assert result["ok"] is True, result.get("error")
        assert result["example_id"] == example["id"]
        # The detectors reproduce the gap type stored with the example.
        assert result["detected_gap_type"] == example["gap_type"]
        assert result["detected_language"] == "latin"
        detected_line = ("Detected: Latin, "
                         + GAP_DETECTED_TEXT[example["gap_type"]])
        assert detected_line in "\n".join(m.value for m in at.markdown)
        captions = [caption.value for caption in at.caption]
        assert "Original text: " + example["original_text"] in captions
        assert len(at.subheader) == 7

    # Typed text (even with a gap) must never show the example's original line.
    typed = examples[0]["damaged_text"]
    at.text_area[0].set_value(typed + " ").run()
    at.selectbox(key="example_choice").select(labels[1]).run()
    at.text_area[0].set_value(typed).run()
    at.button[0].click().run()
    assert not at.exception
    result = at.session_state["result"]
    assert result["ok"] is True, result.get("error")
    assert result["detected_gap_type"] == examples[0]["gap_type"]
    assert "example_original_text" not in result
    assert not any(caption.value.startswith("Original text:")
                   for caption in at.caption)
