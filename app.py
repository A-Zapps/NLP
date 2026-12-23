"""Layer 12: Streamlit app with three pages.

Pages (sidebar):
1. "Restore & Analyze" - Latin inscription analysis with Aeneas via
   backend.pipeline, or optional Sanskrit restoration (own model, NOT Aeneas).
2. "Experiments" - charts and tables read from results/*.csv only, with the
   Layer 10 limitation notes.
3. "About" - method, limitations, dataset licenses, citations.

The Aeneas bundle is loaded through `@st.cache_resource` so it is loaded once
per server process no matter how many analyses are run.

Run locally: `streamlit run app.py`
"""

from functools import lru_cache
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import addons, pipeline  # noqa: E402
from backend.detect import detect_gap_type_detail, detect_language  # noqa: E402
import ui_about  # noqa: E402
import ui_experiments  # noqa: E402

PAGES = ["Restore & Analyze", "Experiments", "About"]
DEFAULT_TEXT = (
    "dis manibus sacrum h?? monumentum fecit filius carissimus "
    "patri bene merenti"
)
LANGUAGE_OPTIONS = {
    "Latin (Aeneas)": "latin",
    "Sanskrit (own model, NOT Aeneas)": "sanskrit",
}
GAP_DETECTED_LABELS = {
    "none": "no gap",
    "known": "known-length gap",
    "unknown": "unknown-length gap",
    "invalid": "invalid gap markers",
}
LANG_DETECTED_LABELS = {
    "latin": "Latin",
    "sanskrit": "Sanskrit",
    "uncertain": "uncertain language",
}
NO_EXAMPLE = "None (type your own text)"
DEMO_EXAMPLES_PATH = PROJECT_ROOT / "data" / "demo_examples.json"


@lru_cache(maxsize=1)
def demo_examples():
    """Load the 5 held-out examples built by scripts/build_demo_examples.py."""
    if not DEMO_EXAMPLES_PATH.exists():
        return ()
    return tuple(json.loads(DEMO_EXAMPLES_PATH.read_text(encoding="utf-8")))


def _example_label(index, example):
    """Dropdown label; the id and gap type make each option self-describing."""
    gap = {
        "known": f"known gap ({example.get('gap_size')} '?' chars)",
        "unknown": "unknown gap ('#')",
        "none": "no gap",
    }.get(example["gap_type"], example["gap_type"])
    return f"Example {index}: id {example['id']} ({gap})"


def _example_from_label(label):
    for index, example in enumerate(demo_examples(), start=1):
        if _example_label(index, example) == label:
            return example
    return None


def _active_example():
    """Return the loaded example, or None if the current text was typed by hand."""
    active_id = st.session_state.get("active_example_id")
    for example in demo_examples():
        if example["id"] == active_id:
            return example
    return None


def _on_example_change():
    """Fill the text box only; gap type/language are detected on Analyze."""
    st.session_state["result"] = None  # never show a stale result
    example = _example_from_label(st.session_state.get("example_choice"))
    st.session_state["active_example_id"] = None if example is None else example["id"]
    if example is not None:
        st.session_state["input_text"] = example["damaged_text"]


def _on_user_edit():
    """Manual edits mean the text is no longer the untouched example."""
    st.session_state["active_example_id"] = None
    if st.session_state.get("example_choice") != NO_EXAMPLE:
        st.session_state["example_choice"] = NO_EXAMPLE


@st.cache_resource(show_spinner=False)
def load_aeneas_bundle():
    """Load the Aeneas checkpoint, dataset and embeddings once per process."""
    from backend.model_loader import get_resources
    return get_resources()


def _error_result(message, language):
    result = {key: None for key in pipeline.REQUIRED_KEYS}
    result.update({"ok": False, "error": message, "language": language,
                   "restoration": [], "parallels": []})
    return result


def _detected_line(result):
    language = result.get("detected_language")
    gap_type = result.get("detected_gap_type")
    if language is None or gap_type is None:
        return ""
    language_label = LANG_DETECTED_LABELS.get(language, str(language))
    gap_label = GAP_DETECTED_LABELS.get(gap_type, str(gap_type))
    return f"Detected: {language_label}, {gap_label}"


def _blocked_result(kind, message, language, gap_type, reason, confidence=0.0):
    result = _error_result(message, language)
    result.update({
        "blocked": kind,
        "detected_language": language,
        "detected_gap_type": gap_type,
        "detection_reason": reason,
        "detection_confidence": confidence,
    })
    return result


def _analyze_with_ui(text, gap_type, language):
    spinner_text = (
        "Loading the Aeneas model (first run only) and analysing the "
        "inscription..." if language == "latin" else
        "Restoring with the Sanskrit character n-gram model "
        "(own model, NOT Aeneas)...")
    with st.spinner(spinner_text):
        try:
            if language == "latin":
                load_aeneas_bundle()
            return pipeline.analyze(text, gap_type, language=language)
        except Exception as exc:  # pipeline never raises; this is a safety net
            return _error_result(
                f"Unexpected error: {type(exc).__name__}: {exc}", language)


def _render_restoration(result, language):
    restorations = result.get("restoration") or []
    if language == "sanskrit":
        st.caption("Model: " + str(result.get(
            "model", "sanskrit_char_ngram (own model, NOT Aeneas)")))
    else:
        st.caption(
            f"Model: {result.get('model', 'Aeneas')} (beam_width="
            f"{result.get('beam_width')}; max_restoration_len="
            f"{result.get('max_restoration_len')})")
    if not restorations:
        st.info("No gap marker was given, so no restoration was run.")
        return
    for item in restorations:
        score = item.get("score")
        score_text = "score n/a" if score is None else f"score {float(score):.4f}"
        st.markdown(
            f"**{item.get('rank', '?')}.** `{item.get('text', '')}` - "
            f"{score_text}")


def _on_manual_language():
    """Continue with the user's chosen language after an uncertain detection."""
    choice = st.session_state.get("manual_language")
    language = LANGUAGE_OPTIONS.get(choice)
    previous = st.session_state.get("result") or {}
    text = st.session_state.get("input_text", "")
    gap_type, _ = detect_gap_type_detail(text)
    if language is None or gap_type == "invalid":
        return
    result = _run_analysis(text, gap_type, language)
    result["detected_language"] = previous.get("detected_language", "uncertain")
    result["detected_gap_type"] = gap_type
    result["detection_reason"] = previous.get("detection_reason", "")
    result["manual_language"] = language
    st.session_state["result"] = result


def _run_analysis(text, gap_type, language):
    try:
        result = _analyze_with_ui(text, gap_type, language)
    except Exception as exc:
        result = _error_result(
            f"Unexpected error: {type(exc).__name__}: {exc}", language)
    # Show the true text only for an untouched loaded example.
    example = _active_example()
    if (example is not None and language == "latin"
            and text == example["damaged_text"]
            and gap_type == example["gap_type"]):
        result = dict(result)
        result["example_id"] = example["id"]
        result["example_original_text"] = example["original_text"]
    return result


def _render_result(result):
    if not result:
        return
    detected = _detected_line(result)
    if detected:
        st.markdown(f"**{detected}**")
    blocked = result.get("blocked")
    if blocked == "invalid_gap":
        st.error("Could not analyze the inscription: "
                 + str(result.get("error") or "invalid gap markers"))
        st.info("Use only '?' (known-length gap) or '#' (unknown-length gap), "
                "not both, and check the text for unsupported characters.")
        return
    if blocked == "uncertain_language":
        st.info("Language could not be detected reliably, so the model was "
                "not run. " + str(result.get("error") or ""))
        st.selectbox(
            "Choose the language", list(LANGUAGE_OPTIONS.keys()),
            index=None, placeholder="Choose Latin or Sanskrit",
            key="manual_language", on_change=_on_manual_language)
        return
    language = result.get("language", "latin")
    if not result.get("ok"):
        st.error("Could not analyze the inscription: "
                 + str(result.get("error") or "unknown error"))
        st.info(
            "Check that the text is non-empty and uses only supported "
            "characters for the detected language (Latin needs at least 25 "
            "characters).")
        return
    if language == "sanskrit":
        st.warning(
            "**Sanskrit (own model, NOT Aeneas)** - Sanskrit mode uses our "
            "own character n-gram model, NOT Aeneas. Country, religion, "
            "province, date and parallels are not available in this mode.")
    else:
        st.caption(f"Model: {result.get('model')} | runtime "
                   f"{result.get('runtime_seconds')} s")

    # Shown only when the result was produced from a loaded example.
    if result.get("example_original_text"):
        st.caption("Original text: " + str(result["example_original_text"]))

    st.subheader("Country (approximate)")
    country = result.get("country")
    if country:
        st.markdown(
            f"**{country['modern_country']}** (predicted province: "
            f"{country['province']}, lookup status: {country['status']})")
        note = " ".join(part for part in [country.get("message"),
                                          country.get("notes")] if part)
        st.caption("Approximate - " + note)
    else:
        st.write("Not available in this mode.")

    st.subheader("Religion (approximate)")
    religion = result.get("religion")
    if religion:
        st.markdown(f"**{religion['religion']}**")
        keywords = religion.get("matched_keywords") or []
        if keywords:
            st.caption("Approximate keyword rules; matched: "
                       + ", ".join(keywords))
        else:
            st.caption("Approximate keyword rules; no keyword matched.")
        st.caption(str(religion.get("caveat", "")))
    else:
        st.write("Not available in this mode.")

    st.subheader("Restoration (top 3)")
    _render_restoration(result, language)

    st.subheader("Province (approximate)")
    province = result.get("province")
    if province:
        details = result.get("province_details") or {}
        st.markdown(
            f"**{province}** (top-1 probability "
            f"{float(details.get('top1_probability', 0.0)):.4f})")
        top5 = details.get("top5") or []
        if top5:
            st.dataframe(pd.DataFrame(top5).round(4), hide_index=True)
        st.caption("Approximate - " + str(addons.CAVEAT))
    else:
        st.write("Not available in this mode.")

    st.subheader("Date (approximate)")
    date = result.get("date")
    if date:
        st.markdown(
            f"**{date['label']}** (expected year {date['predicted_year']}, "
            f"mode {date['mode_label']})")
        st.caption(f"Approximate - {date.get('method')}. "
                   f"{date.get('caveat', '')}")
    else:
        st.write("Not available in this mode.")

    st.subheader("Parallels (training pool)")
    parallels = result.get("parallels") or []
    if parallels:
        frame = pd.DataFrame(parallels)
        columns = [col for col in
                   ["rank", "id", "score", "province", "date_min",
                    "date_max", "text", "partner_link"]
                   if col in frame.columns]
        st.dataframe(frame[columns], hide_index=True)
        st.caption("Source: " + str(result.get(
            "parallels_source", "training pool only")))
    elif language == "sanskrit":
        st.write("Not available in this mode.")
    else:
        st.info("No parallels returned.")

    st.subheader("Predicted sentence")
    sentence = result.get("predicted_sentence")
    if sentence:
        st.code(sentence, language=None)
        st.caption("Approximate restored text; square brackets mark "
                   "reconstructed spans.")
    else:
        st.write("Not available.")


def render_analyze():
    st.title("Restore & Analyze")
    st.caption(
        "Latin inscriptions use DeepMind Aeneas; country, religion, province "
        "and date are approximate. Sanskrit mode uses our own character "
        "n-gram model, NOT Aeneas.")
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = DEFAULT_TEXT
    if "active_example_id" not in st.session_state:
        st.session_state["active_example_id"] = None

    # Real held-out inscriptions with a pre-made gap (data/demo_examples.json).
    options = [NO_EXAMPLE] + [
        _example_label(index, example)
        for index, example in enumerate(demo_examples(), start=1)
    ]
    st.selectbox(
        "Load an example", options, key="example_choice",
        on_change=_on_example_change,
        help="Fills the text box from a real held-out inscription. Gap type "
             "and language are detected automatically when you press Analyze.")
    st.text_area(
        "Inscription text", height=140, key="input_text",
        on_change=_on_user_edit,
        help="Latin: letters, spaces, '.', digit 0 and gap markers '?' "
             "(known-length gap, one per missing character) or '#' "
             "(unknown-length gap); 25-767 characters after cleaning. "
             "Sanskrit: Unicode text plus '-' and a single '?' run or '#'. "
             "The gap type and language are detected automatically.")
    if st.button("Analyze", type="primary", key="analyze_button"):
        text = st.session_state["input_text"]
        gap_type, gap_message = detect_gap_type_detail(text)
        language, confidence, reason = detect_language(text)
        st.session_state.pop("manual_language", None)
        if gap_type == "invalid":
            result = _blocked_result(
                "invalid_gap", gap_message, language, gap_type, reason,
                confidence)
        elif language == "uncertain":
            result = _blocked_result(
                "uncertain_language", reason, language, gap_type, reason,
                confidence)
        else:
            result = _run_analysis(text, gap_type, language)
            result.update({
                "detected_language": language,
                "detected_gap_type": gap_type,
                "detection_reason": reason,
                "detection_confidence": confidence,
            })
        st.session_state["result"] = result
    result = st.session_state.get("result")
    if result is None:
        st.info("Enter an inscription with '?' or '#' gap markers, then press "
                "Analyze. The gap type and language are detected automatically.")
    else:
        try:
            _render_result(result)
        except Exception as exc:
            st.error(f"Could not display the result: "
                     f"{type(exc).__name__}: {exc}")


def main():
    st.set_page_config(page_title="Inscription Restoration & Attribution",
                       page_icon=":scroll:", layout="wide")
    page = st.sidebar.radio("Page", PAGES, index=0, key="page")
    st.sidebar.caption(
        "Results are approximate. See the About page for method, licenses, "
        "citations and limitations.")
    if page == "Restore & Analyze":
        render_analyze()
    elif page == "Experiments":
        try:
            ui_experiments.render()
        except Exception as exc:
            st.error(f"Could not load experiments: "
                     f"{type(exc).__name__}: {exc}")
    else:
        try:
            ui_about.render()
        except Exception as exc:
            st.error(f"Could not load the About page: "
                     f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
