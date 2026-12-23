"""Layer 11: one-call inscription analysis pipeline.

`analyze(text, gap_type)` validates the input and returns a plain dict with
country, religion, restoration (top 3), province, date, parallels and
predicted_sentence.  It uses ONLY:
- the Layer 3 Aeneas wrappers (`backend.aeneas_api`: restore_fast,
  attribute_scores, find_parallels) plus their cached model bundle
  (`backend.model_loader.get_resources`), and
- the Layer 7 add-ons (`backend.addons`: predicted_sentence,
  province_to_country, religion).

Country, province, date and religion are explicitly marked approximate.
Parallels come from the training pool only (`include_test=False`).
Input errors and model errors are returned as `{"ok": False, "error": ...}`
with every required key present, so callers (and the Streamlit UI) never
crash.  `language="sanskrit"` (or `analyze_sanskrit`) runs the optional
Layer 9 own character n-gram model and labels it "own model, NOT Aeneas".
"""

from functools import lru_cache
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np

from backend import addons

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAP_TYPES = ("known", "unknown", "none", "auto")
REQUIRED_KEYS = ("country", "religion", "restoration", "province", "date",
                 "parallels", "predicted_sentence")
LATIN_ALLOWED = set("abcdefghiklmnopqrstuvxyz .0?#")
SANSKRIT_ALLOWED_PUNCTUATION = set(" .-'’:;|/()[]{}+·?#")
MIN_LATIN_LEN = 25
MAX_LATIN_LEN = 767  # Aeneas accepts len < 768
# Same 160 bin centres as Layer 6 / official eval_util.predicted_dates:
# -795, -785, ..., 795 (last bin is the unknown/out-of-range bin).
YEAR_BIN_CENTRES = np.arange(-795.0, 805.0, 10.0)
assert len(YEAR_BIN_CENTRES) == 160


def _base_result(**overrides):
    result = {
        "ok": False, "error": None, "language": "latin",
        "country": None, "religion": None, "restoration": [],
        "province": None, "date": None, "parallels": [],
        "predicted_sentence": None,
    }
    result.update(overrides)
    return result


def _error(message, **overrides):
    return _base_result(ok=False, error=message, **overrides)


def _strip_accents(text):
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _check_gap_type(gap_type, text, markers_allowed):
    """Validate gap_type against the markers actually present in `text`."""
    if not isinstance(gap_type, str) or gap_type.lower() not in GAP_TYPES:
        raise ValueError(
            f"Invalid gap_type {gap_type!r}; expected one of "
            "'known', 'unknown', 'none' or 'auto'.")
    requested = gap_type.lower()
    has_known = "?" in text
    has_unknown = "#" in text
    if markers_allowed and has_known and has_unknown:
        raise ValueError(
            "Text contains both '?' and '#'; use only one gap type.")
    if requested == "auto":
        return "known" if has_known else "unknown" if has_unknown else "none"
    if requested == "known" and not has_known:
        raise ValueError(
            "gap_type='known' requires at least one '?' gap marker.")
    if requested == "unknown" and not has_unknown:
        raise ValueError(
            "gap_type='unknown' requires at least one '#' gap marker.")
    if requested == "none" and (has_known or has_unknown):
        raise ValueError(
            "gap_type='none' cannot be used when '?' or '#' is present.")
    if requested == "known" and has_unknown:
        raise ValueError("gap_type='known' cannot be used with '#'.")
    if requested == "unknown" and has_known:
        raise ValueError("gap_type='unknown' cannot be used with '?'.")
    return requested


def validate_latin_input(text, gap_type):
    """Return (cleaned_text, resolved_gap_type) or raise ValueError."""
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    if not text.strip():
        raise ValueError("Text must not be empty.")
    cleaned = _strip_accents(text.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    bad = sorted(set(cleaned) - LATIN_ALLOWED)
    if bad:
        shown = ", ".join(repr(ch) for ch in bad[:10])
        raise ValueError(
            f"Invalid or unsupported character(s): {shown}. Allowed gap "
            "markers are '?' (known length) and '#' (unknown length); "
            "other punctuation is not supported.")
    resolved = _check_gap_type(gap_type, cleaned, markers_allowed=True)
    if not (MIN_LATIN_LEN <= len(cleaned) < 768):
        raise ValueError(
            "Text length after cleaning must be between "
            f"{MIN_LATIN_LEN} and {MAX_LATIN_LEN} characters for Aeneas "
            f"(got {len(cleaned)}).")
    return cleaned, resolved


def _format_year(year):
    rounded = int(round(year))
    if rounded < 0:
        return f"{abs(rounded)} BCE"
    return f"{rounded} CE"


def _date_from_scores(year_scores):
    probs = np.asarray(year_scores, dtype=np.float64)
    expected = float(np.dot(probs, YEAR_BIN_CENTRES))
    mode_index = int(np.argmax(probs))
    mode = float(YEAR_BIN_CENTRES[mode_index])
    return {
        "predicted_year": round(expected, 2),
        "mode_year": round(mode, 2),
        "label": f"approx. {_format_year(expected)}",
        "mode_label": _format_year(mode),
        "mode_index": mode_index,
        "approximate": True,
        "method": "expected value / argmax of Aeneas's 160-bin date softmax",
        "caveat": addons.CAVEAT,
    }


def _parallel_rows(parallels_raw, region_names):
    rows = []
    for index, record_id in enumerate(parallels_raw["ids"]):
        loc_id = parallels_raw["location_ids"][index]
        rows.append({
            "rank": index + 1,
            "id": record_id,
            "score": round(float(parallels_raw["score"][index]), 6),
            "province": region_names[loc_id] if loc_id is not None else None,
            "date_min": parallels_raw["date_min"][index],
            "date_max": parallels_raw["date_max"][index],
            "text": parallels_raw["text"][index],
            "partner_link": parallels_raw["partner_link"][index],
        })
    return rows


def analyze(text, gap_type, beam_width=3, max_restoration_len=20,
            top_k_parallels=5, language="latin"):
    """Analyze one Latin inscription; see module docstring for output keys."""
    started = time.perf_counter()
    if not isinstance(language, str) or language.lower() not in ("latin",
                                                                 "sanskrit"):
        return _error("Invalid language; expected 'latin' or 'sanskrit'.")
    if language.lower() == "sanskrit":
        return analyze_sanskrit(text, gap_type, max_gap_len=max_restoration_len)
    try:
        cleaned, resolved = validate_latin_input(text, gap_type)
    except ValueError as exc:
        return _error(str(exc), language="latin")

    # Imported late so input validation and pure helpers stay importable
    # without starting JAX.
    from backend.aeneas_api import (attribute_scores, find_parallels,
                                    restore_fast)
    from backend.model_loader import get_resources

    try:
        resources = get_resources()
        region_names = resources.region_map["names"]
        if resolved == "none":
            restoration = []
            restored_text = cleaned
        else:
            restore_result = restore_fast(
                cleaned, beam_width=beam_width,
                max_restoration_len=max_restoration_len)
            restoration = [
                {"rank": rank, "text": pred["text"],
                 "score": round(float(pred["score"]), 6)}
                for rank, pred in enumerate(
                    restore_result.get("predictions", [])[:3], start=1)
            ]
            restored_text = (restore_result.get("top_prediction")
                             or (restoration[0]["text"] if restoration
                                 else cleaned))

        attribution = attribute_scores(restored_text)
        locations = attribution["locations"]  # sorted best first
        province = region_names[locations[0]["location_id"]]
        province_details = {
            "top1_probability": round(float(locations[0]["score"]), 6),
            "top5": [
                {"province": region_names[item["location_id"]],
                 "score": round(float(item["score"]), 6)}
                for item in locations[:5]
            ],
            "approximate": True,
            "caveat": addons.CAVEAT,
        }
        country = addons.province_to_country(province)
        religion = addons.religion(restored_text)
        date = _date_from_scores(attribution["year_scores"])
        parallels_raw = find_parallels(
            restored_text, top_k=top_k_parallels, include_test=False)
        parallels = _parallel_rows(parallels_raw, region_names)
        predicted = addons.predicted_sentence(cleaned, restored_text)
    except Exception as exc:  # model or unexpected error: never crash callers
        return _error(f"Analysis failed: {type(exc).__name__}: {exc}",
                      language="latin")

    return {
        "ok": True, "error": None, "language": "latin",
        "model": "Aeneas (backend.aeneas_api wrappers, Layer 3)",
        "input_text": text, "cleaned_text": cleaned,
        "gap_type": resolved, "restored_text": restored_text,
        "country": country, "religion": religion,
        "restoration": restoration,
        "province": province, "province_details": province_details,
        "date": date, "parallels": parallels,
        "parallels_source": (
            "training pool only (retrieval['emb_k']; include_test=False)"),
        "predicted_sentence": predicted,
        "beam_width": beam_width,
        "max_restoration_len": max_restoration_len,
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "caveats": {
            "country": addons.CAVEAT, "religion": addons.CAVEAT,
            "province": addons.CAVEAT, "date": addons.CAVEAT,
        },
    }


# ---- optional Sanskrit mode: own character n-gram, NOT Aeneas -----------
@lru_cache(maxsize=1)
def _load_sanskrit_model():
    from sanskrit.ngram_lm import FastCharNgramLM

    config_path = PROJECT_ROOT / "results" / "sanskrit_restoration_config.json"
    config = (json.loads(config_path.read_text(encoding="utf-8"))
              if config_path.exists() else {})
    cache = PROJECT_ROOT / "results" / "cache" / "sanskrit_char_ngram.pkl"
    if not cache.exists():
        raise FileNotFoundError(
            "Sanskrit n-gram cache missing; run `python sanskrit/train_ngram.py`.")
    active_order = int(config.get("selected_order", 6))
    lm = FastCharNgramLM.load(
        cache, active_order=active_order,
        add_k=float(config.get("add_k", 0.1)),
        lam=float(config.get("lam", 0.7)))
    return lm, active_order, int(config.get("max_gap_len", 20))


def _sanskrit_char_allowed(char):
    if char.isalnum() or char.isspace():
        return True
    if unicodedata.category(char).startswith("M"):  # combining vowel marks
        return True
    return char in SANSKRIT_ALLOWED_PUNCTUATION


def validate_sanskrit_input(text, gap_type):
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    if not text.strip():
        raise ValueError("Text must not be empty.")
    cleaned = re.sub(r"\s+", " ", text.strip())
    bad = sorted(ch for ch in set(cleaned) if not _sanskrit_char_allowed(ch))
    if bad:
        shown = ", ".join(repr(ch) for ch in bad[:10])
        raise ValueError(
            f"Invalid or unsupported character(s): {shown}. Allowed gap "
            "markers are '?' (known length) and '#' (unknown length); "
            "hyphen '-' is kept as a legitimate compound separator.")
    resolved = _check_gap_type(gap_type, cleaned, markers_allowed=True)
    known_runs = len(re.findall(r"\?+", cleaned))
    unknown_count = cleaned.count("#")
    if resolved == "known" and known_runs != 1:
        raise ValueError(
            "Sanskrit mode restores a single gap only; found "
            f"{known_runs} separate '?' runs.")
    if resolved == "unknown" and unknown_count != 1:
        raise ValueError(
            "Sanskrit mode restores a single gap only; found "
            f"{unknown_count} '#' markers.")
    return cleaned, resolved


def analyze_sanskrit(text, gap_type, max_gap_len=None):
    """Optional Sanskrit mode: own char n-gram, labelled NOT Aeneas."""
    started = time.perf_counter()
    try:
        cleaned, resolved = validate_sanskrit_input(text, gap_type)
    except ValueError as exc:
        return _error(str(exc), language="sanskrit")
    try:
        from sanskrit.ngram_lm import SANSKRIT_MODEL_LABEL

        lm, active_order, config_max = _load_sanskrit_model()
        limit = max_gap_len if max_gap_len is not None else config_max
        if resolved == "none":
            restoration = []
            restored_text = cleaned
        else:
            restored_text = lm.restore(cleaned, resolved,
                                       max_gap_len=limit,
                                       order=active_order)
            restoration = [{"rank": 1, "text": restored_text, "score": None}]
        predicted = addons.predicted_sentence(cleaned, restored_text)
    except Exception as exc:
        return _error(f"Analysis failed: {type(exc).__name__}: {exc}",
                      language="sanskrit")
    return {
        "ok": True, "error": None, "language": "sanskrit",
        "model": SANSKRIT_MODEL_LABEL, "own_model": True, "is_aeneas": False,
        "input_text": text, "cleaned_text": cleaned, "gap_type": resolved,
        "restored_text": restored_text, "restoration": restoration,
        "country": None, "religion": None, "province": None, "date": None,
        "parallels": [],
        "attribution_note": (
            "Country, religion, province, date and parallels are not "
            "available in Sanskrit mode; this is a restoration-only baseline."),
        "predicted_sentence": predicted,
        "runtime_seconds": round(time.perf_counter() - started, 2),
    }
