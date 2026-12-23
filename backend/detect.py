"""Automatic gap-type and language detection for the Streamlit Page 1.

All rules below come from inspecting the real code and training splits
(details and measured counts: docs/language_detection.md):

- Gap markers (backend/pipeline.py validators): both Latin and Sanskrit use
  '?' runs for a known-length gap and a single '#' for an unknown-length gap;
  mixing both, or using any other symbol, is rejected by the validators.
  We reuse `validate_latin_input` and `validate_sanskrit_input` directly
  instead of duplicating their character/gap rules.
- Latin-only characters (normalised Latin train split minus Sanskrit train
  split): q, z.
- Sanskrit transliteration characters (letters/marks in the Sanskrit train
  split that the Latin alphabet does not contain): the 22 characters below.
- Shared-only text (e.g. plain ASCII Latin without q/z) is classified by a
  character trigram Naive-Bayes-style log-likelihood ratio trained ONLY on
  the train splits (cache: results/cache/language_detector.pkl). Text that is
  too short, has too many unseen trigrams, or has a weak score stays
  "uncertain" - we never force a guess.
"""

import math
import pickle
import re
from functools import lru_cache
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline import (  # noqa: E402
    validate_latin_input,
    validate_sanskrit_input,
)

GAP_STATUSES = ("none", "known", "unknown", "invalid")
GAP_CANDIDATES = ("none", "known", "unknown")

# Measured in step 1 (see docs/language_detection.md).
SANSKRIT_SIGNAL_CHARS = frozenset("jñāīśū\u0325ḍḥḫḷḻṁṃṅṇṛṝṟṣṭẖ")
LATIN_SIGNAL_CHARS = frozenset("qz")

# Language classifier / uncertain guards.
MIN_DETECT_CHARS = 25          # non-space characters after removing ? and #
CLASSIFIER_MARGIN = 2.0        # |mean log-likelihood ratio| needed to decide
MIN_TRIGRAM_COVERAGE = 0.5     # share of trigrams seen in training data
ADD_ALPHA = 0.5
NGRAM_N = 3
CLASSIFIER_PATH = PROJECT_ROOT / "results" / "cache" / "language_detector.pkl"


# ---------------------------------------------------------------------------
# Gap type
# ---------------------------------------------------------------------------
def _try_validator(validator, text, gap_type):
    try:
        validator(text, gap_type)
        return True, ""
    except ValueError as exc:
        return False, str(exc)


def detect_gap_type_detail(text):
    """Return (status, message): status is none/known/unknown/invalid.

    Reuses the real pipeline validators: a gap type is accepted only if at
    least one of the Latin/Sanskrit validators accepts the text with it.
    `message` explains an invalid result and is empty otherwise.
    """
    accepted = set()
    errors = []
    for validator in (validate_latin_input, validate_sanskrit_input):
        for candidate in GAP_CANDIDATES:
            ok, message = _try_validator(validator, text, candidate)
            if ok:
                accepted.add(candidate)
            else:
                errors.append(message)

    if len(accepted) == 1:
        return next(iter(accepted)), ""
    if len(accepted) > 1:  # defensive: never guess between gap types
        return "invalid", (
            "Gap markers are ambiguous for this text; use only '?' (known "
            "length) or '#' (unknown length), not both.")

    # Nothing accepted: prefer a text-level explanation over marker-mismatch
    # messages such as "gap_type='none' cannot be used when '?' is present".
    text_errors = [m for m in errors if not m.startswith("gap_type=")]
    message = text_errors[0] if text_errors else (
        errors[0] if errors else "Invalid input.")
    if isinstance(text, str) and "?" in text and "#" in text:
        message = "Text contains both '?' and '#'; use only one gap type."
    return "invalid", message


def detect_gap_type(text):
    """Return 'none' | 'known' | 'unknown' | 'invalid' for `text`."""
    return detect_gap_type_detail(text)[0]


# ---------------------------------------------------------------------------
# Language
# ---------------------------------------------------------------------------
def clean_for_classifier(text):
    """Lowercase, map gap markers to spaces and collapse whitespace."""
    lowered = text.lower().replace("?", " ").replace("#", " ")
    return re.sub(r"\s+", " ", lowered).strip()


def char_trigrams(cleaned):
    """Character trigrams of a cleaned text (padded with one space each side)."""
    padded = " " + cleaned + " "
    return [padded[i:i + NGRAM_N] for i in range(max(0, len(padded) - NGRAM_N + 1))]


@lru_cache(maxsize=1)
def _load_classifier():
    if not CLASSIFIER_PATH.exists():
        return None
    with open(CLASSIFIER_PATH, "rb") as handle:
        return pickle.load(handle)


def _signals(cleaned):
    sanskrit = sorted({ch for ch in cleaned if ch in SANSKRIT_SIGNAL_CHARS})
    latin = sorted({ch for ch in cleaned if ch in LATIN_SIGNAL_CHARS})
    return sanskrit, latin


def _classifier_guess(cleaned):
    """Return (label, confidence, reason) from the trained trigram model."""
    model = _load_classifier()
    if model is None:
        return ("uncertain", 0.0,
                "No language-specific characters and the n-gram classifier "
                "cache is missing.")
    grams = char_trigrams(cleaned)
    latin_counts = model["latin_counts"]
    sanskrit_counts = model["sanskrit_counts"]
    known = sum(1 for g in grams if g in latin_counts or g in sanskrit_counts)
    coverage = known / len(grams) if grams else 0.0
    if coverage < MIN_TRIGRAM_COVERAGE:
        return ("uncertain", 0.0,
                f"Too many unseen character trigrams (coverage {coverage:.2f}); "
                "cannot identify the language reliably.")

    alpha = model["add_alpha"]
    vocab = model["vocab_size"]
    denom_latin = model["latin_total"] + alpha * vocab
    denom_sanskrit = model["sanskrit_total"] + alpha * vocab
    log_ratio = 0.0
    for gram in grams:
        p_latin = (latin_counts.get(gram, 0) + alpha) / denom_latin
        p_sanskrit = (sanskrit_counts.get(gram, 0) + alpha) / denom_sanskrit
        log_ratio += math.log(p_latin / p_sanskrit)
    score = log_ratio / len(grams)  # mean log-likelihood ratio per trigram
    bounded = max(-60.0, min(60.0, score))
    p_latin = 1.0 / (1.0 + math.exp(-bounded))
    detail = (f"n-gram score {score:+.2f} (threshold +/-"
              f"{CLASSIFIER_MARGIN:.1f})")
    if score >= CLASSIFIER_MARGIN:
        return "latin", round(p_latin, 3), "No language-specific characters; " + detail
    if score <= -CLASSIFIER_MARGIN:
        return "sanskrit", round(1.0 - p_latin, 3), "No language-specific characters; " + detail
    return ("uncertain", round(max(p_latin, 1.0 - p_latin), 3),
            "No language-specific characters and weak n-gram evidence; " + detail)


def detect_language(text, use_classifier=True):
    """Return (label, confidence, reason) with label latin/sanskrit/uncertain.

    `use_classifier=False` gives the character-rule-only baseline used by the
    evaluation report; the app always uses the default.
    """
    if not isinstance(text, str) or not text.strip():
        return "uncertain", 0.0, "Text is empty."
    cleaned = clean_for_classifier(text)
    non_space = len(cleaned.replace(" ", ""))
    if non_space < MIN_DETECT_CHARS:
        return ("uncertain", 0.0,
                f"Too short to identify the language reliably ({non_space} "
                f"non-space characters; need at least {MIN_DETECT_CHARS}).")

    sanskrit, latin = _signals(cleaned)
    if sanskrit and latin:
        return ("uncertain", 0.0,
                "Contains both Latin-only (q/z) and Sanskrit-only characters; "
                "choose the language manually.")
    if sanskrit:
        confidence = round(min(0.99, 0.85 + 0.02 * len(sanskrit)), 3)
        return ("sanskrit", confidence,
                "Sanskrit transliteration character(s): " + " ".join(sanskrit))
    if latin:
        return ("latin", 0.95,
                "Latin-only character(s) from the training alphabet: "
                + " ".join(latin))
    if not use_classifier:
        return ("uncertain", 0.0,
                "No language-specific characters (shared characters only).")
    return _classifier_guess(cleaned)
