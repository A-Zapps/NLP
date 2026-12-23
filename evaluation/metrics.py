"""Restoration metrics: hand-written Levenshtein, CER, exact match, top-k.

All functions are pure Python and have no dependencies, so they are easy to
unit-test and reuse for Latin and Sanskrit (Layer 9).
"""


def levenshtein_distance(a: str, b: str) -> int:
    """Minimum number of single-character insertions, deletions or
    substitutions needed to turn string `a` into string `b`.

    Classic dynamic programming over a table, but only two rows are kept in
    memory at a time, so space is O(len(b)) instead of O(len(a) * len(b)).

    dp[j] is the edit distance between a[:i] (the prefix processed so far)
    and b[:j].
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # A common prefix/suffix never needs editing, so trimming them is exact
    # and makes the typical "same text, small local difference" case fast.
    prefix = 0
    limit = min(len(a), len(b))
    while prefix < limit and a[prefix] == b[prefix]:
        prefix += 1
    if prefix:
        a, b = a[prefix:], b[prefix:]
    suffix = 0
    limit = min(len(a), len(b))
    while suffix < limit and a[-1 - suffix] == b[-1 - suffix]:
        suffix += 1
    if suffix:
        a, b = a[:-suffix], b[:-suffix]
    if not a:
        return len(b)
    if not b:
        return len(a)

    # Symmetric: iterate over the longer string so the kept row is shorter.
    if len(b) > len(a):
        a, b = b, a

    previous = list(range(len(b) + 1))  # row i = 0: cost of inserting b[:j]
    for i, char_a in enumerate(a, start=1):
        current = [i] + [0] * len(b)  # column 0: cost of deleting a[:i]
        for j, char_b in enumerate(b, start=1):
            deletion = previous[j] + 1  # drop char_a
            insertion = current[j - 1] + 1  # add char_b
            substitution = previous[j - 1] + (char_a != char_b)
            current[j] = min(deletion, insertion, substitution)
        previous = current
    return previous[len(b)]


def character_error_rate(truth: str, prediction: str) -> float:
    """CER = edit_distance(truth, prediction) / len(truth).

    This is the standard character-level counterpart of word error rate.
    0.0 means a perfect restoration; 1.0 means as many edits as truth chars.
    Values above 1.0 are possible for long wrong insertions.
    """
    if len(truth) == 0:
        raise ValueError("truth must be non-empty")
    return levenshtein_distance(truth, prediction) / len(truth)


def exact_match(truth: str, prediction: str) -> bool:
    """True when the restored text equals the ground truth exactly."""
    return truth == prediction


def top_k_match(predictions: list[str], truth: str, k: int) -> bool:
    """True if an exact match for `truth` is among the first `k` ranked
    candidate strings (the order produced by the model's beam search)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return any(pred == truth for pred in predictions[:k])


def split_damaged_text(damaged_text: str, gap_type: str) -> tuple[str, str, str]:
    """Split `damaged_text` into (prefix, marker, suffix) around its single gap.

    For `known` gaps, the marker is a single contiguous run of `?`.
    For `unknown` gaps, the marker is a single `#`.
    """
    if gap_type == "known":
        start = damaged_text.find("?")
        if start == -1:
            raise ValueError("known gap_type requires '?' marker in damaged_text")
        end = start
        while end < len(damaged_text) and damaged_text[end] == "?":
            end += 1
        if "?" in damaged_text[end:]:
            raise ValueError("damaged_text contains more than one '?' gap run")
        if "#" in damaged_text:
            raise ValueError("known damaged_text unexpectedly contains '#'")
        return damaged_text[:start], damaged_text[start:end], damaged_text[end:]
    if gap_type == "unknown":
        start = damaged_text.find("#")
        if start == -1:
            raise ValueError("unknown gap_type requires '#' marker in damaged_text")
        if "#" in damaged_text[start + 1:]:
            raise ValueError("damaged_text contains more than one '#' marker")
        if "?" in damaged_text:
            raise ValueError("unknown damaged_text unexpectedly contains '?'")
        return damaged_text[:start], "#", damaged_text[start + 1:]
    raise ValueError(f"Unknown gap_type: {gap_type!r}")


def extract_gap_fill(damaged_text: str, prediction: str, gap_type: str) -> str:
    """Extract the predicted gap fill using prefix/suffix lengths from `damaged_text`.

    Because prediction = prefix + fill + suffix, this verifies that both the
    prefix and suffix from `damaged_text` are preserved verbatim in `prediction`
    and raises ValueError if either side is altered or shorter than expected.
    """
    prefix, _, suffix = split_damaged_text(damaged_text, gap_type)
    prefix_ok = prediction.startswith(prefix)
    suffix_ok = (len(suffix) == 0) or prediction.endswith(suffix)
    length_ok = len(prediction) >= len(prefix) + len(suffix)
    if not (prefix_ok and suffix_ok and length_ok):
        raise ValueError(
            "prefix/suffix not preserved in prediction "
            f"(prefix_ok={prefix_ok}, suffix_ok={suffix_ok}, length_ok={length_ok})"
        )
    end = len(prediction) - len(suffix) if suffix else len(prediction)
    return prediction[len(prefix):end]


def gap_span_cer(gap_truth: str, fill: str) -> float:
    """Gap-span CER = edit_distance(gap_truth, fill) / len(gap_truth)."""
    return character_error_rate(gap_truth, fill)
