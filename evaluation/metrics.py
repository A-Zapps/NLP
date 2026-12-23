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
