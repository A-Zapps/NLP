"""Measure Aeneas beam-search cost on CPU for different gap sizes/widths.

Uses the same official functions as inference.restore() but skips the
saliency-map computation (not needed for CER evaluation).
"""

import json
import math
from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.model_loader import get_resources  # noqa: E402
from predictingthepast.eval import inference  # noqa: E402
from predictingthepast.util import eval as eval_util  # noqa: E402


def beam_predictions(text, beam_width, unk_max_len=20, temperature=1.0):
    res = get_resources()
    count_unk = text.count(inference.ALPHABET_MISSING_UNK_RESTORE)
    (_, _, text_padded, _, text_len, _, restore_mask_idx) = inference._prepare_text(
        text, res.alphabet
    )
    if count_unk:
        max_len = min(text_len[0] - count_unk + unk_max_len, inference.TEXT_LEN)
    else:
        max_len = text_len[0]
    beam_result = eval_util.beam_search_batch(
        res.forward,
        res.params,
        res.alphabet,
        text_padded,
        restore_mask_idx,
        max_len=max_len,
        beam_width=beam_width,
        temperature=temperature,
        sequential_decoding=False,
        a_penalty=1.0,
    )
    preds = [
        {
            "text": b.text_pred[1:].rstrip(res.alphabet.pad),
            "restored": [i - 1 for i in b.mask_idx],
            "score": math.exp(b.pred_logprob),
        }
        for b in beam_result
    ]
    return preds


def main():
    records = json.loads((PROJECT_ROOT / "data" / "led.json").read_text(encoding="utf-8"))
    # Pick a clean, medium-length held-out test text.
    candidates = [
        r
        for r in records
        if r["id"] % 10 == 3
        and 90 <= len(r["text"]) <= 130
        and "-" not in r["text"]
        and "_" not in r["text"]
        and "?" not in r["text"]
    ]
    rec = candidates[0]
    truth = rec["text"].lower()
    print(f"probe record id={rec['id']} len={len(truth)}: {truth}")

    rng = random.Random(42)
    cases = []
    for n in [1, 5, 20]:
        start = rng.randint(10, len(truth) - n - 10)
        gap = truth[start : start + n]
        cases.append((f"known n={n}", truth[:start] + "?" * n + truth[start + n :], gap))
        cases.append((f"unk n={n}", truth[:start] + "#" + truth[start + n :], gap))

    for beam_width in [1, 10, 100]:
        for label, damaged, gap in cases:
            if beam_width == 100 and label not in ("known n=1", "known n=5", "unk n=1"):
                continue
            t0 = time.perf_counter()
            preds = beam_predictions(damaged, beam_width=beam_width, unk_max_len=20)
            dt = time.perf_counter() - t0
            top = preds[0]
            # restore the gap region only (simple check: whether truth gap is in text)
            print(
                f"beam={beam_width:3d} {label:10s} time={dt:7.1f}s "
                f"n_preds={len(preds)} gap={gap!r} top_contains_gap={gap in top['text']} "
                f"top_score={top['score']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
