"""Train the language trigram classifier on the TRAIN SPLITS only.

Latin: data/led.json records with id % 10 not in {3, 4} (144,265 texts),
normalised with evaluation.make_benchmark.normalise_text like the benchmark.
Sanskrit: data/sanskrit/sanskrit_corpus.jsonl rows with split == "train"
(416 texts). Validation and test splits are never read here.

Saves results/cache/language_detector.pkl for backend/detect.py.

Usage:
    python scripts/build_language_detector.py
"""

from collections import Counter
import json
from pathlib import Path
import pickle
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.detect import (  # noqa: E402
    ADD_ALPHA,
    CLASSIFIER_PATH,
    NGRAM_N,
    char_trigrams,
    clean_for_classifier,
)
from evaluation.make_benchmark import normalise_text  # noqa: E402


def count_trigrams(texts):
    counts = Counter()
    for text in texts:
        counts.update(char_trigrams(clean_for_classifier(text)))
    return counts


def main():
    records = json.loads(
        (PROJECT_ROOT / "data" / "led.json").read_text(encoding="utf-8"))
    latin_train = [
        normalise_text(record["text"]) for record in records
        if record["id"] % 10 not in (3, 4)
    ]
    corpus = [
        json.loads(line) for line in
        (PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl")
        .read_text(encoding="utf-8").splitlines()
    ]
    sanskrit_train = [row["text"] for row in corpus if row["split"] == "train"]

    latin_counts = count_trigrams(latin_train)
    sanskrit_counts = count_trigrams(sanskrit_train)
    vocab_size = len(set(latin_counts) | set(sanskrit_counts))
    model = {
        "latin_counts": dict(latin_counts),
        "sanskrit_counts": dict(sanskrit_counts),
        "latin_total": sum(latin_counts.values()),
        "sanskrit_total": sum(sanskrit_counts.values()),
        "vocab_size": vocab_size,
        "add_alpha": ADD_ALPHA,
        "ngram_n": NGRAM_N,
        "trained_on": {
            "latin": "led.json id % 10 not in {3, 4}: 144,265 texts",
            "sanskrit": "sanskrit_corpus.jsonl split == 'train': 416 texts",
        },
    }
    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASSIFIER_PATH, "wb") as handle:
        pickle.dump(model, handle)
    print(f"[saved] {CLASSIFIER_PATH}")
    print(f"  latin: {len(latin_train)} texts, {model['latin_total']} trigrams, "
          f"{len(latin_counts)} distinct")
    print(f"  sanskrit: {len(sanskrit_train)} texts, "
          f"{model['sanskrit_total']} trigrams, {len(sanskrit_counts)} distinct")
    print(f"  vocabulary: {vocab_size} trigrams")


if __name__ == "__main__":
    main()
