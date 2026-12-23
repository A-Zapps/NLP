"""Evaluate language detection on held-out benchmark texts of both languages.

Held-out damaged texts (damaged the same way as the Layer 4 / Layer 9
benchmarks):
- Latin: results/latin_benchmark_instances.csv (1,000 damaged texts from 100
  held-out ids with id % 10 == 3).
- Sanskrit: results/sanskrit_restoration.csv (250 damaged texts from 25
  usable held-out test texts).

Reports accuracy, uncertain share and confusion-matrix counts by text-length
bucket for the character-rule-only detector and the final detector (rule +
trigram classifier trained only on the train splits by
scripts/build_language_detector.py). Saves results/language_detection.csv.

Usage:
    python scripts/evaluate_language_detection.py
"""

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.detect import detect_language  # noqa: E402

OUTPUT_PATH = PROJECT_ROOT / "results" / "language_detection.csv"
LENGTH_BUCKETS = (
    (None, 100, "<100"),
    (100, 250, "100-249"),
    (250, 500, "250-499"),
    (500, 1000, "500-999"),
    (1000, None, ">=1000"),
)
FIELDS = [
    "method", "true_language", "length_bucket", "n",
    "pred_latin", "pred_sanskrit", "pred_uncertain", "correct",
    "accuracy", "decided_accuracy", "uncertain_share",
]


def bucket_of(length):
    for low, high, name in LENGTH_BUCKETS:
        if (low is None or length >= low) and (high is None or length < high):
            return name
    raise ValueError(f"length {length} outside all buckets")


def load_held_out():
    latin = list(csv.DictReader(
        (PROJECT_ROOT / "results" / "latin_benchmark_instances.csv")
        .open(encoding="utf-8")))
    assert latin and all(int(row["id"]) % 10 == 3 for row in latin)
    sanskrit = list(csv.DictReader(
        (PROJECT_ROOT / "results" / "sanskrit_restoration.csv")
        .open(encoding="utf-8")))
    corpus = [
        json.loads(line) for line in
        (PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl")
        .read_text(encoding="utf-8").splitlines()
    ]
    test_ids = {row["id"] for row in corpus if row["split"] == "test"}
    assert sanskrit and all(row["id"] in test_ids for row in sanskrit)
    return {
        "latin": [row["damaged_text"] for row in latin],
        "sanskrit": [row["damaged_text"] for row in sanskrit],
    }


def summarise(method, true_language, bucket, labels):
    n = len(labels)
    pred = {name: labels.count(name) for name in
            ("latin", "sanskrit", "uncertain")}
    correct = pred[true_language]
    decided = n - pred["uncertain"]
    return {
        "method": method,
        "true_language": true_language,
        "length_bucket": bucket,
        "n": n,
        "pred_latin": pred["latin"],
        "pred_sanskrit": pred["sanskrit"],
        "pred_uncertain": pred["uncertain"],
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else "",
        "decided_accuracy": round(correct / decided, 4) if decided else "",
        "uncertain_share": round(pred["uncertain"] / n, 4) if n else "",
    }


def main():
    texts = load_held_out()
    rows = []
    for method, use_classifier in (("rule_only", False), ("final", True)):
        for true_language, items in texts.items():
            labels = [detect_language(text, use_classifier=use_classifier)[0]
                      for text in items]
            buckets = [bucket_of(len(text)) for text in items]
            rows.append(summarise(method, true_language, "all", labels))
            for _, _, name in LENGTH_BUCKETS:
                subset = [label for label, bucket in zip(labels, buckets)
                          if bucket == name]
                if subset:
                    rows.append(summarise(
                        method, true_language, name, subset))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {OUTPUT_PATH}")
    for row in rows:
        if row["length_bucket"] == "all":
            print(
                f"{row['method']:>9} {row['true_language']:>9} n={row['n']:>4} "
                f"correct={row['correct']:>4} acc={row['accuracy']} "
                f"decided_acc={row['decided_accuracy']} "
                f"uncertain={row['uncertain_share']} "
                f"(L/S/U={row['pred_latin']}/{row['pred_sanskrit']}/"
                f"{row['pred_uncertain']})")


if __name__ == "__main__":
    main()
