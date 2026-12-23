"""Score a hand-labeled religion CSV after the user fills in hand_label.

Usage:
    python scripts/score_religion_validation.py --labels data/religion_validation_fresh_50.csv --tag fresh
Requires every hand_label to be one of the frozen rule labels; rules must not
be edited after labelling (see results/religion_rules_frozen.json).
"""

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.addons import UNIDENTIFIED, validate_religion  # noqa: E402

ALLOWED = {"Traditional Roman", "Christian", "Jewish", "Mithraic", "Isiac",
           UNIDENTIFIED}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=str(
        PROJECT_ROOT / "data" / "religion_validation_fresh_50.csv"))
    parser.add_argument("--tag", default="fresh")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    rows = list(csv.DictReader(open(labels_path, newline="", encoding="utf-8")))
    missing = [r["id"] for r in rows if not r["hand_label"].strip()]
    if missing:
        raise SystemExit(
            f"{len(missing)} rows still have a blank hand_label: {missing[:5]}")
    bad = [r["id"] for r in rows if r["hand_label"] not in ALLOWED]
    if bad:
        raise SystemExit(f"Invalid hand_label values in ids: {bad[:5]}")

    results, summary = validate_religion(
        labels_path,
        PROJECT_ROOT / "results" / f"religion_validation_{args.tag}.csv",
        PROJECT_ROOT / "results"
        / f"religion_validation_summary_{args.tag}.csv",
    )
    print(f"[scored] {len(results)} rows -> results/religion_validation_{args.tag}.csv")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
