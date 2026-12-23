"""Layer 7b item 1: freeze religion rules, report old validation honestly,
and prepare a fresh 50-inscription sheet for independent hand-labelling."""

import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend import addons  # noqa: E402
from evaluation.make_benchmark import normalise_text  # noqa: E402


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # ---- freeze the current rules (do not edit them after this point) ----
    canonical = json.dumps(
        [{"label": r["label"], "patterns": list(r["patterns"]),
          "rationale": r["rationale"]} for r in addons.RELIGION_RULES],
        sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    rules_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "rules_sha256": rules_sha256,
        "rules": json.loads(canonical),
        "note": ("Rules frozen for Layer 7b. Do not change them after the "
                 "fresh 50-inscription labels are collected; score the fresh "
                 "set with scripts/score_religion_validation.py."),
    }
    frozen_path = PROJECT_ROOT / "results" / "religion_rules_frozen.json"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"[frozen] {frozen_path} sha256={rules_sha256}")

    # ---- existing (non-independent) validation report ----
    rows = list(csv.DictReader(open(
        PROJECT_ROOT / "results" / "religion_validation.csv",
        newline="", encoding="utf-8")))
    labels = sorted({r["hand_label"] for r in rows} |
                    {r["predicted_label"] for r in rows})
    confusion = []
    for hand in labels:
        for predicted in labels:
            count = sum(1 for r in rows
                        if r["hand_label"] == hand
                        and r["predicted_label"] == predicted)
            if count:
                confusion.append({"hand_label": hand,
                                  "predicted_label": predicted,
                                  "count": count})
    write_csv(PROJECT_ROOT / "results" / "religion_confusion_matrix.csv",
              confusion)

    n = len(rows)
    unclear_pred = sum(1 for r in rows
                       if r["predicted_label"] == addons.UNIDENTIFIED)
    unclear_hand = sum(1 for r in rows
                       if r["hand_label"] == addons.UNIDENTIFIED)
    coverage = [{
        "n_inscriptions": n,
        "predicted_unclear": unclear_pred,
        "predicted_unclear_rate": round(unclear_pred / n, 4),
        "hand_labeled_unclear": unclear_hand,
        "hand_labeled_unclear_rate": round(unclear_hand / n, 4),
        "independent_validation": "no",
        "caveat": ("AI-labeled and rules were written after viewing these 50 "
                   "texts; accuracy 49/50 is optimistic and not independent."),
    }]
    write_csv(PROJECT_ROOT / "results" / "religion_coverage.csv", coverage)

    summary = list(csv.DictReader(open(
        PROJECT_ROOT / "results" / "religion_validation_summary.csv",
        newline="", encoding="utf-8")))
    for row in summary:
        row["independent_validation"] = "no"
        row["caveat"] = coverage[0]["caveat"]
    write_csv(PROJECT_ROOT / "results"
              / "religion_validation_summary_l7b.csv", summary)
    print("[reported] existing validation: "
          f"accuracy={sum(int(r['correct']) for r in rows)}/{n}, "
          f"predicted unclear={unclear_pred}/{n} ({unclear_pred / n:.1%})")

    # ---- fresh 50 for independent hand-labelling ----
    old_ids = {int(r["id"]) for r in rows}
    records = json.loads(
        (PROJECT_ROOT / "data" / "led.json").read_text(encoding="utf-8"))
    eligible = [
        r for r in records
        if r["id"] % 10 == 3
        and int(r["id"]) not in old_ids
        and not any(m in r["text"] for m in ("#", "-", "_"))
    ]
    eligible = [r for r in eligible
                if 40 <= len(normalise_text(r["text"])) <= 300]
    rng = random.Random(2027)  # different seed from the first validation set
    rng.shuffle(eligible)
    fresh = sorted(eligible[:50], key=lambda r: r["id"])
    fresh_rows = [{
        "id": r["id"],
        "text": normalise_text(r["text"]),
        "region_sub": r["region_sub"],
        "hand_label": "",
        "label_note": "",
        "rules_sha256": rules_sha256,
    } for r in fresh]
    fresh_path = PROJECT_ROOT / "data" / "religion_validation_fresh_50.csv"
    write_csv(fresh_path, fresh_rows)
    print(f"[fresh] {fresh_path} ({len(fresh_rows)} rows, labels blank)")


if __name__ == "__main__":
    main()
