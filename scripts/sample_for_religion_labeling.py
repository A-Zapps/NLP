"""Draw 50 held-out texts for hand-labelling the religion keyword rules."""

import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.make_benchmark import normalise_text  # noqa: E402

if __name__ == "__main__":
    records = json.loads(
        (PROJECT_ROOT / "data" / "led.json").read_text(encoding="utf-8"))
    eligible = [
        r for r in records
        if r["id"] % 10 == 3
        and not any(m in r["text"] for m in ("#", "-", "_"))
    ]
    eligible = [
        r for r in eligible
        if 40 <= len(normalise_text(r["text"])) <= 300
    ]
    rng = random.Random(2026)
    rng.shuffle(eligible)
    sample = sorted(eligible[:50], key=lambda r: r["id"])
    out = []
    for i, r in enumerate(sample, start=1):
        text = normalise_text(r["text"])
        out.append({"number": i, "id": r["id"], "text": text,
                    "region_sub": r["region_sub"]})
        print(f"{i:02d} {r['id']} | {r['region_sub']} | {text}")
    (PROJECT_ROOT / "data" / "religion_50_unlabeled.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
