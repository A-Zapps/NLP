"""Build data/demo_examples.json for the Page 1 "Load an example" dropdown.

Every example is a real held-out inscription (id % 10 == 3) from
data/led.json with a region and a valid date range. The damaged texts are
created with the existing Layer 4 gap generator (choose_start + make_instance).
Fixed seed: 42.

Usage:
    python scripts/build_demo_examples.py
"""

import argparse
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline import validate_latin_input  # noqa: E402
from evaluation.make_benchmark import (  # noqa: E402
    ALLOWED_CHARS,
    TEST_MOD,
    choose_start,
    make_instance,
    normalise_text,
)
from evaluation.query_sampling import is_valid_region_date  # noqa: E402

DEFAULT_SEED = 42
MIN_LEN = 70          # short enough to read comfortably on screen
MAX_LEN = 135
# Two known-length gaps, two unknown-length "#" gaps, one with no gap.
GAP_SPECS = (
    ("known", 3),
    ("unknown", 3),
    ("known", 5),
    ("unknown", 5),
    ("none", 0),
)


def select_short_held_out(records, seed=DEFAULT_SEED):
    """Seeded pick of 5 short held-out records with text, region and date."""
    eligible = []
    for record in records:
        if record["id"] % 10 != TEST_MOD:
            continue
        if not is_valid_region_date(record):
            continue
        raw = record["text"]
        if any(marker in raw for marker in ("#", "-", "_")):
            continue
        text = normalise_text(raw)
        if not (MIN_LEN <= len(text) <= MAX_LEN):
            continue
        if set(text) - ALLOWED_CHARS:
            continue
        eligible.append((record, text))
    rng = random.Random(seed)
    rng.shuffle(eligible)
    chosen = eligible[:len(GAP_SPECS)]
    chosen.sort(key=lambda pair: pair[0]["id"])
    return chosen


def build_examples(chosen, seed=DEFAULT_SEED):
    """Damage each chosen text with the existing gap generator."""
    examples = []
    for (record, truth), (gap_type, gap_size) in zip(chosen, GAP_SPECS):
        if gap_type == "none":
            damaged, start = truth, None
        else:
            start = choose_start(truth, gap_size, seed, record["id"])
            instance = make_instance(
                record["id"], record["record_number"], truth,
                gap_size, gap_type, start, seed)
            damaged = instance["damaged_text"]
        # The JSON must be accepted by the real pipeline for this gap type.
        validate_latin_input(damaged, gap_type)
        examples.append({
            "id": record["id"],
            "damaged_text": damaged,
            "original_text": truth,
            "gap_type": gap_type,
            "gap_size": gap_size,
            "gap_start": start,
            "region_sub": record["region_sub"],
            "date_min": record["date_min"],
            "date_max": record["date_max"],
            "seed": seed,
        })
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "data" / "demo_examples.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    chosen = select_short_held_out(records, args.seed)
    examples = build_examples(chosen, args.seed)

    output_path = Path(args.output)
    output_path.write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    for example in examples:
        print(
            f"id={example['id']} gap_type={example['gap_type']} "
            f"gap_size={example['gap_size']} len={len(example['original_text'])} "
            f"region={example['region_sub']} "
            f"date={example['date_min']}..{example['date_max']}")
    print(f"[saved] {output_path} ({len(examples)} examples)")


if __name__ == "__main__":
    main()
