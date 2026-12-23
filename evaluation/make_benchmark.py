"""Layer 4: held-out Latin restoration benchmark for Aeneas.

Pipeline
1. Select held-out inscriptions with the official split rule: id % 10 == 3
   (verified in train/dataloader.py and eval/inference.py; see
   docs/schema_report.md, Section 2.4).
2. For each inscription and gap size N in {1, 3, 5, 10, 20}, hide N
   characters at a seeded position, producing:
     - "known":   "?" * N   (Aeneas's known-length gap marker)
     - "unknown": "#"       (Aeneas's unknown-length gap marker)
3. Run Aeneas (beam search; beam width is a CLI parameter) on each damaged
   text and score the restored full text against the clean truth.
4. Save results/latin_restoration.csv and print mean CER / exact match by
   gap size and gap type.

Run from the project root, e.g.:
    python evaluation/make_benchmark.py --sample-size 100 --beam-width 1
"""

import argparse
import csv
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.aeneas_api import restore_fast  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    character_error_rate,
    exact_match,
    top_k_match,
)
from predictingthepast.util.alphabet import LatinAlphabet  # noqa: E402

GAP_SIZES = (1, 3, 5, 10, 20)
GAP_TYPES = ("known", "unknown")
TEST_MOD = 3  # official held-out split: test ids end in 3, valid ids end in 4
CONTEXT_MARGIN = 10  # keep >= 10 chars of context on both sides of a gap
LATIN_ALPHABET = LatinAlphabet()
ALLOWED_CHARS = set(LATIN_ALPHABET.char2idx) | {"#"}

INSTANCE_FIELDS = [
    "id", "record_number", "gap_size", "gap_type", "gap_start", "gap_truth",
    "context_before", "context_after", "damaged_text", "truth", "text_length",
    "seed",
]
RESULT_FIELDS = [
    "id", "record_number", "gap_size", "gap_type", "gap_start", "gap_truth",
    "context_before", "context_after", "damaged_text", "truth", "prediction",
    "cer", "exact_match", "top1_match", "top3_match", "top5_match",
    "top1_score", "n_candidates", "text_length", "seed", "beam_width",
    "unk_max_len", "runtime_seconds",
]


def normalise_text(text: str) -> str:
    """Filter and normalise exactly like the training data loader.

    `LatinAlphabet.filter` removes ! , ; ? · (so the text can be tokenised);
    training also lowercases and trims. We additionally collapse whitespace.
    """
    return re.sub(r"\s+", " ", LATIN_ALPHABET.filter(text).lower().strip())


def select_inscriptions(records, sample_size, seed, min_len=50, max_len=750):
    """Return `sample_size` eligible held-out (record, normalised_text) pairs.

    Exclusions: not in the test split, already contains corpus gap markers
    (- or _) or #, too short/long for the official example, or contains a
    character the Latin alphabet cannot tokenise.
    """
    eligible = []
    for record in records:
        if record["id"] % 10 != TEST_MOD:
            continue
        raw = record["text"]
        if any(marker in raw for marker in ("#", "-", "_")):
            continue
        text = normalise_text(raw)
        if not (min_len <= len(text) <= max_len):
            continue
        if set(text) - ALLOWED_CHARS:
            continue
        eligible.append((record, text))

    rng = random.Random(seed)
    rng.shuffle(eligible)
    chosen = eligible[:sample_size]
    chosen.sort(key=lambda pair: pair[0]["id"])
    return chosen


def choose_start(text, gap_size, seed, record_id, margin=CONTEXT_MARGIN):
    """Seeded, reproducible gap start (same position for known and unknown)."""
    if len(text) < gap_size + 2 * margin:
        return None  # text too short: caller skips this (id, gap_size)
    rng = random.Random(f"{seed}:{record_id}:{gap_size}")
    return rng.randint(margin, len(text) - gap_size - margin)


def make_instance(record_id, record_number, truth, gap_size, gap_type, start,
                  seed):
    """Build one damaged text and its metadata (context, truth, markers)."""
    gap_truth = truth[start:start + gap_size]
    marker = "?" * gap_size if gap_type == "known" else "#"
    return {
        "id": record_id,
        "record_number": record_number,
        "gap_size": gap_size,
        "gap_type": gap_type,
        "gap_start": start,
        "gap_truth": gap_truth,
        "context_before": truth[max(0, start - 20):start],
        "context_after": truth[start + gap_size:start + gap_size + 20],
        "damaged_text": truth[:start] + marker + truth[start + gap_size:],
        "truth": truth,
        "text_length": len(truth),
        "seed": seed,
    }


def build_instances(sample, gap_sizes, seed):
    instances = []
    for record, truth in sample:
        for gap_size in gap_sizes:
            start = choose_start(truth, gap_size, seed, record["id"])
            if start is None:
                print(f"[skip] id={record['id']} N={gap_size}: text too short")
                continue
            for gap_type in GAP_TYPES:
                instances.append(make_instance(
                    record["id"], record["record_number"], truth,
                    gap_size, gap_type, start, seed,
                ))
    return instances


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def append_row(path, fields, row, write_header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_aeneas(instances, output_path, beam_width, unk_max_len, temperature,
               resume):
    """Run Aeneas on every instance, appending each row to the CSV at once."""
    done = {}
    if resume and output_path.exists():
        with open(output_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (int(row["id"]), int(row["gap_size"]), row["gap_type"])
                done[key] = row
        print(f"[resume] {len(done)} rows already in {output_path}")
    elif output_path.exists():
        output_path.unlink()  # fresh run: never append to a previous result

    write_header = not done
    for i, inst in enumerate(instances, start=1):
        key = (inst["id"], inst["gap_size"], inst["gap_type"])
        if key in done:
            continue
        t0 = time.perf_counter()
        result = restore_fast(
            inst["damaged_text"],
            beam_width=beam_width,
            temperature=temperature,
            max_restoration_len=unk_max_len,
        )
        runtime = time.perf_counter() - t0
        prediction = result["top_prediction"]
        candidate_texts = [p["text"] for p in result["predictions"]]
        top1_correct = top_k_match(candidate_texts, inst["truth"], 1)
        row = {
            **inst,
            "prediction": prediction,
            "cer": round(character_error_rate(inst["truth"], prediction), 6),
            "exact_match": int(exact_match(inst["truth"], prediction)),
            "top1_match": int(top1_correct),
            "top3_match": (
                int(top_k_match(candidate_texts, inst["truth"], 3))
                if len(candidate_texts) >= 3 else ""
            ),
            "top5_match": (
                int(top_k_match(candidate_texts, inst["truth"], 5))
                if len(candidate_texts) >= 5 else ""
            ),
            "top1_score": round(result["predictions"][0]["score"], 6),
            "n_candidates": len(candidate_texts),
            "beam_width": beam_width,
            "unk_max_len": unk_max_len,
            "runtime_seconds": round(runtime, 2),
        }
        append_row(output_path, RESULT_FIELDS, row, write_header)
        write_header = False
        done[key] = row
        if i % 10 == 0 or i == len(instances):
            print(
                f"[progress] {i}/{len(instances)} "
                f"(id={inst['id']} N={inst['gap_size']} {inst['gap_type']}) "
                f"cer={row['cer']:.4f} time={runtime:.1f}s",
                flush=True,
            )
    return [done[(int(inst["id"]), int(inst["gap_size"]), inst["gap_type"])]
            for inst in instances]


def mean(values):
    values = [float(v) for v in values]
    return sum(values) / len(values) if values else float("nan")


def summarise_and_print(rows, gap_sizes, summary_path):
    """Print mean CER / exact match tables and save a long-format summary."""
    print("\n=== Mean CER (lower is better) ===")
    header = f"{'gap_size':>8} | " + " | ".join(f"{t:>10}" for t in GAP_TYPES)
    print(header)
    print("-" * len(header))
    summary_rows = []
    for gap_size in gap_sizes:
        cells = []
        for gap_type in GAP_TYPES:
            subset = [r for r in rows
                      if int(r["gap_size"]) == gap_size and r["gap_type"] == gap_type]
            mean_cer = mean([r["cer"] for r in subset])
            cells.append(f"{mean_cer:10.4f}")
            summary_rows.append({
                "gap_size": gap_size, "gap_type": gap_type, "n": len(subset),
                "mean_cer": round(mean_cer, 6),
                "median_cer": round(statistics.median(
                    [float(r["cer"]) for r in subset]), 6) if subset else "",
                "exact_match_rate": round(mean([r["exact_match"] for r in subset]), 6),
                "top1_match_rate": round(mean([r["top1_match"] for r in subset]), 6),
                "mean_runtime_s": round(mean(
                    [r["runtime_seconds"] for r in subset]), 3),
            })
        print(f"{gap_size:>8} | " + " | ".join(cells))

    print("\n=== Exact match rate (higher is better) ===")
    print(header)
    print("-" * len(header))
    for gap_size in gap_sizes:
        cells = []
        for gap_type in GAP_TYPES:
            subset = [r for r in rows
                      if int(r["gap_size"]) == gap_size and r["gap_type"] == gap_type]
            cells.append(f"{mean([r['exact_match'] for r in subset]):10.4f}")
        print(f"{gap_size:>8} | " + " | ".join(cells))

    write_csv(summary_path, summary_rows, list(summary_rows[0].keys()))
    print(f"\n[saved] {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gap-sizes", default=",".join(map(str, GAP_SIZES)))
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--unk-max-len", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-len", type=int, default=50)
    parser.add_argument("--max-len", type=int, default=750)
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "results" / "latin_restoration.csv"))
    parser.add_argument("--instances-output", default=str(
        PROJECT_ROOT / "results" / "latin_benchmark_instances.csv"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    gap_sizes = [int(s) for s in args.gap_sizes.split(",") if s.strip()]
    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    sample = select_inscriptions(
        records, args.sample_size, args.seed, args.min_len, args.max_len)
    print(
        f"[sample] {len(sample)} held-out inscriptions "
        f"(id % 10 == {TEST_MOD}, no existing gaps, "
        f"{args.min_len}..{args.max_len} normalised chars)"
    )

    instances = build_instances(sample, gap_sizes, args.seed)
    instances_path = Path(args.instances_output)
    write_csv(instances_path, instances, INSTANCE_FIELDS)
    print(f"[saved] {instances_path} ({len(instances)} damaged texts)")
    if args.prepare_only:
        return

    # Save the exact run configuration next to the outputs.
    config_path = Path(args.output).with_name("latin_restoration_config.json")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({
        "sample_size": len(sample), "seed": args.seed,
        "gap_sizes": gap_sizes, "beam_width": args.beam_width,
        "unk_max_len": args.unk_max_len, "temperature": args.temperature,
        "min_len": args.min_len, "max_len": args.max_len,
        "split_rule": f"id % 10 == {TEST_MOD}",
        "aeneas_call": "backend.aeneas_api.restore_fast (no saliency)",
    }, indent=2), encoding="utf-8")

    rows = run_aeneas(
        instances, Path(args.output), args.beam_width, args.unk_max_len,
        args.temperature, args.resume,
    )
    summarise_and_print(
        rows, gap_sizes,
        Path(args.output).with_name("latin_restoration_summary.csv"),
    )


if __name__ == "__main__":
    main()
