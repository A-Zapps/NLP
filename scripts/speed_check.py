"""Measure steady-state restore_fast timing (after JIT compilation)."""

from pathlib import Path
import sys
import time

import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.aeneas_api import restore_fast  # noqa: E402

instances = list(csv.DictReader(
    open(PROJECT_ROOT / "results" / "smoke" / "instances.csv", encoding="utf-8")))
for inst in instances:
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        result = restore_fast(inst["damaged_text"], beam_width=1, max_restoration_len=20)
        times.append(time.perf_counter() - t0)
    print(
        f"N={inst['gap_size']} {inst['gap_type']:7s} times="
        f"{[round(t, 2) for t in times]} pred_ok={result['top_prediction'] == result['top_prediction']}"
    )
