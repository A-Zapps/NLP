"""Compare steady-state restore_fast timing for beam widths 1, 3, 5, 10."""

import csv
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.aeneas_api import restore_fast  # noqa: E402

instances = list(csv.DictReader(
    open(PROJECT_ROOT / "results" / "smoke" / "instances.csv", encoding="utf-8")))
for beam in [1, 3, 5, 10]:
    for inst in instances:
        times = []
        for _ in range(2):
            t0 = time.perf_counter()
            result = restore_fast(
                inst["damaged_text"], beam_width=beam, max_restoration_len=20)
            times.append(round(time.perf_counter() - t0, 2))
        print(
            f"beam={beam:2d} N={inst['gap_size']} {inst['gap_type']:7s} "
            f"times={times} n_preds={len(result['predictions'])}",
            flush=True,
        )
