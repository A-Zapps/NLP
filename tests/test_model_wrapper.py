"""Layer 3 smoke test: run attribute, restore and find_parallels once on
the example text using a single cached model load.

Run from the project root:
    python tests/test_model_wrapper.py
"""

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import aeneas_api  # noqa: E402
from backend.model_loader import get_resources  # noqa: E402


def main() -> None:
    example_path = (
        PROJECT_ROOT
        / "external"
        / "predictingthepast"
        / "example_input.txt"
    )
    text = example_path.read_text(encoding="utf-8").strip()
    print(f"Example text ({len(text)} chars): {text}")

    # First call loads everything. Later calls must hit the same cache entry.
    t0 = time.perf_counter()
    resources = get_resources()
    print(f"[load] bundle ready in {time.perf_counter() - t0:.1f}s")
    print(f"[load] cache_info after first load: {get_resources.cache_info()}")

    # --- 1. Attribute -----------------------------------------------------
    t0 = time.perf_counter()
    attribution = aeneas_api.attribute(text)
    dt_attr = time.perf_counter() - t0

    names = resources.region_map["names"]
    top_locations = attribution["locations"][:5]
    year_scores = attribution["year_scores"]
    top_bins = sorted(
        range(len(year_scores)), key=lambda i: year_scores[i], reverse=True
    )[:3]
    print(f"\n=== attribute() [{dt_attr:.1f}s] ===")
    print("keys:", list(attribution.keys()))
    print(
        "top-5 locations:",
        [
            (names[loc["location_id"]], round(loc["score"], 4))
            for loc in top_locations
        ],
    )
    print(
        "top-3 date bins (year=center, prob):",
        [(-800 + i * 10 + 5, round(year_scores[i], 4)) for i in top_bins],
    )
    print(
        "saliency lengths:",
        len(attribution["date_saliency"]),
        len(attribution["location_saliency"]),
    )
    assert len(attribution["locations"]) == 62
    assert len(year_scores) == 160

    # --- 2. Restore -------------------------------------------------------
    t0 = time.perf_counter()
    restoration = aeneas_api.restore(text)
    dt_restore = time.perf_counter() - t0

    print(f"\n=== restore() [{dt_restore:.1f}s] ===")
    print("keys:", list(restoration.keys()))
    print("top_prediction:", restoration["top_prediction"])
    top3 = sorted(
        restoration["predictions"], key=lambda p: p["score"], reverse=True
    )[:3]
    for rank, pred in enumerate(top3, start=1):
        print(
            f"  #{rank} score={pred['score']:.5f} restored={pred['restored']} "
            f"text={pred['text']}"
        )
    print(
        "n_predictions:",
        len(restoration["predictions"]),
        "n_saliency_steps:",
        len(restoration["prediction_saliency"]),
    )
    assert restoration["top_prediction"] == restoration["predictions"][0]["text"]

    # --- 3. Parallels -----------------------------------------------------
    t0 = time.perf_counter()
    parallels = aeneas_api.find_parallels(text, top_k=20)
    dt_par = time.perf_counter() - t0

    print(f"\n=== find_parallels() [{dt_par:.1f}s] ===")
    print("keys:", list(parallels.keys()))
    for rank in range(5):
        loc_id = parallels["location_ids"][rank]
        loc_name = names[loc_id] if loc_id is not None else None
        print(
            f"  #{rank + 1} id={parallels['ids'][rank]} "
            f"score={parallels['score'][rank]:.4f} region={loc_name} "
            f"date=({parallels['date_min'][rank]},{parallels['date_max'][rank]}) "
            f"text={parallels['text'][rank][:60]!r}"
        )
    assert len(parallels["ids"]) == 20

    # --- Cache check ------------------------------------------------------
    # One miss (initial load), three hits (one per API call's get_resources).
    info = get_resources.cache_info()
    print(f"\n[load] cache_info at end: {info}")
    assert info.misses == 1 and info.hits == 3, info
    print(
        "[done] attribute + restore + find_parallels ran on one loaded model "
        f"(total API time {dt_attr + dt_restore + dt_par:.1f}s)"
    )


if __name__ == "__main__":
    main()
