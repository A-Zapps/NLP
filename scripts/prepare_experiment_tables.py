"""Layer 10 prep: derive the tables the notebook needs from existing results.

No model is re-run.  This script only:
1. Joins `results/latin_restoration.csv` with inscription metadata
   (`data/led.json`: period from date_min/date_max) and with the existing
   per-inscription n-gram perplexity (`results/baseline_perplexity.csv`),
   adding gap position columns computed from `gap_start / text_length`.
   Writes `results/latin_restoration_enriched.csv`.
   If any benchmark id lacked perplexity it would be scored with the cached
   Layer 5 model; currently 0 are missing.
2. Selects the 20 worst Latin restorations by CER (ties broken by id, gap
   size, gap type) and attaches a manually reviewed failure group:
   abbreviations / formulae / proper names / very short text.
   Writes `results/worst_restorations_20.csv`.
"""

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.make_benchmark import normalise_text  # noqa: E402
from evaluation.query_sampling import period_of  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
UNDATED = "Undated / out-of-range"

# Manually reviewed failure groups for the deterministic top-20 list.
# Keys are (id, gap_size, gap_type); order is the CER rank.
WORST_GROUPS = [
    ("237713", 1, "unknown", "abbreviations",
     "very short text; abbreviations (di ma s, an, xx, mam); unknown gap too long"),
    ("237713", 3, "unknown", "abbreviations",
     "very short text; abbreviations (di ma s, an, xx, mam); unknown gap too long"),
    ("237713", 5, "unknown", "abbreviations",
     "very short text; abbreviations (di ma s, an, xx, mam); unknown gap too long"),
    ("283043", 20, "unknown", "proper names",
     "very short text; Greek names (Proculeia, Thaidi, Eros, Euche); gap collapsed"),
    ("4001573", 3, "unknown", "abbreviations",
     "very short text; dense abbreviations (d l aem, nanv, mil, iiii, ann, fil, her)"),
    ("205153", 20, "unknown", "proper names",
     "very short text; name (Rutilus Castrensis) + legal formula; gap collapsed"),
    ("249913", 20, "unknown", "abbreviations",
     "very short text; abbreviations (primi, vivir aug, qq, heredes); gap collapsed"),
    ("196143", 3, "unknown", "abbreviations",
     "very short text; abbreviations (i o m d, leg) + names (Tavianus, Cassius)"),
    ("237713", 10, "unknown", "abbreviations",
     "very short text; abbreviations (di ma s, an, xx, mam); unknown gap too long"),
    ("415013", 20, "unknown", "proper names",
     "very short text; rare name (Vacallinehis) + Matronis formula; gap collapsed"),
    ("265733", 20, "unknown", "very short text",
     "very short text; age/months/days numeral formula; unknown gap collapsed to 1 char"),
    ("39700583", 3, "unknown", "formulae",
     "very short text; legal formula (qu adscribis vendendam); unknown gap too long"),
    ("39700583", 20, "known", "formulae",
     "very short text; legal formula (de brace qu adscribis vendendam); known gap"),
    ("39700583", 20, "unknown", "formulae",
     "very short text; legal formula (de brace qu adscribis vendendam); unknown gap"),
    ("12001383", 10, "unknown", "abbreviations",
     "very short text; abbreviations (sepulcr, hoc monu, hir q, c l); names"),
    ("205153", 3, "unknown", "formulae",
     "very short text; legal formula (in his praedis ... meritoria praestantur)"),
    ("283043", 20, "known", "proper names",
     "very short text; Greek names (Proculeia, Thaidi, Eros, Euche); known gap"),
    ("20000063", 20, "unknown", "very short text",
     "very short text; abbreviated kinship phrase (sibi et nunnitae coniu); gap collapsed"),
    ("196143", 5, "unknown", "abbreviations",
     "very short text; abbreviations (i o m d, leg) + names (Tavianus, Cassius)"),
    ("285743", 20, "known", "formulae",
     "very short text; Matronis formula + v s l m; known gap"),
]

WORST_FIELDS = [
    "rank", "id", "record_number", "gap_size", "gap_type", "text_length",
    "cer", "gap_start", "context_before", "gap_truth", "restored_span",
    "context_after", "primary_group", "tags", "truth", "prediction",
]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def restored_span(row):
    truth, prediction = row["truth"], row["prediction"]
    start, gap_size = int(row["gap_start"]), int(row["gap_size"])
    suffix_len = len(truth) - (start + gap_size)
    end = len(prediction) - suffix_len if suffix_len else len(prediction)
    return prediction[start:end]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    latin = read_csv(RESULTS / "latin_restoration.csv")
    led = json.loads((PROJECT_ROOT / "data" / "led.json")
                     .read_text(encoding="utf-8"))
    by_id = {str(record["id"]): record for record in led}
    perplexity = {r["id"]: float(r["perplexity"])
                  for r in read_csv(RESULTS / "baseline_perplexity.csv")}
    truth_by_id = {r["id"]: r["truth"] for r in latin}

    missing = sorted(set(truth_by_id) - set(perplexity))
    if missing:
        from baselines.char_ngram import CharNgramLM
        lm = CharNgramLM.load(RESULTS / "cache" / "char_ngram.pkl",
                              active_order=5, add_k=0.1, lam=0.7)
        for record_id in missing:
            _, _, ppl = lm.score_text(normalise_text(truth_by_id[record_id]))
            perplexity[record_id] = ppl
        print(f"[perplexity] computed {len(missing)} missing ids")
    else:
        print("[perplexity] all benchmark ids already in baseline_perplexity.csv")

    enriched = []
    for row in latin:
        meta = by_id.get(row["id"], {})
        date_min, date_max = meta.get("date_min"), meta.get("date_max")
        dated = (date_min is not None and date_max is not None
                 and -800 <= date_min <= date_max < 800)
        period = period_of({"date_min": date_min, "date_max": date_max}) \
            if dated else UNDATED
        length = int(row["text_length"])
        frac = int(row["gap_start"]) / length
        if frac < 1.0 / 3.0:
            bucket = "early (<1/3)"
        elif frac < 2.0 / 3.0:
            bucket = "middle (1/3-2/3)"
        else:
            bucket = "late (>2/3)"
        enriched.append({
            **row,
            "date_min": date_min if dated else "",
            "date_max": date_max if dated else "",
            "period": period,
            "gap_position_frac": round(frac, 4),
            "position_bucket": bucket,
            "n_gram_perplexity": round(perplexity[row["id"]], 4),
        })
    fields = list(enriched[0].keys())
    write_csv(RESULTS / "latin_restoration_enriched.csv", enriched, fields)
    print(f"[saved] latin_restoration_enriched.csv ({len(enriched)} rows)")

    ordered = sorted(latin, key=lambda r: (-float(r["cer"]), float(r["cer"]),
                                           r["id"], int(r["gap_size"]),
                                           r["gap_type"]))
    worst_rows = []
    for rank, (row, group) in enumerate(zip(ordered[:20], WORST_GROUPS),
                                         start=1):
        key = (row["id"], int(row["gap_size"]), row["gap_type"])
        expected = (group[0], group[1], group[2])
        assert key == expected, f"top-20 order changed: {key} != {expected}"
        worst_rows.append({
            "rank": rank, "id": row["id"],
            "record_number": row["record_number"],
            "gap_size": row["gap_size"], "gap_type": row["gap_type"],
            "text_length": row["text_length"], "cer": row["cer"],
            "gap_start": row["gap_start"],
            "context_before": row["context_before"],
            "gap_truth": row["gap_truth"],
            "restored_span": restored_span(row),
            "context_after": row["context_after"],
            "primary_group": group[3], "tags": group[4],
            "truth": row["truth"], "prediction": row["prediction"],
        })
    write_csv(RESULTS / "worst_restorations_20.csv", worst_rows,
              WORST_FIELDS)
    print(f"[saved] worst_restorations_20.csv ({len(worst_rows)} rows)")
    from collections import Counter
    print("[groups]", dict(Counter(r["primary_group"] for r in worst_rows)))


if __name__ == "__main__":
    main()
