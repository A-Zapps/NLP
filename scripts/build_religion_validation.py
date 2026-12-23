"""Build the 50 hand-labeled religion validation set and score religion()."""

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.addons import validate_religion  # noqa: E402

R = "Traditional Roman"
C = "Christian"
U = "Unknown / unclear"

# Hand labels assigned by reading each held-out inscription (seed 2026 sample,
# data/religion_50_unlabeled.json); the note records the textual evidence.
HAND_LABELS = {
    124633: (U, "epitaph with names only; no religious marker"),
    176643: (U, "imperial titles; no deity named"),
    187773: (R, "D M = Dis Manibus"),
    192953: (R, "I O M = Iovi Optimo Maximo"),
    204343: (R, "D M = Dis Manibus"),
    206213: (R, "D M S = Dis Manibus Sacrum"),
    229393: (R, "flaminica / flamen (Roman civic priesthood)"),
    245443: (R, "tomb curse invoking the infernal realm (ad inferos)"),
    248183: (U, "depositus burial term without deity or in pace formula"),
    267053: (R, "D M = Dis Manibus"),
    272343: (U, "imperial dedication; no deity named"),
    276023: (R, "D M = Dis Manibus"),
    278123: (U, "tomb / ollae legal text; no religious marker"),
    278873: (R, "D M = Dis Manibus"),
    280253: (U, "burial society legal text; no religious marker"),
    280913: (R, "D M = Dis Manibus"),
    286003: (R, "D M = Dis Manibus"),
    415073: (R, "I O M = Iovi Optimo Maximo"),
    597453: (U, "epitaphs with names; no religious marker"),
    1500093: (U, "garbled fragment, no identifiable marker"),
    3900123: (C, "in pac(e) funerary formula"),
    5501273: (U, "military cursus; no religious marker"),
    8201693: (R, "D M = Dis Manibus"),
    9202123: (R, "D M = Dis Manibus"),
    9500193: (U, "imperial titles; no deity named"),
    12600563: (U, "fragmentary epitaph; unclear wording"),
    13000463: (U, "emorie (memoriae) epitaph without deity or in pace"),
    13000943: (R, "sacerdos Saturni = priest of Saturn"),
    13301033: (U, "fragmentary epitaph; no religious marker"),
    13801313: (U, "epitaph; no religious marker"),
    17200533: (U, "epitaph; no religious marker"),
    18200483: (U, "garbled fragment; no identifiable marker"),
    20401723: (C, "saints/martyrs Protasius and Gervasius; memoria"),
    21800383: (U, "imperial titles; no deity named"),
    24000093: (U, "epitaph fragment; no religious marker"),
    24500463: (R, "larum Caes(aris?) = Lares dedication"),
    25001673: (R, "dis manibus sacr(um)"),
    25300273: (C, "cultor verbi, ecclesia sancta, salvate fratres, sancto spiritu"),
    25501693: (R, "D M S = Dis Manibus Sacrum"),
    25501773: (U, "imperial arch dedication; no deity named"),
    30600443: (U, "fragmentary epitaph; no religious marker"),
    31800523: (U, "garbled fragment; no identifiable marker"),
    35000643: (C, "probably in p(ace) and Christian name Agapeni; truncated"),
    39000393: (U, "burial text with deposita; no explicit religious formula"),
    39800143: (U, "garbled fragment; no identifiable marker"),
    39800163: (C, "in p(ace) abbreviated formula"),
    40100653: (U, "epitaph with bene merenti fecit; no religious marker"),
    40300423: (C, "in pace formula"),
    73100993: (U, "fragmentary legal text; no religious marker"),
    74200283: (U, "civic/imperial decree; no deity named"),
}

# Map the hand labels onto the exact label strings returned by addons.religion.
TO_RULE_LABEL = {
    R: "Traditional Roman",
    C: "Christian",
    U: "Unclear / not identifiable",
}

if __name__ == "__main__":
    raw = json.loads(
        (PROJECT_ROOT / "data" / "religion_50_unlabeled.json").read_text(
            encoding="utf-8"))
    assert len(raw) == 50 and len(HAND_LABELS) == 50
    assert {item["id"] for item in raw} == set(HAND_LABELS)
    labels_path = PROJECT_ROOT / "data" / "religion_validation_50.csv"
    rows = []
    for item in raw:
        label, note = HAND_LABELS[item["id"]]
        rows.append({
            "id": item["id"],
            "text": item["text"],
            "region_sub": item["region_sub"],
            "hand_label": TO_RULE_LABEL[label],
            "label_note": note,
        })
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    results, summary = validate_religion(
        labels_path,
        PROJECT_ROOT / "results" / "religion_validation.csv",
        PROJECT_ROOT / "results" / "religion_validation_summary.csv",
    )
    print(f"[saved] {labels_path} ({len(rows)} hand-labeled inscriptions)")
    for row in summary:
        print(row)
