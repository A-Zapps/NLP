"""Layer 7: plain-language add-ons — all outputs are explicitly APPROXIMATE.

Three helpers:
- predicted_sentence(damaged_text, top_restoration): shows the restored text
  with reconstructed spans in square brackets (standard epigraphic practice).
- province_to_country(province=None): reviewable modern-country lookup loaded
  from data/province_to_country.csv; every row has status clear/ambiguous.
- religion(text): transparent regex keyword rules (RELIGION_RULES). Not a
  scholarly classification; validation on 50 hand-labeled inscriptions lives
  in data/religion_validation_50.csv and results/religion_validation*.csv.
"""

import csv
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COUNTRY_CSV = PROJECT_ROOT / "data" / "province_to_country.csv"
DEFAULT_LABELS_CSV = PROJECT_ROOT / "data" / "religion_validation_50.csv"

CAVEAT = (
    "approximate: derived from a machine-learning prediction or simple "
    "keyword rules, not a scholarly verdict"
)
GAP_TOKEN_RE = re.compile(r"(\?+|#)")
UNIDENTIFIED = "Unclear / not identifiable"

# Transparent, ordered keyword rules (first matching rule wins).
RELIGION_RULES = (
    {
        "label": "Jewish",
        "patterns": (r"\biudae[a-z]*\b", r"\biudaeis\b", r"\bsynagog[a-z]*\b",
                     r"\bhebrae[a-z]*\b"),
        "rationale": "Iudaei/Jewish, synagoga, Hebraeus",
    },
    {
        "label": "Mithraic",
        "patterns": (r"\bmithrae?\b", r"\bmitrae?\b", r"\bmithras\b",
                     r"\bsoli invicto\b", r"\bdeus invictus\b"),
        "rationale": "Mithras / Sol Invictus / Deus Invictus",
    },
    {
        "label": "Isiac",
        "patterns": (r"\bisidi\b", r"\bisis\b", r"\bserapi[ds]?\b",
                     r"\bserapis\b", r"\bharpocrat[a-z]*\b"),
        "rationale": "Isis, Serapis, Harpocrates",
    },
    {
        "label": "Christian",
        "patterns": (r"\bchrist[a-z]*\b", r"\biesu\b", r"\bihesu\b",
                     r"\bjesus\b", r"\bin pace\b", r"\bin pac\b",
                     r"\bin p\b", r"\brequiesc[a-z]*\b",
                     r"\becclesi[a-z]*\b", r"\beclesia[a-z]*\b",
                     r"\bspiritu sancto\b", r"\bsancto spiritu\b",
                     r"\bmartiri[a-z]*\b", r"\bepiscop[a-z]*\b",
                     r"\bpresbyter[a-z]*\b"),
        "rationale": "Christus/Christianus/Iesu, in pace, ecclesia, "
                     "spiritus sanctus, martyr, episcopus/presbyter",
    },
    {
        "label": "Traditional Roman",
        "patterns": (r"\bdis manib[uv]s\b", r"\bdiis manib[uv]s\b",
                     r"\bdeis manib[uv]s\b", r"\bd m\b",
                     r"\bi o m\b", r"\biovi[a-z]*\b", r"\biuppiter\b",
                     r"\biupiter\b", r"\biunoni\b", r"\bminervae\b",
                     r"\bapollini\b", r"\bdianae\b", r"\bherculi\b",
                     r"\bmercuri[oa]?\b", r"\bveneri\b", r"\bmarti\b",
                     r"\bcereri\b", r"\blaribus\b", r"\blarum\b",
                     r"\bgenio\b", r"\bnumin[a-z]*\b", r"\bdeo\b",
                     r"\bdeae\b", r"\bdeorum\b", r"\bdeabus\b",
                     r"\bsacerdos saturni\b", r"\bsaturni\b",
                     r"\bad inferos\b", r"\bflamin[a-z]*\b"),
        "rationale": "Dis Manibus / D M, I O M / Iuppiter & Roman gods, "
                     "Lares, numen, priest of Saturn, ad inferos, flamen/ica",
    },
)
COMPILED_RULES = tuple(
    (rule["label"], rule["rationale"],
     tuple(re.compile(pattern, re.IGNORECASE) for pattern in rule["patterns"]))
    for rule in RELIGION_RULES
)


def _bracket_restorations(damaged_text, top_restoration):
    """Put square brackets around every span in top_restoration not in the
    damaged text's literal chunks (gap markers '?' runs and '#' are skipped)."""
    parts = GAP_TOKEN_RE.split(damaged_text)
    if len(parts) == 1:  # no gap marker at all
        return top_restoration
    literals = parts[0::2]
    output = []
    cursor = 0
    for literal in literals:
        if not literal:
            continue
        pos = top_restoration.find(literal, cursor)
        if pos == -1:  # alignment fallback: bracket the remainder
            if cursor < len(top_restoration):
                output.append("[" + top_restoration[cursor:] + "]")
                cursor = len(top_restoration)
            output.append(literal)
            continue
        if pos > cursor:
            output.append("[" + top_restoration[cursor:pos] + "]")
        output.append(literal)
        cursor = pos + len(literal)
    if cursor < len(top_restoration):
        output.append("[" + top_restoration[cursor:] + "]")
    return "".join(output)


def predicted_sentence(damaged_text, top_restoration):
    """Approximate restored inscription with reconstructed spans in [brackets]."""
    if not isinstance(damaged_text, str) or not isinstance(top_restoration, str):
        raise TypeError("damaged_text and top_restoration must be strings")
    if not top_restoration:
        raise ValueError("top_restoration must not be empty")
    return "Approximate restored text: " + _bracket_restorations(
        damaged_text, top_restoration)


def _load_country_table():
    with open(COUNTRY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = ["province", "modern_country", "status", "notes"]
    if not rows or list(rows[0].keys()) != expected:
        raise ValueError(f"{COUNTRY_CSV} must have columns {expected}")
    table = {}
    for row in rows:
        if row["status"] not in ("clear", "ambiguous"):
            raise ValueError(f"Bad status for {row['province']}: {row['status']}")
        table[row["province"]] = row
    return table


def _decorate_country(row):
    return {
        "province": row["province"],
        "modern_country": row["modern_country"],
        "status": row["status"],
        "notes": row["notes"],
        "approximate": True,
        "message": (f"approximate modern country for {row['province']}: "
                    f"{row['modern_country']} [{row['status']}]"),
        "caveat": CAVEAT,
    }


def province_to_country(province=None):
    """Return the reviewable province -> modern country lookup (approximate).

    With `province`, returns a single decorated dict; unknown names raise
    KeyError. Without arguments returns {province: decorated dict} for all 62
    model provinces, including `status` = 'ambiguous' where the ancient
    province spans several modern countries.
    """
    table = _load_country_table()
    if province is not None:
        if province not in table:
            raise KeyError(f"Unknown province: {province!r}")
        return _decorate_country(table[province])
    return {name: _decorate_country(row) for name, row in table.items()}


def religion(text):
    """Approximate religion label from transparent keyword rules."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalised = re.sub(r"\s+", " ", text.strip().lower())
    for label, rationale, patterns in COMPILED_RULES:
        matched = []
        for pattern in patterns:
            matched.extend(m.group(0) for m in pattern.finditer(normalised))
        if matched:
            return {
                "religion": label,
                "approximate": True,
                "matched_keywords": sorted(set(matched)),
                "rule": rationale,
                "caveat": CAVEAT,
            }
    return {
        "religion": UNIDENTIFIED,
        "approximate": True,
        "matched_keywords": [],
        "rule": "No keyword rule matched.",
        "caveat": CAVEAT,
    }


def validate_religion(labels_csv=DEFAULT_LABELS_CSV, output_csv=None,
                      summary_csv=None):
    """Score religion() against hand-labeled inscriptions in labels_csv.

    labels_csv columns: id, text, region_sub, hand_label, label_note.
    Returns (rows, summary) and optionally writes both CSV files.
    """
    with open(labels_csv, newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    rows = []
    for item in labels:
        prediction = religion(item["text"])
        rows.append({
            "id": item["id"],
            "region_sub": item["region_sub"],
            "hand_label": item["hand_label"],
            "predicted_label": prediction["religion"],
            "correct": int(item["hand_label"] == prediction["religion"]),
            "matched_keywords": "; ".join(prediction["matched_keywords"]),
            "hand_note": item["label_note"],
        })
    labels_seen = sorted({r["hand_label"] for r in rows} |
                         {r["predicted_label"] for r in rows})
    summary = []
    for label in ["__overall__"] + labels_seen:
        subset = rows if label == "__overall__" else [
            r for r in rows if r["hand_label"] == label]
        predicted = rows if label == "__overall__" else [
            r for r in rows if r["predicted_label"] == label]
        correct = sum(r["correct"] for r in subset)
        precision = ("" if label == "__overall__" else
                     sum(1 for r in predicted if r["hand_label"] == label)
                     / len(predicted) if predicted else "")
        recall = correct / len(subset) if subset else ""
        summary.append({
            "label": "overall" if label == "__overall__" else label,
            "n_hand": len(subset),
            "n_predicted": len(predicted),
            "correct": correct,
            "accuracy_or_recall": round(recall, 4) if recall != "" else "",
            "precision": round(precision, 4) if precision != "" else "",
        })
    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if summary_csv:
        Path(summary_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    return rows, summary
