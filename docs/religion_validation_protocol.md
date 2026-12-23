# Religion validation protocol (Layer 7b)

## Status of the first validation set

`data/religion_validation_50.csv` was labeled by the AI coding agent after
reading the inscriptions, and the keyword rules in `backend/addons.py` were
written with those 50 texts in view. The 49/50 accuracy is therefore
**not an independent estimate** and should be reported only as a sanity check.

## Frozen rules

The rules used for the fresh validation are frozen in
`results/religion_rules_frozen.json`. The SHA-256 of the canonical rule JSON is
`1141d5bd38dd9f714aa47da3d4c11ac7156d37333d4173171798d1fd5824d0c7`.
Do not modify `RELIGION_RULES` in `backend/addons.py` after labeling starts.
If the rules must change, freeze a new version and collect a new fresh set.

## Fresh set

`data/religion_validation_fresh_50.csv` contains 50 different held-out
inscriptions (seed 2027), with blank `hand_label` and `label_note` columns.
They were selected with the same criteria as the first set (held-out test
split, no existing gap markers, 40–300 normalised characters, disjoint ids).

Allowed labels (exact strings):

- `Traditional Roman`
- `Christian`
- `Jewish`
- `Mithraic`
- `Isiac`
- `Unclear / not identifiable`

Label from the text alone. Use `label_note` to record the evidence or say why
the text is unclear. Do not use the predicted label when deciding the hand
label.

## Scoring

```powershell
& ".venv\Scripts\python.exe" scripts\score_religion_validation.py `
    --labels data/religion_validation_fresh_50.csv --tag fresh
```

The script refuses blank or invalid labels. It writes:

- `results/religion_validation_fresh.csv` (per inscription)
- `results/religion_validation_summary_fresh.csv` (per-class
  precision/recall and overall accuracy)

For a confusion matrix and coverage on the fresh set, use the same logic as
`scripts/layer7b_religion_report.py` or add a `--tag`-aware variant. The
existing non-independent report is:

- `results/religion_confusion_matrix.csv`
- `results/religion_coverage.csv`
- `results/religion_validation_summary_l7b.csv`
