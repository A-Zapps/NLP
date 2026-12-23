"""Render the 10 example groups from results/sanskrit/sanskrit_group_examples.csv
into docs/sanskrit_grouping_proposal.md for user confirmation."""

import csv
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "results" / "sanskrit" / "sanskrit_group_examples.csv"
OUT = PROJECT_ROOT / "docs" / "sanskrit_grouping_proposal.md"


def main():
    rows = list(csv.DictReader(open(SRC, newline="", encoding="utf-8")))
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["example_rank"])].append(row)

    lines = [
        "# Sanskrit duplicate-grouping proposal (Layer 8)",
        "",
        "Status: **awaiting user confirmation** before the group-wise split and",
        "`data/sanskrit/sanskrit_corpus.jsonl` are written.",
        "",
        "## Proposed rule",
        "",
        "Two texts are placed in the same group (union-find, transitive) when:",
        "",
        "1. **Copy-marker title rule** — the raw titles differ but become equal",
        "   after stripping trailing copy markers (`primary copy`, `secondary copy`,",
        "   `duplicate`, `primary (...)`, `secondary (...)`).",
        "   This catches physically copied inscriptions whose surviving text differs",
        "   a lot because one copy is fragmentary: e.g. `siddham:IN00019`",
        "   (primary, north column) vs `siddham:IN00020` (duplicate, south column)",
        "   have character 5-gram Jaccard only 0.058.",
        "2. **Near-duplicate text rule** — character 5-gram Jaccard >= 0.5 on the",
        "   constituted text with `#` gap markers removed.",
        "   Threshold justification (measured on the 518 parsed texts): only 6",
        "   un-deduplicated pairs score >= 0.7, 17 pairs in total score >= 0.5",
        "   (0.50–0.75), and the next band is 191 pairs at 0.30–0.50 which are",
        "   ordinary formulaic parallels between different charters/plates.",
        "   A threshold of 0.5 merges 10 groups covering 25 of 518 texts.",
        "",
        "Deliberately NOT merged: distinct inscriptions that share a generic title",
        "(three different `Kisipidi Stone Inscription` texts) or that are different",
        "donations in the same formulaic tradition (the 191 pairs at 0.30–0.50).",
        "",
        "## Resulting grouping",
        "",
        "- 518 unique parsed texts -> **503 groups**",
        "- 10 multi-text groups covering 25 texts (largest group: 4 texts)",
        "- 493 singleton groups",
        "",
        "## 10 example groups",
        "",
    ]
    for rank in sorted(groups):
        members = groups[rank]
        lines.append(f"### Group {rank} — `{members[0]['group_id']}` "
                     f"({len(members)} texts)")
        lines.append("")
        lines.append("| id | title | text preview |")
        lines.append("| :--- | :--- | :--- |")
        for row in members:
            preview = row["text_preview"].replace("|", "/").replace("\n", " ")
            title = row["title"].replace("|", "/")
            lines.append(f"| `{row['id']}` | {title} | {preview} |")
        lines.append("")
    lines += [
        "## If confirmed",
        "",
        "Running `python sanskrit/group_and_split.py --confirm --seed 42` will:",
        "",
        "- write `data/sanskrit/sanskrit_corpus.jsonl` with exactly",
        "  `id, source, text, language, metadata, group_id, split`;",
        "- assign a seeded 80/10/10 split **by group** (seed 42);",
        "- write `results/sanskrit/sanskrit_split_summary.json` including the",
        "  leakage check `groups_in_multiple_splits` (must be empty).",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
