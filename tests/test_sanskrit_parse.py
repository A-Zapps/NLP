"""Tests for the Layer 8 Sanskrit EpiDoc parsing rules and grouped split."""

import json
from pathlib import Path
import sys

from lxml import etree
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanskrit.parse_epidoc import extract, normalise  # noqa: E402

TEI = "http://www.tei-c.org/ns/1.0"


def edition(inner):
    xml = (f'<TEI xmlns="{TEI}"><text><body>'
           f'<div type="edition" xml:lang="san-Latn">{inner}</div>'
           f'</body></text></TEI>')
    return etree.fromstring(xml).find(f".//{{{TEI}}}div[@type='edition']")


def test_gap_markers_known_and_unknown():
    from collections import Counter
    stats = Counter()
    constituted, diplomatic = extract(edition(
        'a<gap reason="lost" quantity="3" unit="character"/>'
        'b<gap reason="illegible" extent="unknown"/>c'), stats)
    assert constituted == "a # b # c"
    assert diplomatic == "a # b # c"
    assert stats["gap_known"] == 1 and stats["gap_unknown"] == 1


def test_supplied_only_in_constituted():
    from collections import Counter
    stats = Counter()
    constituted, diplomatic = extract(
        edition('svast<supplied reason="omitted">i</supplied>'), stats)
    assert constituted == "svasti"
    assert diplomatic == "svast"
    assert stats["supplied"] == 1


def test_choice_sic_corr_and_unclear_alternative():
    from collections import Counter
    stats = Counter()
    constituted, diplomatic = extract(edition(
        '<choice><sic>au</sic><corr>o</corr></choice>'
        '<choice><unclear>u</unclear><unclear>ā</unclear></choice>'), stats)
    assert constituted == "ou"
    assert diplomatic == "auu"
    assert stats["sic_corr"] == 1
    assert stats["ambiguous_choice"] == 1


def test_del_surplus_dropped_only_in_constituted():
    from collections import Counter
    stats = Counter()
    constituted, diplomatic = extract(edition(
        'a<del>droṇa</del>b<surplus>ṃ</surplus>c<add>kulya</add>'), stats)
    assert constituted == "abckulya"
    assert diplomatic == "adroṇabṃckulya"


def test_abbr_and_expan_kept():
    from collections import Counter
    stats = Counter()
    constituted, diplomatic = extract(edition(
        '<expan><abbr>saṁ</abbr><ex>vatsare</ex></expan> <abbr>ca</abbr>'),
        stats)
    assert constituted == "saṁvatsare ca"
    assert diplomatic == "saṁvatsare ca"
    assert stats["abbr"] == 2


def test_break_elements_and_notes_skipped():
    from collections import Counter
    stats = Counter()
    constituted, _ = extract(edition(
        'a<lb n="1"/>b<note>editor note</note>c<g type="mangala"/>d'), stats)
    assert constituted == "a b c d"


def test_normalise_collapses_adjacent_gaps():
    assert normalise(" a  # #  b\n# c ") == "a # b # c"


CORPUS = PROJECT_ROOT / "data" / "sanskrit" / "sanskrit_corpus.jsonl"


@pytest.mark.skipif(not CORPUS.exists(), reason="corpus not built yet")
def test_split_has_no_group_in_two_splits():
    rows = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
    required = {"id", "source", "text", "language", "metadata", "group_id",
                "split"}
    assert rows, "corpus is empty"
    for row in rows:
        assert required.issubset(row.keys())
        assert row["split"] in {"train", "valid", "test"}
    split_of_group = {}
    for row in rows:
        previous = split_of_group.setdefault(row["group_id"], row["split"])
        assert previous == row["split"], (
            f"group {row['group_id']} appears in {previous} and {row['split']}")
    assert {"train", "valid", "test"} == {row["split"] for row in rows}
