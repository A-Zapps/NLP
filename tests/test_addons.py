"""Tests for Layer 7 add-ons: predicted_sentence, province_to_country, religion."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import addons  # noqa: E402


def test_predicted_sentence_brackets_restored_spans():
    sentence = addons.predicted_sentence(
        "dis ?????? sacrum", "dis manibus sacrum")
    assert "approximate" in sentence.lower()
    assert "[manibus]" in sentence
    assert sentence.endswith("dis [manibus] sacrum")

    # Unknown-length marker '#' in the middle and known-length at the end.
    sentence2 = addons.predicted_sentence(
        "dis # sacrum ???", "dis manibus sacrum iom")
    assert "[manibus]" in sentence2 and "[iom]" in sentence2

    # No gap marker: the restored text is shown unchanged after the prefix.
    assert addons.predicted_sentence("dis manibus", "dis manibus") == \
        "Approximate restored text: dis manibus"
    try:
        addons.predicted_sentence("abc", "")
    except ValueError:
        pass
    else:
        raise AssertionError("empty top_restoration must raise ValueError")


def test_province_to_country_table_complete_and_flagged():
    table = addons.province_to_country()
    assert len(table) == 62
    assert all(row["approximate"] is True and "approximate" in row["message"]
               for row in table.values())
    statuses = {row["status"] for row in table.values()}
    assert statuses == {"clear", "ambiguous"}
    # Multi-country provinces must be marked ambiguous.
    assert table["Roma"]["status"] == "ambiguous"
    assert table["Africa Proconsularis"]["status"] == "ambiguous"
    assert table["Aegyptus"]["modern_country"] == "Egypt"
    assert table["Aegyptus"]["status"] == "clear"
    single = addons.province_to_country("Aegyptus")
    assert single["approximate"] is True and single["province"] == "Aegyptus"
    try:
        addons.province_to_country("Atlantis")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown province must raise KeyError")


def test_religion_keyword_rules_are_transparent_and_approximate():
    latin = addons.religion("DIS MANIBVS SACRVM")
    assert latin["religion"] == "Traditional Roman"
    assert latin["approximate"] is True and "approximate" in latin["caveat"]
    assert latin["matched_keywords"]

    christian = addons.religion("bene merenti in pace qui vixit annos xx")
    assert christian["religion"] == "Christian"
    assert christian["approximate"] is True

    jewish = addons.religion("iudaeis qui in synagoga sua")
    assert jewish["religion"] == "Jewish"

    mithraic = addons.religion("soli invicto mithrae")
    assert mithraic["religion"] == "Mithraic"

    isiac = addons.religion("isidi serapi sacrum")
    assert isiac["religion"] == "Isiac"

    unknown = addons.religion("vixit annis viginti fecit mater filio")
    assert unknown["religion"] == "Unclear / not identifiable"
    assert unknown["approximate"] is True and unknown["matched_keywords"] == []


def test_religion_validation_dataset_and_scores():
    labels_path = PROJECT_ROOT / "data" / "religion_validation_50.csv"
    rows, summary = addons.validate_religion(labels_path)
    assert len(rows) == 50
    overall = next(row for row in summary if row["label"] == "overall")
    assert overall["n_hand"] == 50
    accuracy = overall["correct"] / 50
    assert accuracy >= 0.9  # transparent rules should agree on most labels
    assert all(row["predicted_label"] in {
        "Traditional Roman", "Christian", "Jewish", "Mithraic", "Isiac",
        addons.UNIDENTIFIED} for row in rows)
