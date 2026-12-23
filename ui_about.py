"""About page for the Streamlit app (Layer 12)."""

import streamlit as st

from ui_common import PROJECT_ROOT, load_csv  # noqa: F401


def _format_metric(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if number != number else f"{number:.3f}"


def _detection_accuracy_table():
    """Read held-out detection results from results/language_detection.csv."""
    frame = load_csv("language_detection.csv")
    lines = [
        "| Method | True language | n | Accuracy | Uncertain share | "
        "Decided accuracy |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    method_labels = {
        "rule_only": "Character rule only",
        "final": "Final detector (rule + n-gram)",
    }
    for _, row in frame[frame["length_bucket"] == "all"].iterrows():
        lines.append(
            f"| {method_labels.get(row['method'], row['method'])} | "
            f"{str(row['true_language']).capitalize()} | "
            f"{int(row['n'])} | {_format_metric(row['accuracy'])} | "
            f"{_format_metric(row['uncertain_share'])} | "
            f"{_format_metric(row['decided_accuracy'])} |")
    return "\n".join(lines)


def render():
    st.title("About this project")
    st.caption(
        "Trade-Settlement-style student reference project: Latin inscription "
        "restoration and attribution with DeepMind Aeneas, a classical "
        "character n-gram baseline, and a small Sanskrit baseline.")

    st.header("Method")
    st.markdown(
        """
**Latin pipeline (Aeneas).** The official DeepMind Aeneas checkpoint,
dataset and retrieval embeddings are loaded once per process through the
Layer 3 wrapper (`backend/aeneas_api.py`, `backend/model_loader.py`). Given a
damaged Latin text with `?` (known-length gap) and/or `#` (unknown-length
gap), the pipeline:
1. **restores** up to the top 3 candidate texts (beam search, `beam_width=3`,
   unknown-length cap 20 characters) with the Aeneas restoration API;
2. **attributes** the restored text to one of Aeneas's 62 `region_sub`
   provinces and to a date (expected value of the 160-bin date softmax, plus
   the argmax mode year);
3. **retrieves parallels** from the training pool only (`include_test=False`).
`backend/pipeline.py` combines those calls with the Layer 7 add-ons:
**country** and **province** come from a reviewable province-to-modern-country
lookup table; **religion** comes from transparent regex keyword rules; the
**predicted sentence** brackets restored spans in `[square brackets]`.

**Baselines.** A classical interpolated character n-gram (orders 3-6, order 5
selected) is trained only on the training split and is never told the true
unknown gap length. TF-IDF char 3-5 retrieval is compared with Aeneas
embeddings on the identical candidate pool. Sanskrit uses **our own**
character n-gram model trained only on the grouped Sanskrit training split -
it is **NOT Aeneas** and is labelled that way in every result.

**Optional Sanskrit mode.** Restoration only; country, religion, province,
date and parallels are not available because there is no Sanskrit attribution
model here.

**Automatic detection.** On Page 1 the gap type and language are detected
from the text (`backend/detect.py`). Gap-type detection reuses the pipeline
validators: `?` runs mean a known-length gap, `#` an unknown-length gap, and
mixed markers or other unsupported symbols are rejected as invalid. For
language, Sanskrit transliteration characters (for example `ā ī ū ṛ ṣ ṭ ḍ ṇ ṃ
ḥ ś`) indicate Sanskrit, Latin-only `q`/`z` indicate Latin, and shared-
character plain-ASCII text uses a character trigram log-likelihood ratio
trained only on the train splits; short text, unseen characters or weak
evidence returns `uncertain` instead of guessing.
"""
    )
    st.markdown(
        "**Language detection accuracy (held-out benchmark texts, read from "
        "`results/language_detection.csv`).**\n\n"
        + _detection_accuracy_table()
    )
    st.caption(
        "Evaluated on damaged held-out texts from the Layer 4 Latin benchmark "
        "(1,000 instances from 100 held-out ids) and the Layer 9 Sanskrit "
        "benchmark (250 instances from 25 held-out texts), broken down by text "
        "length in the CSV.")

    st.header("Limitations")
    st.markdown(
        """
- **Country, religion, province and date are approximate.** They are derived
  from a machine-learning prediction or simple keyword rules, not a scholarly
  verdict. Religion keyword rules are not a classification; the existing
  50-text validation was labelled by the same analyst who wrote the rules and
  is **not independent** (a fresh hand-labelled set is provided for a real
  check).
- **Restoration is not a critical edition.** Aeneas outputs are model
  suggestions; unknown-length restorations are capped at 20 characters and
  the benchmark uses greedy beam search (`beam_width=1`), which is
  conservative. A small beam-width check (3 and 5) is reported separately.
- **Whole-text CER depends on text length.** Sanskrit benchmark texts are far
  longer than the Latin ones, so whole-text CER is not comparable across
  languages; gap-span CER is reported for Sanskrit within-language. The
  Sanskrit benchmark has only 25 held-out texts per cell and its optional
  neural model and literary-Sanskrit pretraining were not run.
- **Small evaluation samples.** Attribution and retrieval are evaluated on
  seeded samples of 100 and 300 eligible held-out inscriptions, not a random
  sample of all inscriptions. Retrieval relevance is a proxy (same province
  and overlapping date range), which labels thousands of candidates as
  relevant per query; recall@k is therefore tiny and kept in CSV only.
- **Period slices are small and descriptive.** Only dated, in-range held-out
  inscriptions enter the period chart; undated texts are excluded. Gap
  position buckets are unbalanced and correlated within inscriptions.
- **No Sanskrit claim against Aeneas.** No Aeneas inference exists for
  Sanskrit in this project.
- **Automatic language detection is a heuristic, not a philological test.**
  It was evaluated only on damaged Latin and Sanskrit benchmark texts, which
  contain strong script/diacritic and n-gram cues; it does not cover other
  languages or scripts, and short or ambiguous plain-ASCII text returns
  `uncertain` and asks you to choose the language. The character rule alone
  catches Sanskrit diacritics but leaves much plain-ASCII Latin uncertain;
  the train-only trigram classifier resolves most of those, with per-length
  results in `results/language_detection.csv`.
"""
    )

    st.header("Dataset licenses")
    st.markdown(
        """
- **Aeneas code and LED (Latin Epigraphic Dataset).** DeepMind
  `predictingthepast` code is Apache 2.0; other materials are CC BY 4.0. The
  Aeneas Latin dataset (`led.json`) is built from EDR (CC BY 4.0, Zenodo
  3575495), EDH (CC BY-SA 4.0, Zenodo 3575155) and EDCS_ETL (CC BY 4.0,
  Zenodo 7072337); it contains modified EDH data under CC BY-SA 4.0, so the
  stricter CC BY-SA 4.0 terms apply to that portion.
- **Siddham.** Zenodo record 2574901, DOI `10.5281/zenodo.2574901`, version
  `20190221`, creator Daniel Balogh (British Museum). License: **CC BY-SA
  4.0**.
- **DHARMA.** GitHub organisation `erc-dharma`, repositories
  `tfb-maitraka-epigraphy` (commit `b7a8ff33acb59c187b05c10e0f99a5a83fa7e116`)
  and `tfa-sii-epigraphy` (commit `ee6061138af736912ef91f1cfa5e7829999fd848`).
  The XML headers state **CC BY-SA 4.0** while the repository `LICENCE.txt`
  states CC BY 4.0; both are recorded per record and downstream use treats
  the stricter **CC BY-SA 4.0** as governing.
- Place/date metadata for Siddham could not be recovered (no metadata
  spreadsheet in the verified Zenodo record); those fields remain null in the
  Sanskrit corpus. See `docs/sanskrit_data_card.md`.
"""
    )

    st.header("Citations")
    st.markdown(
        """
- **Aeneas paper:** Assael, Y., Sommerschield, T., Cooley, A., Pavlopoulos,
  J., Shillingford, B., Herms, B., Suresh, P., Maynard, B., Grayston, J.,
  Wulgaert, R., Prag, J., Mullen, A., & Mohamed, S. (2025). *Contextualising
  ancient texts with generative neural networks.* Nature, 643(8073). Code:
  `https://github.com/google-deepmind/predictingthepast`.
- **LED (Latin Epigraphic Dataset):** the Aeneas Latin dataset distributed
  with `predictingthepast` (`led.json`), compiled from EDR (Panciera et al.,
  2019, Zenodo), EDH (Cowey et al., 2019, Zenodo) and EDCS_ETL (Hermankova,
  2022, Zenodo); see the Aeneas README for the full dataset references.
- **Siddham:** Balogh, D. (2019). *Siddham Texts Archive* [Data set, version
  20190221]. Zenodo. `https://doi.org/10.5281/zenodo.2574901` (CC BY-SA 4.0).
- **DHARMA:** ERC-funded DHARMA project, GitHub organisation `erc-dharma`,
  `tfb-maitraka-epigraphy` and `tfa-sii-epigraphy` repositories (commits
  recorded in `docs/sanskrit_data_card.md`).
"""
    )

    st.caption(
        "Full details: `docs/schema_report.md`, `docs/relevance_definition.md`, "
        "`docs/religion_validation_protocol.md`, `docs/sanskrit_data_card.md`, "
        "`docs/sanskrit_model_report.md`, `docs/layer7b_fixes.md`.")
