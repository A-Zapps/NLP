# Data Licenses and Attribution

All license terms, identifiers, and citations below are taken directly from
`README.md` (sections *Data download* and *Licenses and citations*). Nothing
beyond what is recorded in `README.md` is claimed here, and this file is not
legal advice.

## Derived data notice (CC BY-SA 4.0)

Derived datasets and processed files produced from **EDH** (via LED),
**Siddham**, or **DHARMA** include or derive from material under **CC BY-SA
4.0** (for DHARMA, the stricter in-file CC BY-SA 4.0 is treated as governing
over the repository `LICENCE.txt` CC BY 4.0). Accordingly, derived data built
from those sources must preserve attribution and are treated under **CC BY-SA
4.0**.

## Datasets and code

### Aeneas

- **Citation:** Assael, Y., Sommerschield, T., Cooley, A., Pavlopoulos, J.,
  Shillingford, B., Herms, B., Suresh, P., Maynard, B., Grayston, J.,
  Wulgaert, R., Prag, J., Mullen, A., & Mohamed, S. (2025). *Contextualising
  ancient texts with generative neural networks.* Nature, 643(8073).
- **Code:** `https://github.com/google-deepmind/predictingthepast`
  (**Apache 2.0**; other materials **CC BY 4.0**).

### LED (Latin Epigraphic Dataset) / EDH

- **Source:** Distributed with `predictingthepast`.
- **Compiled from:**
  - **EDR** — **CC BY 4.0**, Zenodo `3575495`
  - **EDH** — **CC BY-SA 4.0**, Zenodo `3575155`
  - **EDCS_ETL** — **CC BY 4.0**, Zenodo `7072337`
- **License note:** LED contains modified **EDH** data under **CC BY-SA 4.0**.

### Siddham

- **Citation:** Balogh, D. (2019). *Siddham Epigraphic Archive - Texts in
  EpiDoc* [Data set, version `20190221`]. Zenodo.
  `https://doi.org/10.5281/zenodo.2574901`
- **License:** **CC BY-SA 4.0**.
- **MD5 recorded in `README.md`:** `741d7331e6bdf2c58fefc26e5bfb6f59`.

### DHARMA

- **Source:** ERC-funded DHARMA project, GitHub organisation `erc-dharma`:
  - `tfb-maitraka-epigraphy` (commit `b7a8ff33acb59c187b05c10e0f99a5a83fa7e116`)
  - `tfa-sii-epigraphy` (commit `ee6061138af736912ef91f1cfa5e7829999fd848`)
  - `tfb-licchavi-epigraphy` (commit `10d40ca26784d450537e01dc040cf9bb68293783`)
    was inspected and excluded (1 XML, 0 edition divs).
- **License discrepancy:** DHARMA XML headers state **CC BY-SA 4.0** while the
  repository `LICENCE.txt` states **CC BY 4.0**. Both are recorded per record,
  and downstream use treats the stricter **CC BY-SA 4.0** as governing.
