# Sanskrit duplicate-grouping proposal (Layer 8)

Status: **awaiting user confirmation** before the group-wise split and
`data/sanskrit/sanskrit_corpus.jsonl` are written.

## Proposed rule

Two texts are placed in the same group (union-find, transitive) when:

1. **Copy-marker title rule** — the raw titles differ but become equal
   after stripping trailing copy markers (`primary copy`, `secondary copy`,
   `duplicate`, `primary (...)`, `secondary (...)`).
   This catches physically copied inscriptions whose surviving text differs
   a lot because one copy is fragmentary: e.g. `siddham:IN00019`
   (primary, north column) vs `siddham:IN00020` (duplicate, south column)
   have character 5-gram Jaccard only 0.058.
2. **Near-duplicate text rule** — character 5-gram Jaccard >= 0.5 on the
   constituted text with `#` gap markers removed.
   Threshold justification (measured on the 518 parsed texts): only 6
   un-deduplicated pairs score >= 0.7, 17 pairs in total score >= 0.5
   (0.50–0.75), and the next band is 191 pairs at 0.30–0.50 which are
   ordinary formulaic parallels between different charters/plates.
   A threshold of 0.5 merges 10 groups covering 25 of 518 texts.

Deliberately NOT merged: distinct inscriptions that share a generic title
(three different `Kisipidi Stone Inscription` texts) or that are different
donations in the same formulaic tradition (the 191 pairs at 0.30–0.50).

## Resulting grouping

- 518 unique parsed texts -> **503 groups**
- 10 multi-text groups covering 25 texts (largest group: 4 texts)
- 493 singleton groups

## 10 example groups

### Group 1 — `g_dharma_tfb-maitraka-epigraphy_DHARMA_INSMaitraka00067.xml` (4 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00067.xml` | L. D. Institute plates of Dhruvasena II, [Valabhī] year 319, Mārgaśira śu 13 | svasta vijayaskandhāvārāc chivabhāgapuravāsakāt prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasampannamaṇḍalābhogasaṁsaktaprahāraśatalabdhapratāpā pra tāpopanata |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00071.xml` | Nogawa plates of Dhruvasena II, [Valabhī] year 320, Bhadrapada ba. 5 | svasti valabhītaḥ prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasampannamaṇḍalābhogasaṁsaktaprahāra śatalabdhapratāpāt pratāpopanatadānamānārjjavopārjjitānurāgād |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00072.xml` | Nogawa plates of Dhruvasena II, [Valabhī] year 321, Caitra ba. 3 | svasti vijayaskandhāvārād vaitapallīvāsakāt prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasampannamaṇḍalābhoga saṁsaktaprahāraśatalabdhapratāpāt pratāpopanatadān |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00073.xml` | Malila plates of Dhruvasena II, [Valabhī] year 323, Āṣāḍha śu. 5 | svasti valabhītaḥ prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasaṁpannamaṇḍalābhogasaṁsaktaprahāraśatalabdhapratāpāt pra tāpopanatadānamānārjjavopārjjitānurāgād |

### Group 2 — `g_siddham_IN00135` (3 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `siddham:IN00135` | Badva Yūpa Inscription of Balavardhana | siddhaṃ/ kritehi 200 90 5 phalguṇa-śuklasya pañce di śri-mahā-senāpateḥ mokhareḥ bala-puttrasya balavarddhanasya yūpaḥ/ tri-rāttra-saṃmitasya dakṣiṇyaṃ gavāṃ sa |
| `siddham:IN00136` | Badva Yūpa Inscription of Somadeva | siddhaṃ/ kritehi 200 90 5 phalguṇa-śuklasya pañce di śri-mahā-senāpateḥ mokhareḥ bala-puttrasya somadevasya yūpaḥ/ tri-rāttra-saṃmitasya dakṣiṇyaṃ gavāṃ sahaṣra |
| `siddham:IN00137` | Badva Yūpa Inscription of Balasiṃha | kritehi 200 90 5 phalguṇa-śuklasya pañce di śri-mahā-senāpateḥ mokhareḥ bala-puttrasya balasiṃhasya yūpaḥ/ tri-rāttra-saṃmitasya dakṣiṇyaṃ gavāṃ sahaṣraM/ |

### Group 3 — `g_siddham_IN00144` (3 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `siddham:IN00144` | Asirgadh Seal Inscription of Śarvavarman | catus-samudrātikkrānta-kīrttiḥ pratāpānurāgopanatānya-rājo varṇṇāśrama-vyavastḥā pana-pravṛtta-cakkraś cakkradhara iva prajānām artti-haraḥ śrī-mahārāja-harivar |
| `siddham:IN00145` | Nalanda Intact Seal Inscription of Śarvavarman | catus-samudrātikkrānta-kīrttiḥ pratāpānurāgopanatānya-rājo varṇṇāśrama-vyavastḥā pana-pravṛtta-cakkraś cakkradhara iva prajānām artti-haraḥ śrī-mahārāja-harivar |
| `siddham:IN00146` | Nalanda Broken Seal Inscription of Śarvavarman | catus-samudrātikkrānta-kīrttiḥ pratāpānurāpanatānya-rājo varṇṇāśrama-vyavastḥā pana-pravṛtta-cakkraś cakkradhara iva prajāām artti-haraḥ śrī-mahārāja-harivarmmā |

### Group 4 — `g_dharma_tfb-maitraka-epigraphy_DHARMA_INSMaitraka00080.xml` (3 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00080.xml` | Peḍhapadra grant of Dhruvasena III, [Valabhī] year 333, Bhādrapada ba. 10 | svasti vijayaskandhāvārāT ṭakavāsakāT prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasaṁpannamaṇḍalābhogasaṁsaktaprahāra śatalabdhapratāpāt pratāpopanatadānamānār |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00081.xml` | Kapadvanj plates of Dhruvasena III, [Valabhī] year 334, Māgha śu. 9 | svasti vijayaskandhāvārāT sirisimmiṇikāvāsakāT prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasaṁpannamaṇḍalābhogasaṁsaktaprahāraśata labdhapratāpāt pratāpopanata |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00083.xml` | Alina plates of Kharagraha II, [Valabhī] year 337, Āṣāḍha ba. 5 | svasti vijayaskandhāvārāT pūlṇḍakavāsakā prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasaṁpannamaṇḍalābhogasaṁsaktapraraśatalabdhapratā pāt pratāpopanatadānanārj |

### Group 5 — `g_siddham_IN00053` (2 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `siddham:IN00053` | Nalanda Seal Legend 1 of Kumāragupta II | savva-rjocchttuf pṛthivyām apratirathasya mahārāja-śrī-gupta-prapauttrasya maārja-śrī-ghaotkaau rājādhirāja-śī-candragupta-puttrasya licchavi-dauhittrasya mahād |
| `siddham:IN00054` | Nalanda Seal Legend 2 of Kumāragupta II | sarvva-rājocchettuf pṛthivyām apratirathasya mahārāja-śrī-gupta-prapauttrasya maārja-śrī-ghaotkaau rājādhirāja-śī-candragupta-puttrasya licchavi-dauhittrasya ma |

### Group 6 — `g_siddham_IN00094` (2 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `siddham:IN00094` | Sondhni Pillar Inscription of Yaśodharman, Primary Copy | vepante yasya bhīma-stanita-bhaya-samudbhrānta-daityā digantāḥ śṛṅgāghātaiḥ sumeror vvghaṭita-dṛṣadaḥ kandarā yaḥ karoti/ Ukṣāṇaṃ taṃ dadhānaḥ kṣitidhara-tanayā |
| `siddham:IN00095` | Sondhni Pillar Inscription of Yaśodharman, Secondary Copy | vepante yasya īya-sarnta-aiyā ditāḥ śṛṅgāghātaiḥ sumerovghaṭita-dṛṣadaḥ kandarā yaḥ karoti/ Ukṣāṇaṃ taṃ dadhānaḥ kṣitidhara-tanayā-daāṅgulāṅkaṃ drāghiṣṭhaḥ śūla |

### Group 7 — `g_siddham_IN02005` (2 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `siddham:IN02005` | Tilaganga Trivikrama Image of Mānadeva Inscription | saṃvaT 300 80 9 vaiśākha-śukla-diva 2 mātuḥ śrī-rājyavatyā hita-kṛta-manasaḥ sarvvadā puṇya-vṛddhyai rājā śrī-mānadevaḥ śubha-vimala-matiḥ pātra-dānāmbu-varṣī l |
| `siddham:IN02006` | Lajampat Trivikrama Pedestal of Mānadeva Inscription | oṃ saṃvaT 300 80 9 vaiśākha śukla diva 2 mātuḥ śrī-rājyavatyā hita-kṛta-manasaḥ sarvvadā puṇya-vṛddhyai rājā śrī-mānadevaḥ śubha-vimala-matiḥ pātra-dānāmbu-varṣ |

### Group 8 — `g_dharma_tfb-maitraka-epigraphy_DHARMA_INSMaitraka00004.xml` (2 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00004.xml` | ‘Cambay’ plate of Dhruvasena I, [Valabhī] year 206, Āśvayuja śu. 3 (only plate 2) | rṇṇavakṣitisaritparvvatasthitisamaklīnaṁ putrapotrānvayabhojyaṁ bali caruvaiśvadevādyānāṁ kriyāṇāṁ samutsarppaṇārtthaṁ siṁhapuravāstavyabrāhmaṇarogghamitrāya vr |
| `dharma:tfb-maitraka-epigraphy:Maitraka_04_furui_2019_09_20` | ‘Cambay’ Plate of Dhruvasena I, [Valabhī] year 206, Āśvayuja śu. 3 | rṇṇavakṣitisaritparvvatasthitisamaklīnaṁ putrapautrānvayabhojyaṁ bali caruvaiśvadevādyānāṁ kriyāṇāṁ samutsarppaṇārtthaṁ siṁhapuravāstavyabrāhmaṇarogghamitrāya v |

### Group 9 — `g_dharma_tfb-maitraka-epigraphy_DHARMA_INSMaitraka00066.xml` (2 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00066.xml` | Amreli plates of Dhruvasena II, [Valabhī] year 317, Śrāvaṇa śu 3 | svasti valabhītaḥ prasabhapraṇatāmitrāṇā maitrakāṇām atulabalasampannamaṇḍalābhogasaṁsaktapra haśtalabdhapratāpāt pratāpopanatadānamānārjjavopārjjitānurāgād anu |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00070.xml` | Bhamodra Mohota plates of Dhruvasena II, [Valabhī] year 320, Āṣāḍha śu. 1 | svasti vijayavalabhītaḥ prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasampannamaṇḍalābhogasaṁsaktapraraśata labdhapratāpāt pratāpopanatadānamānārjjavopārjjitānur |

### Group 10 — `g_dharma_tfb-maitraka-epigraphy_DHARMA_INSMaitraka00075.xml` (2 texts)

| id | title | text preview |
| :--- | :--- | :--- |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00075.xml` | Valabhipur plates of Dharasena IV, [Valabhī] year 326, Āṣāḍha śu. 10 | svasti valabhītaḥ prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasampannamaṇḍalābhogasaṁsaktaprahāraśatalabdhapra tāpāt pratāpopanatadānamānārjjavopārjjitānurāgād |
| `dharma:tfb-maitraka-epigraphy:DHARMA_INSMaitraka00077.xml` | Kheda plates of Dharasena IV, [Valabhī] year 330, dvi-Mārgaśira śu. 2 | svasti vijayaskandhāvārād bharukacchavāsakāt prasabhapraṇatāmitrāṇāṁ maitrakāṇām atulabalasampannama ṇḍalābhogasaṁsaktaprahāraśatalabdhapratāpāt pratāpopanatadā |

## If confirmed

Running `python sanskrit/group_and_split.py --confirm --seed 42` will:

- write `data/sanskrit/sanskrit_corpus.jsonl` with exactly
  `id, source, text, language, metadata, group_id, split`;
- assign a seeded 80/10/10 split **by group** (seed 42);
- write `results/sanskrit/sanskrit_split_summary.json` including the
  leakage check `groups_in_multiple_splits` (must be empty).
