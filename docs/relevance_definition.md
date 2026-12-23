# Relevant parallel definition (Layer 6 retrieval evaluation)

This definition was confirmed with the user before coding Layer 6:
**"Same province + overlapping dates (Recommended)"**, and candidates come
from the **training pool only (Recommended)**.

## Rule

A candidate inscription `c` is a **relevant parallel** of a query inscription `q` iff:

1. `c.region_sub == q.region_sub` (same non-null province label; the model's
   62-way `region_sub` classes), **and**
2. their inscribed date intervals overlap (inclusive):
   `c.date_min <= q.date_max` **and** `q.date_min <= c.date_max`.
   The candidate must have non-null dates with `c.date_min <= c.date_max`
   (19 inverted-date records in `led.json` are therefore never relevant).

Records missing `region_sub`, `date_min`, or `date_max` are not relevant.
`region_sub` is compared raw; in `led.json` the 62 distinct values already
equal the model's 62 class names (verified: `region_name_filter` changes none
of them).

## Query sample

`evaluation/query_sampling.py::select_eval_queries` draws a deterministic
seeded sample (`--sample-size 100`, `--seed 42`) from held-out test
inscriptions (`id % 10 == 3`, the official split rule documented in
`docs/schema_report.md`), keeping only records with:

- non-null `region_sub`;
- model-valid dates: both present, `date_min <= date_max`,
  `-800 <= date_min` and `date_max < 800` (same rule as
  `train/dataloader.py` lines 464-468);
- no existing corpus gap markers (`#`, `-`, `_`);
- normalised text length accepted by Aeneas (`25 <= len < 768`).

There are 6,451 eligible held-out records; the seeded sample is 100 of them.
The same sample is used by `evaluation/attribution_eval.py`.

## Candidate pool and query exclusion

- **Aeneas**: `backend.aeneas_api.retrieve_ids(..., include_test=False,
  exclude_id=query_id)` searches `retrieval['emb_k']`, which contains 144,196
  training ids (`k % 10 not in {3, 4}`) — the official training retrieval pool.
- **TF-IDF**: `baselines/tfidf_retrieval.py` index built only on the training
  split (`id % 10 not in {3, 4}`, 144,265 records). During evaluation, scores
  of the 69 training records that lack an Aeneas embedding are masked out so
  both systems rank exactly the same 144,196 candidates.
- Queries are held-out test ids (`id % 10 == 3`), so they are never in the
  pool; additionally both systems explicitly remove the query's own id from
  results (`exclude_id` for Aeneas, index masking for TF-IDF), satisfying the
  "retrieval must exclude query itself" rule.
- Queries with zero relevant candidates in the pool are excluded from the
  metric denominators and counted in the run log.

## Metrics

For each system and each k in {1, 5, 10, 20}, averaged over evaluated queries:

- **recall@k** = `|relevant ∩ top_k| / |all relevant in pool|` (mean over queries)
- **hit@k** = 1 if at least one relevant candidate is in top_k, else 0
- **precision@k** = `|relevant ∩ top_k| / k`

Because the relevance proxy is broad (median ~1,000 relevant training
candidates per query), `hit@k` is near ceiling and `recall@k` values are
small in absolute terms; compare systems relatively and alongside
`precision@k`.

## Period breakdown

Period bins use the query's date-range midpoint `(date_min + date_max) / 2`:

| Period label | Midpoint rule |
| :--- | :--- |
| `Republican & Early Empire (<=96)` | midpoint <= 96 |
| `High Empire (97-192)` | 97 <= midpoint <= 192 |
| `Crisis & Severan (193-284)` | 193 <= midpoint <= 284 |
| `Late Antiquity & later (>=285)` | midpoint >= 285 |

Region breakdown uses the query's `region_sub` province label.
