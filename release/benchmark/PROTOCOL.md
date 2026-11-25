# ViHoRec public evaluation protocol

This is the frozen protocol for the revised release. Scripts that search a
hyper-parameter must read `val.csv`; `test.csv` is scored once.

## Task name

**Short-history / temporal leave-one-out recommendation.**

It is not a strict user-cold-start protocol. Eligible users have at least four
interactions in the cleaned corpus. After the last and second-last reviews are
held out, every evaluated user still has at least two training interactions.
The shortest test bucket is therefore train-history length **2**, not 0.

The full corpus *is* cold-start dominated as a **dataset property**: most
reviewer keys have a single interaction and are excluded from this split.
That fact belongs in the characterization table, not in the name of the
benchmark.

## Fold assignment (per user, chronological)

| Fold | Assignment | File |
|---|---|---|
| train | all interactions except the last two | `train.csv` |
| val | second-last interaction | `val.csv` |
| test | last interaction | `test.csv` |

Ordering is per user, not a global calendar cut. One user's training review
can be later than another user's test review. Identifiers are remapped to
contiguous integers in `user_map.csv` / `item_map.csv`.

Current counts (see `split_config.json`):

- 798 users × 535 hotels
- 8,645 train / 798 val / 798 test
- train-history min / median / max = 2 / 5 / 208
- 183 users have exactly two training interactions
- sparsity 97.60%

## Single evaluation protocol (release v2.0)

Every number in the comparable tables follows this box. Anything else is a
reference number and is reported separately, without a significance test.

| Element | Setting |
|---|---|
| Training data | `train.csv` only |
| Validation | `val.csv`; selects hyper-parameters, early-stopping epoch, checkpoint; never a training label |
| Test-time history | the key's training interactions only; the validation interaction is **not** appended |
| Candidates | all 535 hotels in `item_map.csv` minus the key's training hotels; full ranking, no sampled negatives |
| Test fold | scored once |
| Metrics | per-key Recall@10, NDCG@10, MRR; bootstrap 95% CI; paired Wilcoxon vs UserKNN |

Generative models (TIGER, LETTER, RPG) keep their Cornac training recipe and
checkpoint selection, but are scored at test time with exact full-catalogue
likelihoods (`scoring="exact"`) so that they rank the same candidate set
(`scripts/run_cornac_harmonized.py`). The earlier Cornac leave-last-out numbers
(validation item in the test prefix, no mask, beam scoring) are kept only as
reference values.

## Candidates, repeated visits, same-day ties

- The validation hotel is not in the training matrix, so it stays a candidate
  at test time unless the key also visited it earlier.
- Exact duplicate tuples were removed in quality control. Other repeats (same
  key and hotel on another date, or same date with another rating) are
  separate rows. 290 of 798 keys contain a repeated hotel.
- For 74 keys (9.3%) the test hotel already appears in their training
  interactions. Masking makes these unreachable, so attainable Recall@10 is at
  most 724/798 = 0.907 for every comparable model.
- Dates are calendar days. Same-day interactions of one key are ordered by
  `itemID` (deterministic, not the true within-day order). This decides the
  holdout assignment for 9 keys (2 test/val, 7 val/last-train).

## Strict reviewer-key pool (`strict_identity/`)

Sensitivity split: keys whose display name has at least two
tokens and no same-day multi-city event, then the same min-k = 4 rule
(481 keys, 396 hotels). Produced by `scripts/strict_identity_benchmark.py`;
results in `strict_identity/RESULTS.md`. It is not a set of verified persons.

## Seeds

Closed-form models are deterministic. Random and BPR-MF average seeds 0, 1, 2.
Neural models use seed 42; SASRec and SSE-PT are also run with seeds 42-46
(`seed_repeats.md`).

## Relevance (I10)

The task is implicit next-item ranking. For a user, the single relevant item
is the hotel they reviewed next, **regardless of the numeric score**. Every
crawled rating is a positive (Cornac `rating_threshold = 0.5`). A 3/10 visit
counts the same as a 10/10 visit: the signal is the visit.

A sensitivity variant that keeps only holdouts rated ≥ 7 lives in
`relevance_ge_7/` (train unchanged; 506 val / 512 test users remain). Do not
overwrite the canonical files with that ablation.

## What must not happen

- Selecting λ, `(α_min, n0, τ)`, EASE λ, or neural hyper-parameters on `test.csv`
- Calling the min-k = 4 protocol a cold-start benchmark
- Quoting submitted Adaptive Recall@10 0.1388 / 0.141 or `adaptive_hybrid_results.md` from the two-way run (the val-tuned file now matches `baseline_ci.md`)

## Statistics (Phase 3)

Primary claims use per-key Recall@10 and NDCG@10. Uncertainty is a percentile
bootstrap 95% CI over reviewer keys (10,000 resamples). Model comparisons are
paired Wilcoxon signed-rank tests on per-key Recall@10 (ties dropped). The
pairing unit is the reviewer key: leave-one-out ranking scores are bounded and
zero-inflated, so a Gaussian t-test is the wrong default. History-bucket tests
(`bucket_tests.md`) add a paired bootstrap CI per bucket and Holm correction
across the four buckets.

"User" in file and column names (`userID`, `user_map.csv`) means reviewer key:
an HMAC of a display name, not a person.
