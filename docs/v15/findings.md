# V15 ladder: findings

Written 2026-12-21. The pre-specified plan and its deviations are in `docs/v15/evaluation_plan.md`. All numbers are the mean over seeds 0–2 unless stated; intervals are 95% paired cluster-bootstrap intervals over units.

## Experiments

| Label | Training sources | Training jobs (seed 0 / 1 / 2) |
|---|---|---|
| S1 | Brazil district surveillance with explicit zeros | 199950 / 199954 / 199958 |
| S2 | S1 + first-level surveillance with explicit zeros (BOL, VEN, NIC, HND, DOM; ECU and MEX 2013) | 199960 / 199962 / 199964 |
| S3 | S1 + district positive-only surveillance (COL, PER, ARG) | 199952 / 199956 / 199941 |
| S4 | All sources except Panama | 199966 / 199968 / 199970 |
| E1 | S1 with Brazil zeros up to `--val_end` censored (zero-truncated) | 199943 / 199945 / 199947 |

Test A: March 2020–2021. Test B: 2022–2024. All 15 trainings exited 0.

## Main findings

1. **Adding a country helps that country.** S2 and S3 improve the countries they add, in both test periods (`outputs/v15_eval/country_tables.md`). For example, in Test B:
   - S2 cuts Nicaragua RMSLE from 2.84 to 1.57 and its log score from 21.4 to 8.1;
   - S3 cuts Peru RMSLE from 1.90 to 1.56 and raises Colombia's district ranking from 0.37 to 0.58.
2. **S2-type data transfers to a new country; S3-type data mostly does not.**
   - The Dominican Republic contributes no training data to any experiment.
     - On its 2012–2013 data, S2 lowers the NB log score from 2.78 to 2.32 and raises the district ranking from 0.46 to 0.75.
     - S4 gives 2.31 and 0.73.
   - S3 gives a smaller gain there (2.63, 0.56).
   - On Honduras, S3's one fair unseen comparison, S3 matches S1 (log score 3.00 vs 3.09, ranking 0.87 vs 0.85).
   - S3 shows some neighbour transfer in Test A, raising Paraguay's district ranking from 0.00 to 0.37.
   - This is a test in a new place, not a new time: these years were training or validation years for the other countries.
3. **Brazil does not change.** Brazil's scores are about the same in every ladder step, so the extra countries do not cost Brazil anything, and do not help it either.
4. **No benefit in Panama.** Panama is scored as 10 provinces, all held out, in Test B:

   | Metric | S1 | S2 | S3 | S4 | E1 |
   |---|---|---|---|---|---|
   | NB log score | 5.05 [3.87, 6.29] | 5.35 | 5.30 | 6.14 | 4.29 [3.55, 5.06] |
   | RMSLE | 1.48 | 1.53 | 1.61 | 1.71 | 1.55 |
   | Observed / predicted total | 2.6 | 3.8 | 3.2 | 5.3 | 0.66 |

   - Every ladder step under-predicts Panama's 2022–24 totals, and S4 is worse than S1 on the log score (+1.09 [0.14, 2.15]).
   - The province ranking by incidence is negative for all steps (−0.23 to −0.81).
   - The ranking by counts is positive (0.25–0.58).
   - In other words, the models rank provinces by size but under-predict the urban provinces.
   - With 10 units, these results are indicative only.
5. **Censoring zeros (E1) has a clear cost.**
   - E1 predicts about twice as much on zero weeks: in Panama Test A, its mean prediction on zero weeks is 7.8 cases higher [3.5, 14.5], and RMSLE is worse by +0.63 [0.39, 0.94].
   - E1 has the worst RMSLE in both unseen-country checks: 1.51 in the Dominican Republic and 1.74 in Honduras.
   - E1 scores better on the Panama Test B log score (−0.76 vs S1) only because its larger predictions offset the general under-prediction (observed/predicted total 0.66).

## Unseen-country check: Dominican Republic and Honduras

Neither country has test-year data, so both are scored on training and validation years (train and validation dumps, `--patch_selection coverage --coverage_threshold 0.05`). For S2 and S4, the Dominican Republic's districts enter the model as unknown zones (`--holdout_unseen_countries`), so the models can't recognise them as specific places. Honduras was in training for S2 and S4 (1,693 of its 2,177 district-weeks). Source: `outputs/v15_eval/country_tables_hnd_dom.md`.

| Experiment | DOM RMSLE | DOM NB log score | DOM ranking | HND RMSLE | HND NB log score | HND ranking |
|---|---|---|---|---|---|---|
| S1 | 0.99 ± 0.02 | 2.78 ± 0.22 | 0.46 ± 0.04 | 1.03 ± 0.07 | 3.09 ± 0.10 | 0.85 ± 0.03 |
| S2 | 0.99 ± 0.05 | 2.32 ± 0.02 | 0.75 ± 0.02 | 0.78 ± 0.03* | 2.60 ± 0.02* | 0.97* |
| S3 | 1.04 ± 0.09 | 2.63 ± 0.18 | 0.56 ± 0.02 | 1.03 ± 0.04 | 3.00 ± 0.02 | 0.87 ± 0.03 |
| S4 | 0.94 ± 0.05 | 2.31 ± 0.02 | 0.73 ± 0.03 | 0.75 ± 0.01* | 2.58 ± 0.01* | 0.99* |
| E1 | 1.51 ± 0.17 | 2.56 ± 0.10 | 0.57 ± 0.13 | 1.74 ± 0.26 | 3.13 ± 0.14 | 0.78 ± 0.14 |

\* = in training. Scores are mean ± sd over seeds. The Dominican Republic has 3,128 district-weeks in 32 districts; Honduras has 2,159 in 18.

## Caveats

- The ladder changes geography, sample size, administrative level and reporting regime together. It compares source combinations; it is not a causal test of reporting regime. Only S1 vs E1 isolates the zero-reporting effect.
- The holdout scorers scored no Panama rows under the 30% tile rule, so Panama, the Dominican Republic and Honduras are scored from separate weekly dumps of the same checkpoints (deviation 1 in the plan).
- **First-week tiles are skipped.** In the first week of 2012 (time index 0), up to 23 tiles in S2–S4 fail to load (tensor shape [0]) and are skipped. The cause is not yet known.

## Reproduce

| Output | Command |
|---|---|
| Country tables, tests A and B | `python scripts/v15_country_tables.py` |
| Dominican Republic and Honduras tables | `python scripts/v15_country_tables.py --hnd-dom` |
| Panama evaluation | `python scripts/v15_panama_eval.py` |
| Training coverage audit | `python scripts/audit_v15_training_coverage.py` |

Weekly dumps: `outputs/v15_weekly/` (tests A and B) and `outputs/v15_weekly_hnd_dom/` (training and validation years), produced by `scripts/submit_v15_*_{panama,hnd_dom}_weekly.pbs`.
