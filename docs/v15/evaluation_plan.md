# V15 ladder: pre-specified evaluation plan

Written 2026-12-18, before any V15 model was trained or any prediction inspected (to_fix.md items 3, 5, 6, 7, 8).
Changes after results exist must be listed as deviations at the end of this file.

## Configurations

| Step | Script | Training sources |
|---|---|---|
| S1 | `scripts/submit_v15_s1_br.pbs` | Brazil district surveillance with explicit zeros |
| S2 | `scripts/submit_v15_s2_a1z.pbs` | S1 + first-level surveillance with explicit zeros: BOL, VEN, NIC, HND, DOM; ECU and MEX 2013 only |
| S3 | `scripts/submit_v15_s3_a2pos.pbs` | S1 + district positive-only surveillance: COL, PER, ARG |
| S4 | `scripts/submit_v15_s4_all.pbs` | all sources except Panama, including PRY and the positive-only ECU and MEX years |
| E1-p1 | `scripts/submit_v15_e1_br_p1.pbs` | S1 with all Brazil zeros up to `--val_end` censored (zero-truncated), `--censor_seed 0` |

"Explicit zeros" means the source reports zero weeks. It does not mean complete coverage.
- Brazil 2017–18: 84% and 71% of district-weeks are present, and only 65% of districts report every week.
- Ecuador 2013: 30 of 52 weeks.
- Mexico 2013: 99% of unit-weeks.

Unreported unit-weeks are missing, not zero. Source: `outputs/opendengue_audit/country_year_Spatial_V1_4.csv`.

The ladder changes geography, sample size, administrative level and reporting regime together. It compares source combinations and is not a causal test of reporting regime. The controlled reporting-bias claim rests on S1 vs E1-p1 only. E1-p1 changes both the labels and the likelihood of the censored rows, so it tests the combined training-data intervention.

## Seeds

Seeds 0, 1 and 2 for every configuration, passed with `qsub -v SEED=<n>`.
- Seed 0 for all configurations is submitted first; seeds 1 and 2 follow.
- Results are reported for every seed plus the mean across seeds; the best seed is never selected.
- E1-p1 is compared with S1 seed by seed.

## Training-time choices fixed before training

- **Decoder-bias initialisation:** training weeks only (≤ `--train_end`), one value per zone-week, |y|.
  - Exposure is zone population × observed training zone-weeks (`_training_base_rate`, tests in `tests/test_training_init.py`).
  - Earlier runs summed the whole pixel cube, which repeats zone totals in every pixel, over all years.
- **Checkpoint selection:** validation RMSLE with E[Y | Y > 0] = λ / (1 − P(0)) on positive-only rows, using NB2 P(0) with the fitted dispersion. This matches `scripts/eval_metrics.py`; rows with explicit zeros use λ. Untruncated runs (S1) select exactly as before.
- **Patch coverage:** `coverage_min` stays 0.5 for all units.
  - On the V15 aligned tile grid, 176/182 first-level units reach 0.5 (`outputs/opendengue_audit/admin1_patch_share_v4.csv`).
  - Below it, these units give no labels: Apure 0.35, Baja California Sur 0.39, Chiapas 0.47, Chihuahua 0.47, Oruro 0.48, Durango 0.49.
  - All Panama provinces reach ≥ 0.73, so Panama scoring is unaffected.
  - Lowering the threshold needs a check of partial-zone scaling accuracy first (district-to-state aggregation in Brazil); it is a sensitivity analysis, not the primary run.

## Panama: common held-out evaluation

**Data:** 10 provinces. Bocas del Toro and Ngöbe Buglé are summed into one unit (GAUL 2280), which explains the source's 1.1 rows per unit-week. Weekly reports include explicit zero weeks.

**Test rows:**
- Test A: week after 2020-03-02 to end of 2021.
- Test B: 2022–2024.
- 2023 is incomplete: 46 of 52 weeks, and 70% of units report every week.

**Primary sensitivity:** Test B without 2023.

**Metrics:** for every metric, report the number of units, weeks and unit-weeks behind it.

1. NB predictive log score per unit-week, using the checkpoint's fitted dispersion.
2. RMSLE on all unit-weeks, and separately on positive weeks.
3. Zero-week discrimination: AUC of predicted P(Y > 0) for observed zero vs positive weeks, and mean predicted count on observed zero weeks.
4. Within-week ranking: the main metric needs ≥ 20 positive units and is undefined for Panama. Instead:
   - per week, the Spearman correlation across all 10 units (zeros included), in weeks with ≥ 5 units with cases;
   - averaged over those weeks;
   - plus the pooled Spearman of unit-mean incidence over the period.
5. Capture: share of cases in the top 20% of population (prorated, as in `eval_metrics.py`) and efficiency against the oracle. With 10 units this is coarse, so it is reported but not interpreted alone.
6. Calibration: observed/predicted total and the PIT histogram of the NB predictive distribution.

**Uncertainty:**
- Primary: cluster bootstrap over the 10 units (2,000 resamples).
- Secondary: moving-block bootstrap over weeks (8-week blocks).

With 10 units, intervals are wide. Results are described as indicative, and differences between steps are reported with paired bootstrap intervals (the same resamples for all models).

## Deviations

Recorded 2026-12-20.

1. **Panama scoring run.** The holdout scorers (`submit_v15_*_holdout.pbs`) used the default patch selection: a tile-week needs ≥ 30% labelled pixels. That selection scored no Panama unit-weeks, because Panama's tiles are mostly sea and unlabelled Costa Rica. Panama is therefore scored from separate weekly dumps of the same checkpoints (`submit_v15_*_panama_weekly.pbs`: `--patch_selection coverage --coverage_threshold 0.05`, single process). The result is 10 units, 245 weeks and 2,392 unit-weeks, with every unit's population share ≥ 0.69. Decided before any Panama metric was seen.
2. **Population for incidence.** GPWv4 2020 summed over each unit's label cells (the training's zone population). The LandScan table in `eval_metrics.zone_table` does not include the V1.4 first-level units.
3. **Added after results:** the pooled Spearman of unit-mean counts, next to the pre-specified unit-mean incidence. The two differ in sign for most steps: the models rank provinces by size, but under-predict the urban provinces relative to population. Reported as descriptive; the pre-specified incidence version stays primary.
4. **Dominican Republic contributes no training data in S2/S4.** Under the 30% tile rule it has 0 of 3,160 labelled district-weeks used (`scripts/audit_v15_training_coverage.py`, `outputs/v15_eval/training_coverage.csv`). Honduras is used: 1,693 of 2,177.
