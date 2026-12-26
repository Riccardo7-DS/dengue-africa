# Revised roadmap: when is environmental information useful?

Written 2026-12-21. This supersedes the phase order of `implementation_plan.md`. That plan stays the reference for the components it specifies: support sets, calibration methods, the residual offset mode and the country heads.

**Objective.** The aim is no longer to improve cross-country prediction with more complex architectures. It is to establish:
- when environmental (EO/climate) information adds predictive skill;
- which historical domains carry transferable information;
- how both depend on surveillance availability and on distribution shift.

**Priority.** Experiments that need no GPU training come first. Completed outputs and the ongoing Phase 2 code are preserved. No retraining starts before the design below is agreed.

---

## 0. Where we stand

| Item | Status | Location |
|---|---|---|
| Phase 1 calibration of frozen V15 models | Done (CPU) | `scripts/adapt/phase1_calibration.py`, `outputs/adapt/phase1/` |
| Phase 1 head-only and full fine-tuning (D, E1) | Not run (GPU) | §6 |
| Phase 1, 24-month supports and the pre-COVID protocol (P2) | Blocked on 2018–2020 prediction dumps (GPU inference only) | §2.4 |
| EE baseline ported to V15 at h = 1, 4, 12, with out-of-fold B | Done 2026-12-21 (EE1, EE2, EE3, recal, pers0, naive; 13 countries; rolling-origin B) | `scripts/adapt/phase2_ee_baseline.py`, `outputs/adapt/phase2/ee_v4/` |
| Phase 2 residuals: EE2 + V15 (S4), EE2 + DLNM, EE2 + GAM | Done 2026-12-21; go/no-go in §2.6 | `scripts/adapt/phase2_v15_residual.py`, `scripts/adapt/phase2_env_residual.py`, `outputs/adapt/phase2/{v15_residual,env_residual}/` |
| Phase 2 regime strata, PIT and coverage, block bootstrap | Done 2026-12-22; §2.7 | `scripts/adapt/phase2_strata_coverage.py`, `outputs/adapt/phase2/strata/` |
| Gated V15 residual; EE missing-history fix | Done 2026-12-22 (§2.8) | `outputs/adapt/phase2/{v15_gated,strata_gated,v15_gated_dir,ee_v4_fix}/` |
| Phase 4 scarcity grid (§4.1) | Done 2026-12-23; H4 supported for short history (< 1 year) only; not for spatial, delay, intermittent, blocks or outdated (§4.7–4.8) | `scripts/adapt/phase4_scarcity.py`, `outputs/adapt/phase4/scarcity/` |
| E4 on the old cube (EE0–EE3, EE3-anom, HY, HY-oracle) | Done, BRA/COL/PER/ARG only | `scripts/e4_forecast_model.py`, `outputs/e4_*` |

### 0.1 Phase 1 findings, as supported by the data

These figures use S1 (the Brazil-only model), Test B (2022–2024) and supports of k = 1–3 months: 15 country × budget cells, with intervals from the paired unit bootstrap.

| Statement in the request | What the data show | Verdict |
|---|---|---|
| Intercept + dispersion recovers much of the zero-shot failure with 1–3 months | Log score improves substantially everywhere except Mexico, e.g. Peru 18.7 → 4.4, Argentina 27.9 → 8.2 (k = 3), Nicaragua 21.4 → 8.6 | Supported |
| Matches or outperforms joint training | vs E0: better in 7 cells, tie in 8, worse in 0 | Supported |
| Model-free local seasonality is highly competitive | Intercept + dispersion vs T0: better 4, tie 9, worse 4. T0 vs E0: better 6, tie 8, worse 1 | Supported |
| Limited value for district ranking once district history exists | Spatial ρ of the model + district offsets vs T1 (district offsets only): within ±0.05 in 7 of 9 countries | Supported for ranking of unit-mean incidence over 2022–24. Not tested for within-week ranking or outbreak timing |
| Longer supports do not necessarily help | No monotone gain from k = 1 to 21; Panama is worse at 12–21 months | Supported, but confounded by COVID-era supports (only protocol P1 has been run) |
| Affine and seasonal variants overfit short supports | Affine vs T0: worse in 8 of 17 cells. Seasonal vs T0: worse in 11 of 17 | Supported |

**Caveats that carry forward:**
- Single evaluation period: 2022–24 was an epidemic period in most countries.
- 9–24 units in five of the nine countries.
- Log score rewards correct scale and dispersion. It does not show that the environmental representation captures spatial or temporal dynamics.
- Calibration parameters are not reporting probabilities.

### 0.2 Three kinds of shift, and the experiments that isolate each

| Shift | Definition here | Isolated by |
|---|---|---|
| Geographical | between countries: surveillance, endemicity, institutions | zero-shot vs calibrated (Phase 1); source → target matrices (5A) |
| Temporal | within a country over time: reporting, epidemic regime, immunity | protocol P1 vs P2; rolling vs static calibration (Phase 4); onset/peak/decline strata (Phase 2) |
| Subnational | persistent district differences not explained by covariates | T0 vs T1, and model vs model + district offsets (Phase 1); unseen-district scenario (Phase 4) |

### 0.3 Design problems found while checking the request against the code

1. **Horizon of the V15 models (corrected 2026-12-21).** The ERA5 inputs end with week t − 1, so the V15 models are h = 1 forecasts for climate. VIIRS (target month) and land cover (target year) leak. `--viirs_lag_months 1 --lc_lag_years 1` removes the leak for new runs; the existing V15 checkpoints keep it.
   - **At h = 1:** the V15 prediction for the target week is a fair forecast up to the VIIRS caveat. It is compared with EE2 at 1 week directly.
   - **At h = 4 and 12:** use the V15 prediction **at the issue week o = t − h + 1**, the latest prediction whose inputs end by o. The value at the target week is an oracle-climate upper bound.
   - **A horizon-aligned V15** (inputs shifted back by h − 1 weeks) needs retraining and is deferred.
2. **Missing source years for the pooled residual.** Fitting a residual on source years needs V15 predictions for 2013–2019. Only test-period dumps exist, plus training/validation-year dumps for Honduras and the Dominican Republic. The missing 2013–2019 predictions need GPU **inference** jobs (S4, 3 seeds), not training. The alternative fits the residual on 2020–21 only, which is too short and is the COVID period.
3. **No environmental table for V15 units.** EE3, the GAM/DLNM residual, all of Phase 3 and the regime strata need ERA5 at unit × week. ERA5 district-months exist only for the old 4-country units (`outputs/s1_validation/cache`). The new table must be built from the daily ERA5-Land files (`data/ERA5/`).
4. **A causal climatology without an expanding window.** ERA5-Land files go back to 2000 (`data/ERA5/era5land_latin_america_2000…`). This makes a **fixed reference period 2001–2010**, strictly before all labels, possible. It is causal for every target year and avoids the year-to-year instability of an expanding-window climatology. It is the primary choice. Expanding windows are a sensitivity check.
5. **Transferability matrices from checkpoints are coarse.** The four ladder checkpoints give only four source sets, not a country × country matrix. 5A must use lightweight per-source statistical models (EE/GLM fitted on one source, applied to each target) for the full matrix, with S1 → targets as the only deep-model column.
6. **Zero truncation in analog residuals (5B).** For positive-only donors, Y_j exists only when Y_j > 0, while B_j is an untruncated mean. Use E[Y | Y > 0] = B/(1 − P₀(B)) as the donor denominator on truncated rows, or restrict donors to explicit-zero sources (Brazil 2013–21, the first-level explicit-zero countries). Primary: estimate R by NB likelihood with offset log B (§5B).
7. **Equal calibration opportunity.** EE2 is fitted on the country's own 2013–18 history, while the V15 models are not. To compare fairly, every competitor (EE2, EE3, V15 residual, GAM residual) gets the **same** intercept + dispersion recalibration on the **same** support window before scoring. The uncalibrated versions are reported too.

---

## 1. Dependencies

```
EE port + label cache ──► Phase 2a (EE2, EE2-recal, EE2 rolling-origin) ──┐
ERA5 unit-week table ───► EE3, GAM/DLNM residual, regime strata ──────────┼─► Phase 2 decision
S4 dumps 2013-2019 (GPU inference) ─► EE2 + pooled V15 residual ──────────┘        │
ERA5 unit-week table ───► Phase 3 representations (EE3 / GAM variants) ◄──────────┤
Phase 1 support machinery + EE port ──► Phase 4 scarcity and dynamic calibration ◄─┘
Phase 2-4 outputs + context table ──► Phase 5A matrices ─► 5B analogs ─► (go) 5C weighted training (GPU)
Phase 2/4 results ──► Phase 6 personalisation (GPU, conditional)
```

---

## 2. Phase 2: incremental value of environmental information (CPU, plus GPU inference for 2.4)

**Hypothesis H2.** Given a forecast based on local case history, environmental information improves h-week forecasts only at longer horizons and in specific regimes (onset, extremes). At h = 1 it adds nothing.

### 2.1 Models

All are NB2, zero-truncated on positive-only rows, issued at o = t − h.

| Id | Model | Status | Reuses |
|---|---|---|---|
| EE2 | endemic–epidemic, season only | coded | `phase2_ee_baseline.py` |
| EE2-recal | EE2 with intercept + dispersion refitted on the support window before the evaluation period | new, small | `PenalisedNegBin` (Phase 1) with offset log B |
| EE3 | EE2 + lag-1/2 ERA5 in the endemic and own parts (E4 definition) | needs the ERA5 table | E4 `TERMS["environment"]` |
| EE2 + V15 | offset log B + the V15 S4 signal at the origin week (level and anomaly, 3-seed mean), plus a target-week oracle variant | needs S4 dumps 2013–19 | E4 `E4Hybrid._load_deep`, `attach_deep` |
| EE2 + DLNM | offset log B + penalised cross-basis of temperature, precipitation, humidity and soil moisture over lags h…h + 12 weeks (natural splines in value and lag) | new | `PenalisedNegBin`; statsmodels 0.14 is available for checks |
| EE2 + GAM | as DLNM but smooth terms of the lag-aggregated features of §3 only (no lag surface) | new | same |

**Fitting the residual models.** The residual terms of EE2 + V15, DLNM and GAM are fitted on **source rows** of the training years with **out-of-fold B**. Two variants:
- **Pooled across countries:** the transfer question.
- **Within the country:** the in-sample question.

### 2.2 Out-of-fold B

Two schemes, both implemented as a `--fold_scheme` option in `phase2_ee_baseline.py`:
- **LOYO** (coded). Coefficients for year Y use years ≠ Y, so later years inform earlier predictions. The features never look ahead, but the coefficients do.
- **Rolling-origin** (new). Year Y is predicted by a fit on years < Y, with an expanding window starting from 2013–2014. Residual training rows then start in 2015. **This is the primary scheme**, and LOYO is the sensitivity check.

### 2.3 Evaluation

Test A and Test B, h = 1, 4, 12, identical rows for all models (intersection).

**Metrics:**
- NB log score (primary);
- RMSLE, MAE, log bias;
- within-unit temporal Spearman;
- PIT and interval coverage;
- relative skill 1 − LS_m/LS_EE2-recal.

**Regime strata.** Strata are defined from observed series, so they are used for **stratifying the scoring only**, identically for all models:
- **Low incidence:** unit-weeks below the unit's median weekly incidence, computed on its pre-period weeks (2013–2018).
- **Onset:** the 4 weeks before and including the first week of a season in which the 4-week mean exceeds the unit's 2013–18 75th percentile.
- **Peak:** within ±2 weeks of the season's maximum.
- **Decline:** after the peak until the 4-week mean drops below the threshold.
- **Environmental extremes:** origin-week |z| > 2 for any ERA5 variable, using the 2001–2010 reference climatology.

**Uncertainty.** Paired bootstrap over Admin1 clusters (first-level units are their own cluster), plus an 8-week block bootstrap as a secondary check. Countries are reported separately, with an equal-weight macro average.

### 2.4 Compute and new data

| Item | Cost |
|---|---|
| ERA5 unit-week table, 2001–2024 (daily → weekly, unit population-weighted on the label grid) | Several CPU hours, one-off: the reads are slow on this filesystem (2 GB files, about 45 s per import) |
| EE runs | About 1 CPU hour per full horizon set |
| DLNM/GAM | Minutes to an hour |
| S4 dumps 2013–2019 | 3 seeds × train/val split, GPU inference only, about 3 short jobs |

### 2.5 Go / no-go

- **Environment adds skill at horizon h:** the best of EE3, DLNM and GAM, or EE2 + V15 at the origin week, beats **EE2-recal** with the 95% interval excluding 0, in Brazil and in the macro average of the other countries.
- **Training a horizon-aligned V15 residual end to end (GPU, plan §3.2):** only if the cheap residuals show skill **and** EE2 + V15 at the origin week beats DLNM/GAM. Otherwise the deep representation adds nothing over a lag model.
- **If no model beats EE2-recal at any h:** report that environment adds no skill beyond case history at 1–12 weeks, then go to Phase 4. Phase 4 asks whether this changes when history is scarce.

### 2.6 Result (2026-12-21)

Log-score differences with paired bootstrap 95% intervals; positive = better than EE2. Full tables: `outputs/adapt/phase2/*/differences.csv`.

**Reference model.** EE2-recal is *worse* than EE2 in most cells (Brazil: −0.003 to −0.077), so the stronger reference, EE2, is used instead of EE2-recal for the go/no-go.

**Brazil vs EE2:**

| Model | h=1 A | h=1 B | h=4 A | h=4 B | h=12 A | h=12 B |
|---|---|---|---|---|---|---|
| EE3 | **+0.005** | **+0.008** | **+0.008** | +0.002 | **+0.009** | −0.022 |
| EE2 + V15 origin, within | −0.007 | **+0.017** | −0.016 | −0.003 | −0.029 | +0.023 |
| EE2 + V15 target (oracle), within | −0.007 | **+0.017** | −0.014 | **+0.016** | −0.022 | +0.050 |
| EE2 + DLNM, within | −0.054 | −0.104 | −0.058 | +0.005 | −0.022 | **+0.065** |
| EE2 + GAM, within | −0.054 | −0.100 | −0.057 | +0.010 | −0.022 | **+0.070** |
| pooled (lco) residuals | ≤ −0.004 | ≤ −0.007 | −0.16 to −0.27 | −0.02 to −0.08 | −0.14 to −0.23 | +0.05 to +0.08 (n.s.) |

Bold: interval excludes 0 with a positive sign. A minus sign means EE2 is better.

**Other countries** (15–19 country-periods per model):
- EE3 median +0.006 at h = 1 and h = 4, with 7 significant wins vs 3–4 losses. At h = 12 it is neutral, with large losses in Panama and Argentina B.
- Every residual model has a negative median at every horizon, and its losses outnumber its wins (for example, DLNM within: 3/8, 1/8 and 1/7).
- The gains are local: in Nicaragua B, Colombia B, and Peru A/B at h = 12; in Argentina B, Panama A and Peru B at h = 12 (pooled only).
- Within-country residuals fail badly in Venezuela, by −0.5 to −1.1.

**Decision against §2.5:**
1. **No residual environment model passes.** No model beats EE2 in both Brazil and the macro average of the other countries at any h.
2. **EE3 is the only consistent environmental gain.** It is small (+0.005 to +0.009 in Brazil) but significant at h = 1 and h = 4. It is the candidate for "environment adds a little" at short horizons.
3. **No GPU horizon-aligned V15 residual.** EE2 + V15 at the origin week does not beat DLNM/GAM, and the target-week oracle is not consistently better either.
4. **EE2-recal is not used as the reference.**
5. **Next:** Phase 4, asking whether the environment helps when the case history is scarce. Phase 3 regime strata could also show whether the h = 12 gains in Brazil B, Colombia B and Peru concentrate in onset or extreme weeks.

**Caveats:**
- The expanding fit makes recal partly in-sample.
- The V15 origin signal is missing for 36% of rows; climatology fills them.
- Panama has only pooled residuals.
- ERA5 north/central 2000–2010 were still downloading, but they are outside the fit years.
- PIT, coverage and the block bootstrap have not been computed yet.

### 2.7 Regime strata and calibration (2026-12-22)

**Method.** `scripts/adapt/phase2_strata_coverage.py` → `outputs/adapt/phase2/strata/`. It scores the saved predictions with no refits. Each model's NB2 dispersion is rebuilt per row and checked against the saved log score (2 rows dropped out of 39.7M).

**Strata** (definitions in §2.3 and the script docstring):
- Each unit-week gets one regime: onset, growth, peak, decline, low or other.
- Weather extremes are crossed with the regimes: at the forecast date, any |z| > 2, hot or wet, against the 2001–2010 climatology.
- A threshold fallback window (all weeks before 2022) is used for 1,584 units.
- Argentina remains about 90% unclassified (records-only).

**Intervals.** Admin1 cluster and 8-week block bootstrap. A result counts as significant only when both intervals agree. Non-Brazil results are summarised by the **median** over country-periods: the mean is dominated by single-week failures (see Panama below).

**EE3: the gain is concentrated in outbreak phases.**
- Brazil 2020–21:
  - onset +0.027, +0.032 and +0.007 at h = 1, 4, 12;
  - growth +0.013, +0.047 and +0.037;
  - decline +0.012 to +0.017;
  - low and other about 0.
  - At the weather extremes the gain is small (+0.004 to +0.010), with no specific hot or wet effect.
- Brazil 2022–24: weaker (decline +0.015 to +0.023; growth −0.066 at h = 12).
- Other countries, median: decline +0.020 to +0.039, onset and growth slightly positive at h = 1, low about 0.

**EE2 + V15 (within): the deep signal carries outbreak information, but the residual hurts quiet weeks.**
- Brazil 2020–21:
  - growth +0.045, +0.079 and +0.116;
  - peak +0.022, +0.076 and +0.111;
  - low −0.05 to −0.07 and other −0.01 to −0.06, so the net result is negative.
- Brazil 2022–24: peak +0.046 to +0.198.
- Other countries at h = 12: growth +0.17, peak +0.21 (median).
- The target-week oracle has the same pattern.
- Implication: a regime-gated residual (active only when the deep signal is above its unit baseline) is the cheap test before any GPU work.

**DLNM/GAM (within): unstable across periods.**
- Brazil 2022–24 gains in growth/peak (+0.08 to +0.23) and at hot extremes at h = 12 (+0.13 to +0.15).
- Brazil 2020–21 loses in every outbreak phase (−0.09 to −0.31).
- Pooled (lco) fits are worse almost everywhere.

**Calibration of EE2.**
- Overall it is close to nominal: 80% PIT coverage is about 0.82 in Brazil and 0.82 (median) elsewhere.
- It under-predicts during growth and peak:
  - PIT mean 0.60–0.77;
  - 13–22% of PIT above 0.95, against 5% nominal;
  - 80% PIT coverage 0.61–0.75.
- It over-predicts in low weeks (PIT mean 0.35–0.39; 7–9% below 0.05).
- Quantile intervals over-cover (0.81–0.99 at 80%) because the distribution is discrete; the randomised PIT is the calibrated measure.

**Baseline defect found (Panama).**
- On 2023-12-25, EE3 predicts about 0 in every Panama unit (log score down to −1,783) and EE2 predicts 33 against 267 reported.
- Cause: the origin-week count is missing, so the case-history term drops out. The fit's endemic part is not identified (EE2 intercept −183, season coefficients ±90).
- Missing origin counts affect 10–33% of scored rows in the positive-only countries (BRA from 2022, COL, PER, ECU, PRY), where they mostly mean zero, and 2–4% in Panama, where they are real gaps.
- Fix candidates (each needs an EE rerun, about 3 h): carry the last report into the case-history term for fully reported series; put a ridge prior on the endemic coefficients.

**Effect on the decision.** The §2.6 no-go stands. Two cheap follow-ups are now justified:
1. A regime-gated V15/DLNM residual.
2. The Panama/endemic fix, then rescoring EE3.

### 2.8 Regime-gated V15 residual and the EE missing-history fix (2026-12-22)

**Gated residual.** `phase2_v15_residual.py --gates anom base` writes to `outputs/adapt/phase2/v15_gated/`; it is scored by stratum in `outputs/adapt/phase2/strata_gated/`. The residual acts only on gated unit-weeks; elsewhere the forecast is B itself.
- **anom gate:** V15 anomaly at the origin > 0.
- **base gate:** B above the unit's 2013–2018 75th-percentile count.
- As a check, the ungated models reproduce §2.6 exactly.

| Brazil, vs EE2 | all | growth | peak | decline | low | other |
|---|---|---|---|---|---|---|
| ungated, 2020–21, h=12 | −0.029 | +0.116 | +0.111 | +0.010 | −0.069 | −0.063 |
| base gate, 2020–21, h=12 | −0.022 | +0.074 | +0.073 | −0.005 | −0.023 | −0.045 |
| anom gate, 2020–21, h=12 | −0.002 | +0.017 | +0.015 | +0.010 | −0.011 | −0.007 |
| ungated, 2022–24, h=12 | +0.023 | +0.090 | +0.198 | −0.056 | −0.088 | −0.110 |
| base gate, 2022–24, h=12 | +0.021 | +0.063 | +0.164 | −0.047 | −0.024 | −0.062 |

- **The anom gate shrinks gains and losses alike towards 0.** Its median over the other countries is −0.001 to −0.014, and growth at h = 12 is +0.11.
- **The base gate keeps most of the growth/peak gain and removes most of the low-week loss.** It still loses in decline and "other" weeks: B stays high after the peak, so the gate stays open while the residual over-forecasts.
- Net result: no gated model beats EE2 in both Brazil and the other countries, so the §2.6 decision is unchanged.
- **Direction gate (`--gates dir`, run 2026-12-22):** active when B exceeds the unit's own 4-week mean at the origin. Outputs: `outputs/adapt/phase2/v15_gated_dir/` and `strata_gated_dir/`.
  - The gate is open on about 75% of the fit rows: B usually exceeds the own mean because missing weeks count as zero. So it barely separates the regimes.
  - Brazil 2022–24, within, is the best V15 cell so far: +0.009 at h = 1, +0.017 at h = 4 and **+0.057 at h = 12** (significant). Decline losses shrink (−0.013 vs −0.056 ungated); peak +0.243.
  - Brazil 2020–21 is still negative (−0.004 to −0.022).
  - Other countries: median −0.03 to −0.05, with losses outnumbering wins at every h. Pooled (lco) fits are much worse in Brazil 2020–21 (down to −1.2 in growth).
  - **Decision unchanged.** Tightening the margin (`--gate_dir_margin`) would be tuning on the test periods. If tried, the margin must be chosen on the 2019–20 fit window.

**EE missing-history fix.** `phase2_ee_baseline.py --own_carry_weeks 8`, full run in `outputs/adapt/phase2/ee_v4_fix/`.
- In fully reported series, a 4-week origin window with no report falls back to the last report within 8 weeks.
- Panama smoke test at h = 1:
  - EE3 2022–24 goes from −5.914 to −3.283; EE2 from −3.302 to −3.235; EE1 from −3.654 to −3.325.
  - 2020–21 is unchanged.
  - On 2023-12-25 the prediction is about 220 against 267 reported, where EE3 previously predicted 0.01.
- **Endemic ridge (`--endemic_ridge_sd 2`, coded and tested, not used):** it shrinks the season coefficients from about ±90 to under 8, but costs −0.013 to −0.048 in Panama 2020–21.
- **Full run (2026-12-22):** identical to `ee_v4` in every cell except Panama 2022–24 (EE2 +0.067 / +0.083 / +0.018 at h = 1 / 4 / 12; EE3 +2.63 / +0.49 / +0.06) and Ecuador 2020–21 EE3 at h = 1 (+0.007).
- So re-basing the residual runs and the strata scoring on the new B changes only Panama 2022–24. Panama is a held-out final target, so this does not change any decision in §2.6–2.8.

### 2.9 Record outbreaks, first-reporting units and novel climate (2026-12-23; paper 2)

**Question.** Does the environment help when the future does not look like the fit history?
- **Record seasons.** A unit's season above all its earlier seasons (≥ 2 earlier seasons), ×2 for the severe version, or a country record. The country records found are ARG 2023 and 2024, PER 2023 and 2024, PRY 2024, COL 2023 and 2024, BOL 2023 and BRA 2024. Argentina 2023–24 had 572k reported cases, against a previous maximum of 128k, in 467 districts, against at most 358.
- **First-reporting units.**
- **Novel climate.** The EE3 input month (lag 1) is outside the range of the unit's own anomalies over the fit window. The share of hot-novel months rises from 0.5 % (2022) to 4–6 % (2023–24, El Niño).

**Code.**
- `scripts/adapt/phase2_novelty_strata.py`, output in `outputs/adapt/phase2/novelty/`. It uses the §2.7 machinery and the same bootstraps; "sig" means both the Admin1 and the block interval exclude 0.
- `scripts/adapt/phase2_outbreak_case_study.py`, output in `novelty/case_study/` (weekly.csv, metrics.csv, case_study.png and .pdf).
- EE0 row predictions come from `phase4_scarcity.py --scenarios none --save_predictions` (`outputs/adapt/phase4/full_preds/`). Its EE2 and EE3 reproduce ee_v4_fix to within 2e-5.

**EE3 − EE2 (environment added to case history).** "Other" is the median over the 18–19 non-Brazil country-periods.

| stratum | Brazil A h1/h4/h12 | Brazil B h1/h4/h12 | other h1/h4/h12 |
|---|---|---|---|
| all | +0.005 / +0.008 / +0.009 (sig) | +0.008 / +0.002 / −0.022 | +0.006 / +0.009 / −0.009 |
| unit record | +0.015 / +0.029 / +0.034 (sig) | +0.009 / −0.011 / −0.074 (sig −) | +0.004 / +0.001 / −0.063 |
| country record | – | +0.007 / −0.015 / −0.066 (sig −) | +0.004 / +0.015 / −0.148 |
| novel climate (any) | +0.004 / +0.004 / +0.001 | +0.013 / +0.008 / +0.018 | +0.007 / −0.002 / −0.019 |
| novel hot | +0.003 / +0.004 / −0.003 | +0.017 / +0.008 / +0.019 | −0.002 / +0.027 / −0.034 |

- **Record seasons:** environment is neutral to slightly positive at h1–4 and harmful at h12. In country records the h12 values are Argentina −0.94, Bolivia −0.24, Paraguay −0.08 and Panama −0.08. The exception is **Peru**, with +0.057 / +0.084 / +0.039 in its record seasons (the 2023 Yaku / coastal El Niño event).
- **Novel climate:** gains are about 0 (median within ±0.03; few significant cells). The environment neither helps more nor breaks down when its input is outside the fit range.
- **EE0 (environment, no case history)** loses most in record seasons: country record −1.13 / −0.67 / −0.56, against all weeks −0.70 / −0.49 / −0.12. In Argentina 2023–24 it predicts only 17 % of the season total. Environment alone does not produce record magnitudes.
- **EE2 + V15 residual, direction gate:**
  - It is the only signal that gains in Brazil's record seasons. Brazil B unit records are +0.019 / +0.065 / +0.224 (sig), and ×2 records reach +0.29 at h12. Brazil A records are +0.053 at h12.
  - Elsewhere it is negative except in country records at h12 (median +0.056).
  - So the deep EO signal carries record-magnitude information within its training country only.
- **Dynamic V15 (S1 EW-8):** −0.5 to −0.9 everywhere, and worst in records.

**Case study, Argentina 2023–24.**
- **EE2 tracks the record season well.** The season-total ratio is 1.10 at h4 and 1.14 at h12, and the predicted level at the observed peak is 0.63 and 0.83 of observed.
- **EE3 raises the alarm earlier but overshoots erratically at h12.** The season total is 1.93×, with 21k forecast in December 2023 against 1.7k observed and 115k in March against 60k. Its earlier "warning" (23 against 14 weeks) is therefore not credible.
- **Alarms, false-alarm-aware (2026-12-24).** These columns were added to metrics.csv:
  - an alarm is any week whose expected total is at least the threshold T; the first alarm counts only within 12 weeks before the observed crossing;
  - a false alarm is an alarm week whose observed total is below T/2;
  - the hit rate is the share of observed weeks ≥ T that have an alarm.
- **Argentina, record level:**
  - EE2: hit rate 1.00 at h4 and h12, with 1 and 0 false-alarm weeks.
  - EE3: warns earlier (10 and 23 weeks), with 5 and 7 false-alarm weeks and a hit rate of 0.70 at h12.
  - V15 EW-8: hit rate 0.80 and 0.40.
  - EE0: never alarms.
- **Peru 2022–23 is where the environment adds early warning.**
  - At half the record level, EE3 hits 0.87 at h4 and 0.73 at h12, against EE2's 0.60 and 0.00. EE3 warns 15 weeks ahead at h12 with 1 false-alarm week.
  - At the record level and h4, EE3 hits 0.50, against EE2's 0.10.
- **The dynamically calibrated V15 buys high hit rates with many false alarms** (Peru 2023–24: 32–35 false-alarm weeks).
- **The figure is drawn** (log scale): `novelty/case_study/case_study.png` and `.pdf`. Pillow was reinstalled in the venv on 2026-12-24.
- **Peru 2022–23 (192k cases, against a previous maximum of about 67k):** EE3 picks up part of the April–May surge at h4 (6.1–8.4k against EE2's 4.0–4.6k; observed 16k). This is consistent with its stratum gain.

**Reading for paper 2.**
- Under drift of the kind seen here (record seasons, a hotter-than-ever climate input), adding ERA5 to case history does not help on average, and it hurts at 12 weeks in record seasons because the environmental terms amplify growth beyond the fit range.
- The one climate-driven record (Peru 2023) is the exception.
- Case history (EE2) adapts to record seasons by itself at h ≤ 12.

**Caveats.**
- Season-level strata use each season's own total, so they look ahead. This is for scoring only, as in §2.7.
- Argentina is records-only and its labels start in 2018.
- The record and novelty strata are small in some country-periods (6–17 cells).

---

## 3. Phase 3: environmental representation and transferability (CPU)

**Hypothesis H3.** Anomaly-based and biologically informed representations transfer better across countries than absolute values, especially as residuals over EE2. Absolute values remain necessary for within-country threshold effects.

### 3.1 Representations

All are built from the ERA5 unit-week table, with lags at or before the issue week:

| Id | Features |
|---|---|
| R-abs | t2m, rh, tp, swvl1 (absolute) |
| R-anom | anomaly vs the unit × week-of-year climatology, 2001–2010 |
| R-z | standardised anomaly (same reference) |
| R-abs+anom | both |
| R-bio | 4/8/12-week accumulated precipitation; degree days above 18 °C (a reasonable threshold for Aedes development); thermal suitability (`src/eo_data/aedes_suitability.py` ST term, monthly → weekly); humidity suitability; DLNM cross-basis |

### 3.2 Targets

- **(a)** Absolute incidence: NB GLM with offset log population, season and representation. This is M0 in E4.
- **(b)** Residual over EE2: offset log B, as in §2.1.

### 3.3 Within-country vs across-country

- **Within-country:** fitted on the country's own 2013–18 data, scored on Test A/B.
- **Across-country:** pooled fit on all other countries, applied to the target. Leave-one-country-out over the 10 Test-B countries plus Honduras for fitting only. This is cheap because the fits are GLMs.

**Replication of the E4 anomaly result.** E4 found that anomalies hurt within-country prediction but improved Brazil → Argentina transfer at 12 weeks (+0.114 [0.065, 0.168]). Repeat that comparison on all country pairs and horizons, in the same layout as E4's `differences.csv`.

### 3.4 Go / no-go

A representation is "more transferable" if its across-country minus within-country gap in log score is smaller than R-abs's in at least 7 of the 10 targets, with a macro interval excluding 0.

The winning representation feeds Phases 4–5. A neural retrain with anomaly inputs (plan §6) is considered only if R-anom or R-bio wins in (b) **and** Phase 2 shows residual skill.

---

## 4. Phase 4: surveillance scarcity and dynamic calibration (CPU)

**Hypothesis H4.** The value of environmental information grows as local epidemiological information becomes scarce, delayed or outdated. The relevance and recency of local data matter more than their quantity.

### 4.1 Scarcity scenarios

Each scenario is applied identically to the baseline and to the baseline + environment model:

| Scenario | Implementation in the EE panel |
|---|---|
| Short history: 1, 3, 6, 12, 24 months | the fit uses only the k months before the evaluation start (Phase 1 `SupportWindows`) |
| Spatially incomplete: 10/25/50/100% of reporting districts | unreported districts' cases set to missing in the panel (own and neighbour terms follow from the reporting indicators); scored on all districts |
| Delayed reporting: 2, 4, 8, 12 weeks | origin shifted: terms at o − delay, target unchanged |
| Intermittent reporting | Bernoulli masking of unit-weeks (p = 0.25, 0.5) or masking of 4-week blocks |
| Outdated history | the fit uses 2013–2016 only, with no data from 2017 onward |
| Unseen districts | district held out of the fit and of the own term; neighbour and endemic terms only |

**Where EE2 is not estimable** (few rows, unseen districts): use a **pooled hierarchical EE2**. It is fitted on all source countries with country intercepts shrunk towards the pooled value (Gaussian prior; `PenalisedNegBin` design with country one-hot columns). Where needed, the target's intercept and dispersion are recalibrated on its available support. This avoids giving the baseline an artificial handicap.

### 4.2 Dynamic calibration

The baseline itself is fixed; only its calibration changes over time.

| Id | Method |
|---|---|
| Static | intercept + dispersion on the support (Phase 1 A_alpha) |
| Rolling | refit on the last w weeks (w = 4, 8, 13, 26) at each issue date, using only reports available at that date (delay applied) |
| Exponentially weighted | weighted likelihood, half-life 4/8/13 weeks |
| Hierarchical | country intercept shrunk to the pooled source intercept |
| State-space | local-level model on the weekly country log(obs/pred) (statsmodels `UnobservedComponents`), used as a time-varying intercept. Only if rolling and exponentially weighted calibration beat static by > 0.05 in log score |

**Implementation (2026-12-23):** `scripts/adapt/phase4_dynamic_calibration.py`, tests in `tests/test_phase4_dynamic.py`.
- Baseline: the frozen V15 weekly predictions, with Phase 1's (model, country) pairs and Test B rows.
- Calibration: Phase 1's A_alpha (one intercept plus dispersion), refitted every week. The fit issued at week o uses labels of weeks ≤ o only, from 2020-04 onwards. Target t at horizon h and reporting delay d uses the fit issued at t − h − d, with h ∈ {1, 4, 12} and d ∈ {0, 2, 4, 8}.
- Methods: Static-21 (the reference; reproduces Phase 1's A_alpha), Static-12, Expanding (the "quantity" control), Roll-4/8/13/26, EW-4/8/13, and Hier-4/13. Hier is Roll-w with the intercept prior centred on the mean of the other countries' Roll-w intercepts in the same run; tau is their sd, floored at 0.25.
- Caveat: V15 predictions use EO up to the target week, so h and d govern only label availability.
- Smoke result (S4 → Panama): Static-21 reproduces Phase 1 (5.106). Roll-4 scores 4.17 against 4.53 for Expanding. Hier ≈ Roll, because the spread between the source intercepts (tau ≈ 2) gives no shrinkage.

**Full-run result (2026-12-23; new paper, not paper 2).** 21 (model, country) pairs, 3 seeds, Test B. The table gives the median log-score gain over pairs, with wins/losses counting pairs whose 95% unit-bootstrap interval excludes 0. Outputs are in `outputs/adapt/phase4/dynamic/`.

| vs | delay | Roll-4 h1 / h4 / h12 | EW-8 h1 / h4 / h12 | Expanding h1 / h4 / h12 |
|---|---|---|---|---|
| Static-21 | 0 | +0.64 / +0.58 / +0.08 | +0.57 / +0.50 / +0.24 | +0.36 / +0.29 / +0.20 |
| Expanding | 0 | +0.29 (17/0) / +0.22 (15/2) / +0.06 (4/6) | +0.21 (19/0) / +0.15 (17/2) / +0.07 (10/4) | |
| Expanding | 4 | +0.17 / +0.07 / −0.03 | +0.14 / +0.07 / +0.00 | |

- **Recency beats quantity at h 1–4.** At h 12, and with a 4-week reporting delay, the advantage mostly disappears.
- **Exponential weighting is the most robust choice at h 12.**
- **Static-12 is no better than Static-21** (+0.04).
- **Hier = Roll:** the spread between the source intercepts is too large for any shrinkage.
- **The state-space trigger is met.**
- **Interpretation caveat:** a rolling intercept is the recent ratio of observed to predicted cases. It is therefore a case-history (autoregressive) term, and the gain fades with lead time, as an epidemic-level signal does. The fair comparison is with the EE models on the same rows (next step), not only with static calibration.

**Versus EE on the same rows (2026-12-23; `--compare_ee`, outputs in `outputs/adapt/phase4/dynamic/vs_ee/`).** Gain is EE2 minus V15 log score; negative means EE2 is better. Wins/losses are out of 21 pairs.

| V15 calibration | h1 | h4 | h12 |
|---|---|---|---|
| Static-21 | −1.52 (0/21) | −1.04 (0/21) | −0.63 (0/20) |
| Expanding | −1.09 | −0.69 | −0.37 |
| Roll-4 | −0.76 (0/21) | −0.47 (0/21) | −0.30 (0/20) |
| EW-8 | −0.84 | −0.56 | −0.29 (0/18) |

Results against EE3 are the same.
- **Dynamic calibration closes about half of V15's gap to EE2, but V15 never beats EE2.** It loses in every pair at every horizon.
- **The gap narrows with lead time** (h12: −0.3).
- **The remaining gap is plausibly unit-level case history.** EE uses each unit's own lags; the calibration is a single country intercept.
- **Argentina at h12:** Roll-4 collapses (−3.6 to −7.1) on records-only data that has off-season gaps. EW is more stable there (−1.1 to −4.6).
- **EE2_recal12 is slightly worse than EE2.** This confirms that static recalibration does not help EE.

### 4.3 Go / no-go

- **H4 is supported** if the baseline + environment model's gain over the baseline grows with scarcity: a positive slope across the scenario levels, with a country-block bootstrap interval excluding 0.
- **Recency beats quantity** if rolling or exponentially weighted calibration beats static calibration with more data.

This phase is the direct test for the African use case.

### 4.4 Implementation (2026-12-22)

`scripts/adapt/phase4_scarcity.py`, tests in `tests/test_phase4_scarcity.py`.

**Rules shared by every scenario.**
- Each scenario changes only what the forecaster sees: the masked counts, the delayed history terms and the fit rows.
- Targets are always scored against the true reported counts, on the same test rows as the full-information level.
- Season and ERA5 terms are never delayed or masked: ERA5 is available within days.

**Grid.**

| Family | Levels |
|---|---|
| short | 24, 12, 6, 3, 1 months |
| spatial | 80, 50, 25, 10% of units reporting; 80% doubles as the 20% unseen-district scenario, scored on the withheld units |
| delay | 2, 4, 8, 12 weeks |
| intermittent | p = 0.25, 0.5 |
| blocks | 4-week blocks, p = 0.25, 0.5 |
| outdated | fit to 2016 |

Masks are seeded, so reruns are identical.

**Models.** EE2, EE3 and EE0 are each fitted in two ways, plus naive:
- **local:** within country, information-matched. A history part with fewer than 50 fitting rows of positive base is dropped.
- **-P (pooled prior):** stage 1 fits the model on the other countries at full information, with country intercepts and 5,000 rows per country. Stage 2 fits the target with a Gaussian prior centred on stage 1 (sd 2 on intercepts, 0.5 on standardised slopes).
- **Never-reporting units** use the variant without own and last-year terms.
- **H4 contrast:** EE3-P vs EE2-P.

**Why the pooled prior is needed.** The smoke run (Panama and Peru, h = 4) showed local refits collapsing:
- With 12 months of history, last-year counts are absent from every fitting row, so their coefficient is unidentified. EE2 scores −35 in Panama 2020–21.
- With 3–6 months, the season terms are fitted on part of the cycle. Peru 2022–24 with 3 months: EE2 −359 locally, −4.11 with the prior.

**Checks.**
- The full level's local models reproduce `ee_v4_fix` exactly.
- 5,000 vs 20,000 source rows changes full-level scores by ≤ 0.003.

**Smoke-run signals, to be confirmed by the full run:**
- The EE3 − EE2 gain **shrinks** with reporting delay in Peru: 2022–24 +0.070 → +0.028 at 12 weeks; 2020–21 +0.032 → −0.050.
- The case-history-free EE0 overtakes EE2 in Peru 2020–21 at a 12-week delay (−3.811 vs −3.871).
- EE3 is much worse than EE2 when only 10% of Peru's units report (−5.8 vs −3.8): with few districts, the ERA5 terms overfit.

**Open choices.**
- Prior sd: the 0.5 on slopes is a modelling choice; run a sensitivity at 0.25 and 0.1 on the short and spatial families.
- Spatial and intermittent masks use one replicate (`--n_reps`).

### 4.5 Result (2026-12-22): H4 not supported

Full grid: 13 countries, h = 1, 4, 12, both test periods; 0 errors.
- **Slopes:** `outputs/adapt/phase4/scarcity/h4_slopes.csv`, which is the slope of the paired log-score difference over severity, with a country-block bootstrap.
- **Medians below:** over country × period cells. Win / loss = cells whose Admin1 bootstrap CI excludes 0.

**EE3-P vs EE2-P (climate added to case history).**
- **No family has a positive slope with a CI excluding 0.** Significant slopes are all negative: short h = 1 / 4 / 12; outdated; delay and blocks at h = 12, 2022–24.
- **Full information:** median +0.003 / +0.006 / −0.012.
- **Delay and missing weeks:** the gain stays near 0. With a 12-week delay at h = 12 it is −0.032.
- **Short history (6–12 months) and few reporting units (25%, 10%):** losses outnumber wins. For example, short 6 months at h = 12 has median −0.31 with 16 losses; spatial 10% at h = 12 has −0.14 with 12 losses. With little local data the extra ERA5 terms overfit, even with the pooled prior.
- **The spatial means are driven by Bolivia at 10%:** 1 of 9 units reports, and EE2-P collapses there (difference up to +149). Medians are used.

**EE0-P vs EE2-P (climate and season replacing case history).**
- The slopes are positive and significant for delay, intermittent and blocks at h = 1 and 4. But this only measures the gap closing as EE2's history degrades.
- **EE0-P still loses at every level** (median, including 12-week delay: −0.105 / −0.066 / −0.011; 10% reporting: −0.14 / −0.10 / −0.20; short 1 month).
- Peru 2020–21 at a 12-week delay (§4.4) is an exception, not the rule.

**Reading.** Within 1–12 weeks, even degraded case history (delayed, intermittent, 10% of units, outdated parameters) carries more information than ERA5 in these model forms. Climate does not become more useful as surveillance gets scarcer. The one regime where everything breaks down, under a year of history, is where the ERA5 terms hurt most.

**Caveats before closing H4** (the first one, the prior sd, turned out to matter: see §4.6):
- The prior sd was fixed a priori; the sensitivity at 0.25 and 0.1 is not run.
- The masks use a single replicate.
- ERA5 enters only as EE3 / EE0 terms. Phase 3 representations and the V15 signal are not tested under scarcity.
- Dynamic calibration (§4.2) is not run.

### 4.6 Prior-sd sensitivity (2026-12-23)

The short and spatial families were rerun with the slope prior sd at 0.25 and 0.1; the main run used 0.5.
- **Outputs:** `outputs/adapt/phase4/scarcity_sd{0.25,0.1}/`; the comparison is in `outputs/adapt/phase4/prior_sd_comparison.txt`.
- The stage-1 cache now records its sd and refuses a mismatch.

EE3-P − EE2-P: median over country-periods at h = 1 / 4 / 12, with the significant wins / losses at h = 1:

| Level | sd 0.5 | sd 0.25 | sd 0.1 |
|---|---|---|---|
| full | +0.003 / +0.006 / −0.012 | +0.003 / +0.006 / −0.006 | +0.003 / +0.005 / +0.008 |
| short 6 months | −0.38 / −0.14 / −0.31 (4 / 11) | −0.13 / −0.09 / −0.10 | +0.025 / +0.019 / +0.039 (11 / 5) |
| short 3 months | −0.02 / −0.08 / −0.13 | 0.00 / +0.01 / +0.01 | **+0.066 / +0.093 / +0.101** (13 / 3) |
| short 1 month | −0.02 / +0.06 / −0.04 | +0.06 / +0.08 / +0.01 | **+0.094 / +0.053 / +0.086** (15 / 1) |
| spatial 25% | −0.10 / −0.09 / −0.11 | −0.04 / −0.04 / −0.09 | −0.02 / −0.03 / −0.02 (2 / 5) |
| spatial 10% | −0.02 / −0.03 / −0.14 | −0.03 / −0.06 / −0.11 | −0.02 / −0.02 / −0.04 (3 / 8) |

**At sd 0.1, H4 holds for short history.**
- The slope of the EE3-P gain over severity is positive, with a country-block CI excluding 0, at h = 1 (both periods) and at h = 4 in 2022–24.
- The tighter prior also gives the best baseline under short history. For example, EE2-P at 3 months, h = 1, scores −3.46 vs −4.04 at sd 0.5. So the gain is not bought by handicapping EE2.
- **Reading:** ERA5 effects estimated in other countries transfer, and help when the target has under a year of history. This is the African use case.

**Spatial scarcity is still not supported** at any sd: there are more losses than wins at 25% and 10%.

**Not yet a result.**
- sd 0.1 was picked from the test periods. The sd must be chosen on a validation window, so that the test periods stay untouched; for example, the scarce levels with issue dates in 2019–20 scored before Test A.
- The finding also needs more than one mask replicate for spatial.

---

### 4.7 Validation-chosen prior sd and confirmatory test run (2026-12-23)

**Choice on V.** The validation period V has targets from 2019-01 to 2020-02, all issued before Test A. Stage 1 also ends before 2019.
- **Grid:** short and spatial families, slope sd 0.5 / 0.25 / 0.1 / 0.05.
- **Rule** (fixed before the V results): per pooled model and family, the best median log-score gain vs sd 0.5 over horizon × country × level, excluding the full level.
- **Outputs:** `outputs/adapt/phase4/validation/`, with the choice in `sd_selection.csv`.

| Family | EE2-P | EE3-P | EE0-P |
|---|---|---|---|
| short | 0.25 (+0.004) | 0.1 (+0.072) | 0.05 (+0.155) |
| spatial | 0.1 (+0.009) | 0.05 (+0.142) | 0.05 (+0.117) |

- The baseline barely depends on the sd. The ERA5 models need tight pooling.
- 0.05 is the edge of the grid, so smaller values were not tried.

**Confirmatory test run** at these sds: `outputs/adapt/phase4/confirm_vsd/{short,spatial}/`, via `--prior_sd_by_model`. All models are fitted in the same run, so the differences are paired.

EE3-P − EE2-P, median over country × period at h = 1 / 4 / 12, with significant wins / losses:

| Level | Short history | Spatial |
|---|---|---|
| full | +0.004 / +0.003 / +0.005 (9/5, 7/2, 7/1) | same |
| 24 months / 80% | +0.006 / +0.007 / −0.023 | +0.006 / +0.006 / +0.003 |
| 12 months / 50% | −0.010 / −0.001 / −0.047 (h = 12: 5/9) | +0.004 / +0.004 / 0.000 |
| 6 months / 25% | **+0.172 / +0.030 / +0.061** (16/1, 6/3, 11/5) | −0.011 / −0.008 / +0.006 |
| 3 months / 10% | **+0.325 / +0.113 / +0.051** (16/1, 13/2, 10/5) | +0.004 / +0.006 / −0.026 (h = 12: 4/8) |
| 1 month | +0.099 / +0.028 / +0.017 (12/2, 10/4, 7/3) | — |

**Slopes over severity** (country-block CI):
- **short, EE3-P:** h = 1: +0.086 [0.042, 0.134] in 2020–21 and +0.072 [0.024, 0.132] in 2022–24. h = 4, 2022–24: +0.023 [0.000, 0.049]. The other cells are not significant.
- **spatial, EE3-P:** the means are positive but driven by a few countries; the medians are about 0, and no CI excludes 0.

**Reading.**
- **H4 is supported for short history, below one year.** ERA5 effects pooled from other countries add up to +0.1 to +0.3 log score per unit-week at h = 1 and +0.03 to +0.11 at h = 4, when the target has 3–6 months of reports.
- With 12–24 months there is no gain, and at h = 12 a small loss.
- **H4 is not supported for spatial scarcity.** With tight pooling the ERA5 terms no longer hurt, but they do not help either.
- **EE0-P (no case history)** still loses at h = 1 and 4 at every level. At h = 12 with 3–6 months of history it gains (median +0.06 to +0.21, 9–10 wins vs 5–9 losses).

**Remaining caveats.**
- sd 0.05 is at the edge of the grid.
- Spatial uses one mask replicate.
- Delay, intermittent, blocks and outdated were not rerun at the chosen sds (they ran at 0.5, §4.5).
- Panama, a final held-out target, is among the scored countries. It is not used in the choice, since V is a different period, but it does supply stage-1 sources for the others.

### 4.8 Remaining scarcity families at the validation-chosen sd (2026-12-23; paper 2)

The prior sd was chosen on period V (`outputs/adapt/phase4/validation_rest/sd_selection.csv`):
- delay, intermittent and blocks: EE2-P 0.25, EE3-P 0.1, EE0-P 0.05;
- outdated: EE2-P 0.5, EE3-P 0.1, EE0-P 0.05.

The test runs on A and B are in `outputs/adapt/phase4/confirm_vsd/{delay,intermittent,blocks,outdated,spatial_reps}/`. `spatial_reps` uses 3 random draws of the withheld units, with sds EE2-P 0.1, EE3-P 0.05 and EE0-P 0.05.

Median EE3-P − EE2-P log-score gain over the country × period cells:

| family | h1 | h4 | h12 |
|---|---|---|---|
| full information | +0.004 | +0.003 | +0.005 |
| delay 2–12 w | +0.005 to +0.021 | +0.007 to +0.024 | +0.006 to +0.009 |
| intermittent p 0.25 / 0.5 | +0.008 / +0.003 | +0.004 / +0.005 | +0.005 / +0.009 |
| blocks p 0.25 / 0.5 | −0.007 / +0.010 | +0.001 / −0.002 | +0.008 / −0.002 |
| outdated (fit ≤ 2016) | +0.003 | +0.006 | −0.002 |
| spatial 80–10 %, 3 draws | −0.003 to +0.010 | −0.004 to +0.006 | −0.001 to +0.001 |

- **EE3-P slope over severity:**
  - The confidence interval includes 0 in every family except two cells: delay h4 A, at +0.007 [0.000, 0.015], and outdated h12 A, negative at −0.022 [−0.039, −0.003].
  - Spatial with 3 draws: the mean slope is about +0.06, but every interval includes 0 and only 3–7 of 10–11 countries are positive. This confirms the single-draw §4.7 result: there is no spatial effect.
- **EE0-P (environment, no case history):**
  - EE0-P is always worse than EE2-P. The deficit shrinks steadily with severity (e.g. h1: full −0.66, 10 % spatial −0.06, blocks p 0.5 −0.14, delay 12 w −0.04).
  - Its slopes are positive, with intervals that exclude 0, in delay, intermittent, blocks and spatial (not outdated).
  - So what grows with scarcity is the loss of value of case history, not the value of adding environment to it.
- **Conclusion for H4:** environment added to case history (EE3-P vs EE2-P) helps only with short local history (< 1 year; §4.7). Under delay, intermittent or blocked reporting, partial spatial coverage or an outdated fit it adds nothing. As case history degrades, the environment-only model closes most of its gap to the case-based one but does not overtake it.

## 5. Phase 5: context-conditioned transfer and historical analogs (CPU first)

**Hypothesis H5.** For a target at a given time, a subset of historical source domains (country-years, seasons, district-windows) is more informative than indiscriminate pooling. Surveillance similarity governs the transfer of **calibration**; environmental similarity governs the transfer of **relative risk and dynamics**.

### 5.1 Context table

The unit-time context is built from layers that already exist, plus new country-level data:

| Dimension | Static or slow | Time-varying | Source |
|---|---|---|---|
| Surveillance | surveillance-capacity raster | reporting completeness of the past 13 weeks; first-level or Admin2; explicit zeros | `data/riskmaps/Surveillance_map_wmean_4326.tif`; the case panel |
| Environment | land cover, elevation | ERA5 level and anomaly at the issue date (Phase 3 winner) | `data/land_cover_latam_ext`, ERA5 table |
| Socioeconomic | population density, travel time, nightlights, piped water | — | GPWv4, `data/FAO/travel_time_log1p.tif`, VIIRS, `scripts/build_piped_water_zones.py` |
| Epidemiological | — | EE2 out-of-fold B, recent incidence, weeks since last epidemic | the EE panel |
| Institutional (new) | health expenditure, physicians per 10k | — | World Bank WDI, to download |

### 5.2 5A: transferability matrices

- **Units of transfer:**
  - country → country, using per-source EE2-pooled models and GLM residuals: an 11 × 11 matrix;
  - country-year → country-year for the residual models;
  - S1 → targets as the only deep-model column.
- **Metrics:** each matrix cell gets
  - uncalibrated log score;
  - log score after intercept + dispersion calibration;
  - spatial and temporal Spearman;
  - residual skill over EE2.
- **Explaining success:** regularised regression of the matrix cells on the context distances, with source-country random effects. Similarity weights are learned with nested leave-one-source-out validation, and the target's outcomes are never used.

### 5.3 5B: model-free analog forecasting

For each target unit and issue date:
1. Build the context at o.
2. Retrieve the K nearest source unit-windows: KD-tree on standardised context, donor windows ending at or before the donor's own data availability, from source domains only.
3. Estimate the correction R and set μ = B · R.

**Primary estimator.** Estimate R by NB likelihood with offset log B_j over the donors, weights w_j and a Gaussian prior on log R centred at 0 (κ ↔ prior precision). This handles zero truncation exactly. The ratio estimator

R = (Σ w_j Y_j + κ) / (Σ w_j B̃_j + κ),  with B̃_j = E[Y | Y > 0] on truncated donor rows,

is a cheap check.

**Retrieval variants:**
- environmental-only;
- environmental + socioeconomic + surveillance + epidemiological.

**Controls:**
- random donors;
- season-matched donors (same week of year);
- the unweighted mean residual of all donors.

**Scenarios:**
- zero-shot, with B from the pooled hierarchical EE2;
- limited local surveillance, with B from the target's short history, as in Phase 4.

**Go/no-go to 5C:** context-weighted analogs beat random donors, season matching and the unweighted residual (paired interval excluding 0) in at least 6 of the 10 targets, at h = 4 or 12.

### 5.4 5C: similarity-weighted neural training (GPU, conditional)

- **Configurations:** global pooled; random source subsets of equal size; top-K countries; top-K country-years; similar district-windows; soft weights; global pretraining followed by fine-tuning on source analogs.
- **Controls:** the same number of training rows and the same compute.
- **Target labels:** never used, except in a separately labelled few-shot scenario.
- **Implementation:** a new `--source_weights CSV` (per-row loss weights) in `training.py`.
- **Deferred:** optimal transport, learned retrieval embeddings and mixture-of-experts.

---

## 6. Phase 6: original personalisation experiments, now conditional (GPU)

| Experiment | Condition | Notes |
|---|---|---|
| D (head-only) and E1 (full sequential fine-tuning) | run as a diagnostic now if GPU time allows; COL, PER, PAN only | same supports as A_alpha; tests whether representation-level gains remain after calibration |
| Personalised residuals | Phase 2 shows residual skill, or Phase 4 finds conditions where environment helps | plan §5 |
| Hierarchical personalisation | preferred over neural heads | country intercept and dispersion with priors informed by the §5.1 surveillance and socioeconomic covariates |
| Meta-learning (ANIL etc.) | only if D/E1 beat A_alpha at equal support by > 0.1 log score in at least 3 countries | if 5B works, tasks = country-season or district-window, not countries |

---

## 7. Safeguards (all phases)

- **Information at the issue date:** features, baselines, calibration and analog donors use only information available at the target's issue date. Donor windows must end at or before that date.
- **Final held-out targets** (Panama; plus any country chosen as final) are excluded from model selection, similarity learning and hyperparameter choice.
- **Scenarios reported separately:** zero-shot, few-shot calibration, and forecasting with ongoing surveillance.
- **Source-selection comparisons** fix the training-row count and compute.
- **Separate metric families:** probabilistic calibration (PIT, coverage), point accuracy, and discrimination (spatial, temporal, outbreak) are reported separately.
- **Uncertainty:** Admin1-cluster and week-block bootstraps; equal-weight macro averages across countries.
- **Zero truncation** is modelled explicitly in every likelihood, and in every donor ratio.
- **No causal reading:** calibration parameters, similarity weights and surveillance proxies are never interpreted as causal effects.

---

## 8. Order of work (no GPU until decision points)

1. Finish the EE port: label cache, checks, scores at h = 1, 4, 12. Add the rolling-origin option and EE2-recal.
2. Build the ERA5 unit-week table, 2001–2024, with the 2001–2010 climatology.
3. Phase 2: EE3, DLNM, GAM and the regime strata.
4. In parallel, prepare (not submit) the S4 2013–2019 inference dumps for EE2 + V15. Submit after your go-ahead, since they are cheap.
5. Phase 3 representations: absolute and residual targets, within and across countries.
6. Phase 4 scarcity grid and dynamic calibration.
7. Phase 5A matrices, then 5B analogs, then the 5C decision.
8. Phase 6 diagnostics (D/E1) whenever GPU time is available; they do not block anything.
