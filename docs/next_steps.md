# Next steps (planned 2026-11-23)

Working plan for the next experiments. Each section states the question, the design, the code still
needed, the runs, and the reading rule to fix **before** fitting. Update the status lines as runs finish.
Results go to `docs/experiments_log.md` once read.

## 0. Pending decision: base configuration

All three experiments need one base configuration. It depends on runs already submitted:

| Job | Run | Status |
|---|---|---|
| 182791 | C1: B without travel time and surveillance | queued |
| 182792 | C2: B with only elevation and slope standardised | queued |
| 182795, 182796 | V0-NB-GPW seeds 1, 2 (noise yardstick) | queued |
| 182793, 182794 | B seeds 1, 2 | **held** (`qrls` or `qdel` after C1/C2) |

Facts so far (paired Admin1 bootstrap, `outputs/bootstrap_test_metrics/`, one seed each):
NB −0.049 and GPW exposure −0.074 RMSLE vs V0 (both significant); static normalisation +0.055 (hurts
2022-24); population channel −0.033 vs its control; B is +0.022 [+0.002, +0.044] RMSLE behind V0-NB-GPW
but has far smaller extremes (Santa Catarina 10697 max 846 vs 40,409 cases/week).

**C1/C2/seeds done 2026-11-24** (global RMSLE, 4-country test, `outputs/bootstrap_test_metrics/`):
V0-NB-GPW 1.251 / 1.281 / 1.327 over three runs (mean 1.286, SD 0.039); A 1.306; **B 1.273**; C1 1.297;
C2 1.286. Seed noise (up to 0.077) exceeds most configuration differences, and the Admin1 bootstrap does
not include it (seed-vs-seed differences are "significant" there). B vs V0-NB-GPW is undetectable with
one B run (B − seed mean ≈ −0.013). Santa Catarina 10697 blows up in every V0-NB-GPW seed (40k / 5.3k /
3.1k cases/week); B 846, C1 1,123, C2 3,091. Recommendation: release the B seeds (or seed C1 instead).

**B seeds done 2026-11-24** (182793, 182794): B 1.273 / 1.258 / 1.272 (mean **1.267 ± 0.009**) vs V0-NB-GPW
1.251 / 1.281 / 1.327 (1.286 ± 0.039). Mean difference -0.019 (state CI [-0.032, -0.005]; seed Welch p = 0.48,
3 vs 3); gain in 2022-24 (-0.02 to -0.045), parity 2020-21. B is ~4x more stable across seeds. Santa Catarina
10697 max weekly prediction: B 846 / 10,104 / 840; V0-NB-GPW 40,409 / 5,291 / 3,149 -> reduced, not solved.
**Decision: base = B.** Open fix before Africa: sparse-pixel blow-up (try zone-level exposure first, then
population-weight floor or NB alpha floor).

**Rule:** base = V0-NB-GPW unless C1 or C2 matches it on RMSLE (paired difference within the V0-NB-GPW
seed spread) while keeping B's tail control; then that variant, and the held B seeds are replaced by its
seeds. E1 uses **Brazil-only training** of the base (`--countries BRAZIL`); E2 uses the existing V0-BR
configuration instead (see E2).

## Suggested order

1. **E3 covariate overlap** – no training, uses existing hold-out predictions; also defines the
   similarity score reused by E1/E2.
2. **E2 leave-one-region-out in Brazil** – small code change, 5 runs (V0-BR config; reference 179381
   exists, so E2 does not wait for the base decision).
3. **E1 censoring** – larger code change, 6 runs (+4 optional).

---

## E1. Censoring experiment (Brazil only)

**Question.** Does losing explicit zeros (as in Argentina, Colombia and Peru, which report positive
weeks only) by itself reduce skill? Does the ecological-suppression term offset the damage?

**Why Brazil only.** Explicit zeros exist only in Brazil, and only up to 2021 (test dumps: 74-77 % of
Brazilian district-weeks are zeros in 2020-21; none after 2022, none in any year for ARG/COL/PER).
Peru's zeros are not reliable. Split19 fits: train 2012-2018 and Test A (rest of 2020 + 2021) both
contain Brazilian zeros.

**Design.**
- Manipulate training (and validation) labels only; the test set keeps its true zeros.
- Censoring share p ∈ {0, 0.5, 1.0} (optional 0.25, 0.75). p = 1 is "Brazil reported like Colombia".
- **Censoring unit (decision needed):**
  - (a) *district-year blocks* – primary. All zero weeks of a district-year become missing and the
    remaining positive weeks of that block are flagged zero-truncated, mimicking a district that only
    notifies when it has cases.
  - (b) *random district-weeks* – sensitivity only. Missing completely at random; unrealistic.
- Censored labels are handled the way ARG/COL/PER already are: zeros → NaN and the block's positives
  enter the zero-truncated likelihood (negated-label flag).
- Suppression term: `--suppression_weight 5.0` (as base) vs `0`.
- **Runs:** 3 p × 2 suppression = 6 (+4 for p = 0.25/0.75). Fixed `--censor_seed` so all runs censor
  the same blocks at a given p.

**Metrics** (Brazil Test A with true zeros, plus Test B): zero-week AUC, mean λ in zero weeks (false
alarms), RMSLE on positive weeks, RMSLE overall; paired Admin1 bootstrap
(`scripts/bootstrap_test_metrics.py`, Brazil scope).

**Reading rule (fix before fitting).** Skill declines monotonically from p = 0 to p = 1 with the p = 1
vs p = 0 paired CI excluding 0 → loss of zeros alone harms skill (supports the title's claim). The
suppression term "offsets the damage" if the p = 1 − p = 0 gap is smaller with suppression than without,
with a paired CI on that difference-in-differences excluding 0.

**Code needed (`training.py`).** `--censor_zero_share p`, `--censor_unit {district_year, week}`,
`--censor_seed`, `--censor_countries BRAZIL`, `--censor_until <val_end>`. Applied right after labels are
loaded, before patch selection, reusing the existing negated-label truncation flag. Unit test on a tiny
synthetic cube: the share of censored zero weeks equals p, positives are unchanged in value, test weeks
untouched.

**Caveat.** Real missing zeros are not random. Block censoring is closer to reality but still assigns
censoring independently of incidence. A follow-up could censor low-incidence districts first (MNAR).

---

**E1 status: done 2026-11-24** (`scripts/e1_e2_analysis.py`, `outputs/e1_e2/`; Admin1 bootstrap, 26 states).
p0 -> p1: zero-week AUC -0.046 (sup5) / -0.024 (sup0); mean lam in true-zero weeks 0.62 -> 2.40 / 0.37 -> 2.32;
district Spearman Test A -0.065 / -0.080, Test B -0.060 / -0.108 (all CIs exclude 0); RMSLE on positive weeks
improves (level shift, more predicted cases everywhere). p0.5 effects smaller (graded). **Supports the claim**
that positive-only reporting degrades zero detection and ranking. Suppression does **not** offset: at p1 sup5 vs
sup0 ~ 0 on every metric; DiD mixed (AUC loss larger with suppression, false-alarm rise and Test-B ranking loss
smaller). Caveats: one seed; Poisson (NB repeat would strengthen).

## E2. Leave-one-region-out inside Brazil

**Question.** Within one national notification system (SINAN), does skill also drop when a whole
macro-region is held out? If yes, the limit is spatial generalisation rather than surveillance.

**Regions.** From OpenDengue `IBGE_code`, whose first digit is the macro-region (1 North, 2 Northeast,
3 Southeast, 4 South, 5 Centre-West). Verified 2026-11-23: 5,462 of 5,501 Brazilian cube districts
map directly (Centre-West 446 / 4 states, North 448 / 7, Northeast 1,780 / 9, South 1,125 / 3,
Southeast 1,663 / 4); the 39 others take their state's region.

**Design.**
- One run per held-out region: labels of the region masked in training and validation, and its
  districts entered as zone −1 (as in `--holdout_train_countries`), scored on that region in the test
  period with true zone ids for scoring.
- **Configuration: V0-BR (job 179381, Brazil-only, Poisson, split19), not the new base** (decided
  2026-11-23). Reference = 179381 itself, scored on each region (in-sample); it already has test dumps.
  Reasons: identical config to the reference is what matters; the country hold-out drops were measured
  with V0-BR, so region vs country is like-for-like; for Brazil-only training V0-BR beats V0-NB-BR
  (paired bootstrap, Brazil: V0-NB-BR − V0-BR = +0.100 RMSLE [+0.045, +0.140]); and E2 no longer waits
  for the C1/C2 base decision. A second pass with the final base only if results are borderline.
- Priority if short on compute: **South** (closest to Argentina), then North (most remote climate).
- **Runs:** 5 hold-outs (reference exists).

**E2 South status: done 2026-11-24** (district bootstrap; South has 3 states). Held-out vs in-sample on South:
Test A zero-week AUC 0.75 -> 0.56 (-0.19 [-0.23, -0.16]), district Spearman 0.62 -> 0.07 (-0.55), RMSLE +0.26;
Test B (2022-24 epidemics) Spearman 0.906 -> 0.902 (no drop), RMSLE +0.19. Control (rest of Brazil) ~ unchanged.
Country hold-outs (V0 4c vs V0-BR) Test A Spearman: COL -0.38, PER -0.21, ARG -0.08; Test B: +0.02 / -0.09 / -0.15.
**Reading:** in low-incidence years the within-Brazil regional drop exceeds every country drop -> spatial
generalisation is a major limit by itself; in epidemic years ranking transfers within Brazil but not across
countries. Next: a second region (North) to check generality.

**Metrics.** Per region: RMSLE, district-level Spearman of totals, zero-week AUC (Test A), held-out
minus in-sample, with an Admin1 (state) bootstrap inside the region. Compare the size of the drop with
the country hold-outs (V0-BR on held-out countries: Colombia ρ 0.41 → −0.05, Peru 0.54 → 0.11, Argentina
negative for both; `outputs/pseudo_negative_label_check/holdout_countries.csv`).

**Reading rule.** Regional drops comparable to the country drops → spatial generalisation is the main
limit. Regional drops small while country drops are large → differences in reporting/surveillance
across countries are the main limit.

**Code needed.** A region-level analogue of the country hold-out: `--holdout_zones_csv <csv of zone
ids>` masking those labels in training and validation and mapping them to −1 in the zone input; reuse
the test-time `_ZONE_INPUT_LUT` path. Write `data/brazil_macroregions.csv` (zone, state, region) from
the mapping above.

**Caveats.** Same system but not same completeness: SINAN reporting quality varies by state, so report
the surveillance index by region alongside. Patches straddling a region border see the held-out area's
inputs but not its labels; add a buffer (e.g. one patch width) as a sensitivity if results are borderline.

---

## E3. Covariate-overlap check

**Question.** Does transfer work where the target environment resembles the training domain?

**Similarity score** (per target district), two versions:
1. *Domain classifier* (adversarial validation): gradient-boosted classifier separating training
   districts from target districts; out-of-fold probability of "training-like". Overall AUC = how
   separable the domains are.
2. *Nearest-neighbour distance* in standardised covariate space to the training districts (k = 10).

**Covariates** = what the model sees, at district level: ERA5-Land climatology (t2m, tp, rh, swvl1),
elevation, slope, land-cover fractions (the dominant model input), log population density, night lights,
travel time. Most exist in `outputs/s1_validation/tables/zones_all.parquet`,
`cache/viirs_zone_covariates.parquet`, and the LC group tables.

**Analysis.** Skill by similarity tercile (RMSLE, Spearman, bias) for:
- held-out countries (existing V0-BR / V0-NB-BR hold-out scoring: jobs 179633, 180878);
- held-out Brazilian regions (after E2);
- Africa: descriptive only, the share of African districts per tercile (Africa district covariates
  still need building: ERA5 Africa, LC, terrain).

**Reading rule.** Skill improving monotonically from the low to the high similarity tercile → transfer
works where environments resemble the training domain. Flat across terciles → dissimilarity is not
what limits transfer (points back to reporting, E1).

**Status: done 2026-11-23 (Latin America)** – `scripts/covariate_overlap.py`, outputs in
`outputs/covariate_overlap/`. V0-BR hold-out (179633 dumps), 933 of 935 target districts (COL 614, ARG 256,
PER 63). VIIRS dropped from the primary covariates (missing for 91 % of Colombian districts, cloud-driven;
`--with_viirs` sensitivity agrees). Skill uses the expected count given a report, lam/(1-exp(-lam)), since
targets report positive weeks only.
- Domains are almost perfectly separable: out-of-fold domain-classifier AUC 0.99 (median P(Brazil-like) of
  targets 0.02-0.07), so there are no truly in-domain targets; terciles span degrees of out-of-domain.
- Raw terciles go the *wrong* way: least similar tercile best (RMSLE 0.81, Spearman 0.96 vs 1.51 / 0.83 in
  the most similar; pooled high-low Spearman -0.13 [-0.22, -0.04]).
- Cause: similarity tracks incidence (Spearman 0.38) and error scales with incidence. District regression
  with country FE and Admin1-clustered SE: similarity effect per SD +0.100 [+0.046, +0.154] without, and
  **+0.008 [-0.012, +0.028] with log mean incidence** (kNN score: +0.003). abs log-ratio of totals: same.
- **Reading:** flat once incidence is accounted for -> environmental dissimilarity is not what limits
  transfer to ARG/COL/PER (as far as this can be tested with no overlapping districts). Points to
  reporting/scale (E1) and spatial generalisation within one system (E2).

---

## Decisions (user, 2026-11-23) and submitted jobs
- E1: district-year blocks (primary), validation censored too, p ∈ {0, 0.5, 1} x suppression {5, 0};
  **V0-BR configuration** (same as E2; Brazil-only V0-BR beats V0-NB-BR). Caveat: truncated Poisson is
  not robust to overdispersion; repeat with NB if the curve is ambiguous.
  Jobs: 182804 reference (V0-BR 179381 ep24 re-scored on the Brazil-only test with dumps = p0/sup5),
  182805 p0.5/sup5, 182806 p1/sup5, 182807 p0/sup0, 182808 p0.5/sup0, 182809 p1/sup0.
  Code: `training.py --censor_zero_share/--censor_seed/--censor_countries/--censor_until`
  (`censor_zero_block`s unit-tested on synthetic data: share tracks p, nesting across p, test untouched).
- E2: **South only** for now. 182810 trains V0-BR minus South (`--exclude_zones_csv
  data/holdout_zones_south.csv`, 1,159 districts incl. 34 small ones assigned by nearest centroid);
  182811 scores it (afterok; best epoch read from the training log), full cube, South as unseen.
  Reference: 179381's hold-out dumps (job 179633). Regions: `scripts/build_brazil_macroregions.py`.
- E3: Latin America only: Brazil (training domain) vs Argentina, Colombia, Peru (targets), covariates
  averaged over the training window only (2012 to 2020-03-02, end of validation).

## Known follow-ups not covered here
- `predict_africa_2024.py` and the hold-out scorer do not apply `--normalize_static` yet; needed before
  scoring any normalised checkpoint (A, B, C1, C2) outside training.py.
- Travel time and surveillance get ~0 importance even when visible (permutation 182604/182605).

---

## Paper 2 additions (2026-12-12)

User decisions: E2 North yes, E1 second seed yes, re-run the ecological-mask post-processing on the
split19 hold-out dumps; target journal Nature Communications.

| Job | Script | What |
|---|---|---|
| 194645 | `submit_e2_holdout_north_train.pbs` | E2 North: V0-BR minus North (449 districts) |
| 194646 | `submit_e2_holdout_north_score.pbs` | scores 194645 (afterok), North as unseen |
| 194647 | `submit_e1_censor_p0_sup5_seed1.pbs` | E1 p0 / sup5, `--seed 1` (replicate of 179381) |
| 194648 | `submit_e1_censor_p0_sup0_seed1.pbs` | E1 p0 / sup0, `--seed 1` |
| 194649 | `submit_e1_censor_p1_sup5_seed1.pbs` | E1 p1 / sup5, `--seed 1` |
| 194650 | `submit_e1_censor_p1_sup0_seed1.pbs` | E1 p1 / sup0, `--seed 1` |

E1 replicates keep `--censor_seed 0` (same censored blocks), so seed 1 varies only init and data order.
The p0.5 arm is not replicated.

Weekly dumps for `scripts/extended_metrics.py`, each `afterok` on its training job (`-v TRAIN_JOB=<job>`):
194653 `submit_weekly_dump_E2_north.pbs` (after 194645), 194654-194657 `submit_weekly_dump_E1_{p0,p1}_{sup5,sup0}_seed1.pbs`
(after 194647-194650). Copy `outputs/weekly_dumps/<label>/` back when done.

Ecological-mask post-processing re-run: `scripts/pseudo_neg_postprocess.py` (rules in its docstring), on the
weekly dumps of HOLD (179381 scored with ARG/COL/PER unseen), V0-4c (179159) and B (182400) ->
`outputs/pseudo_neg_postprocess/scores.csv`.

**Post-processing re-run done 2026-12-12** (`outputs/pseudo_neg_postprocess/scores.csv`, Admin1 bootstrap 200).
HOLD = Brazil-only model, ARG/COL/PER unseen. A / B = Test A / Test B.
- Mask validity (observed): Argentina flagged reported weeks are low-count (mean 8.9 vs 29.0 / 23 vs 75; 7-8 % of
  cases in 20-22 % of rows); Brazil 13 % / 7.5 % of cases in 28 % / 18.5 % of rows; Colombia flags only 2-3 % of
  rows, no contrast; **Peru Test B fails** (flagged mean 123 vs 33, 40 % of cases): the calendar mask misses the
  anomalous 2023 coastal epidemic.
- Discrimination (AUC, non-flagged > flagged): HOLD Argentina 0.59 [0.48, 0.69] / 0.61 [0.54, 0.67]; Brazil (seen)
  0.62 / 0.66; Colombia 0.59 [0.50, 0.69] / 0.54 n.s.; Peru n.s. B (4-country base): Argentina 0.71 / 0.74.
  **The old-cube result (Argentina flagged predicted higher) does not reproduce.**
- Post-processing (flagged -> 0), HOLD: Argentina +0.085 [+0.04, +0.13] / +0.14 [+0.10, +0.20]; Brazil hurts
  (-0.10 Test A); Colombia none; Peru +0.08 A, -0.14 B. Helps only where the model was blind and the mask is valid.
- Non-flagged within-week spatial rho, HOLD vs V0-4c: ARG 0.21/0.09 vs 0.25/0.13; COL 0.15/0.22 vs 0.29/0.36;
  PER 0.16/0.13 vs 0.26/0.19; Brazil in-domain 0.17/0.22. District rho: COL ~0/0.19 vs 0.41/0.39.
  **Within-week ranking partly transfers; between-district (baseline-level) ranking does not.** Revises the
  old "spatial skill is domain-locked" framing.

Tables: `scripts/paper2_tables.py` -> `outputs/paper2_tables/T1..T8.{tex,csv}` (2026-12-12). Open points from the
first build: (1) B does not beat naive in-sample baselines on ranking (district previous year: district rho
0.67/0.71 vs B 0.42/0.51); (2) with the extended metrics (incidence, expected count given a report) the
country hold-out drop is small for Colombia (district rho 0.85 -> 0.86) and large for Peru (B: 0.51 -> 0.20),
unlike the count-based holdout_countries.csv (Colombia 0.41 -> -0.05); (3) E3 incidence-controlled regression
not saved; (4) B's population static channel not in the permutation JSON.

First-time districts (`scripts/first_time_districts.py`, 2026-12-12; outputs/first_time_districts/):
- Presence test not estimable: Brazil has no fully reported zero-case district-years. "Zero years" in the cube
  carry 1-2 reported weeks (calendar-boundary spillover; 370 in 2019, 459 in 2020); years with cases carry
  50-52. Brazil's explicit zeros are within-season zeros only (relevant to the E1 framing).
- Conditional (new = no record in Y-1, scored if it reports in Y): no country-period where the model beats the
  neighbour rule (IDW previous-year incidence of 10 nearest districts). Neighbour rule better in Brazil Test B
  (capture eff B -0.08 [-0.15, -0.05]; NB-GPW -0.04 [-0.08, -0.003]) and Argentina Test A (B -0.60 [-0.92, -0.04]).
  Colombia at ceiling for every predictor incl. the population floor (rho 0.88-0.99): positive-only reporting
  + incidence ranking makes small new districts rank by 1/population, so the comparison is uninformative there.
  Peru < 20 district-seasons per period.

---

## E4. Persistence + contagion + environment forecast model (planned 2026-12-12)

**Question.** Once a forecast uses the district's own recent cases (persistence) and its neighbours' recent
cases (contagion), do environmental covariates still improve it, at 4- and 12-week horizons?
(User decisions 2026-12-12: horizons 4 and 12 weeks first; E4 goes into paper 2, arc diagnosis -> remedy.)

**Model.** Negative-binomial (NB2) log-linear autoregressive count model per district-week, forecasting week t
from origin t − h, h ∈ {4, 12}. Offset log population. Dispersion by profile ML (moment estimates failed before,
see the S1 validation notes). Positive-only rows (ARG/COL/PER; Brazil from 2022) use the zero-truncated
likelihood, as in training. Fitted per country (in-sample) and on Brazil only (transfer to ARG/COL/PER, whose
history terms use their own past reports).

**Terms, all known at the origin t − h:**
- persistence: log1p mean weekly reported cases over weeks [t−h−3, t−h]; log1p cases in week t−52 (same week
  last year); indicators "district reported in that window" / "reported at t−52" (missing ≠ zero).
- contagion: log1p of the inverse-distance-weighted mean weekly incidence per 100k of the 10 nearest districts
  (same country) over [t−h−3, t−h], missing reports counted as no cases; share of those neighbours reporting.
- seasonality: two Fourier pairs of the target week of year (country-specific).
- environment: ERA5-Land district-month t2m, rh, tp, swvl1 for the last two complete months before the origin
  (standardised on the training years), elevation.

**Nested models.** M1 persistence + contagion; M2 = M1 + seasonality; M3 = M2 + environment.
Also reported: M0 environment + seasonality only (the current model's information set, no case history).

**Split.** Fit on targets in 2012–2018 (validation 2019–2020-03-02 only for checks); score Test A (2020-03..2021)
and Test B (2022–24), each origin using only data up to t − h.

**Metrics.** Primary: mean held-out NB log score per district-week (proper score for nested comparison).
Secondary: RMSLE, capture_pop20_eff, within_week_spearman, spearman_incidence (eval_metrics conventions,
expected count given a report on positive-only rows); every ranking result also against the population floor.

**Reading rule (fixed before fitting).** The environment improves the forecast at horizon h in a country-period
if M3 − M2 log score has an Admin1-bootstrap CI above 0. It "works better" overall if this holds in Brazil
(enough data) at h = 12 and the secondary metrics do not move the other way. Seasonality vs environment is
read the same way (M2 − M1). Transfer is read separately.

**Code.** `scripts/e4_forecast_model.py` (custom NB2 with optional zero truncation, analytic gradient,
unit-tested against statsmodels on non-truncated data). ERA5 2023–24 district months extracted with
`scripts/s1_validation/followups/era5_zone_months_extend.py --years 2023 2024`.

**E4 status: first run done 2026-12-12** (`outputs/e4_forecast/`; all fits converged; Argentina in-sample not
estimable, 246 training rows). Held-out log score per district-week, Admin1 bootstrap:
- History (M1 vs M0) dominates at h = 4 in every country (Brazil A +0.09, B +0.22). At h = 12 it is weaker and in
  Brazil reverses (A -0.02, B -0.16): 12-week-old history misleads in the 2022-24 epidemics.
- Environment on top of history and season (M3 - M2), h = 4 / h = 12:
  Brazil A +0.007 [+0.002, +0.012] / +0.008 [+0.005, +0.012]; Brazil B +0.007 [-0.005, +0.018] / -0.066 [-0.161, +0.003];
  Colombia B +0.009 / +0.015 (CIs > 0); Peru B +0.062 / +0.082 (CIs > 0); transfer from Brazil: positive in
  Argentina B, Colombia B, Peru B at both horizons (CIs > 0).
- Reading rule: met for Brazil h = 12 in Test A (secondary metrics agree: capture eff 0.55 -> 0.61, RMSLE 0.99 -> 0.97,
  rankings flat); NOT met in Test B (point estimate negative). Effect is small next to history (+0.008 vs +0.09 nats).
- Brazil Test A, M3 h = 4: district rho 0.79, within-week rho 0.43, capture eff 0.72 (deep model B: 0.42 / 0.23 / 0.30;
  previous-year rule 0.67 / 0.31 / 0.67) — rows differ (all reported district-weeks vs dump rows); a same-row
  comparison is still needed before any claim.
- Open: Brazil Test B capture eff is low for every E4 model (0.17-0.22); Brazil B h = 12 environment penalty
  (check 2023-24 climate outside the training range).

**E4 same-row comparison (2026-12-12, `--mode compare`, outputs/e4_forecast/same_rows_*.csv):** deep model B's
weekly-dump rows that also have the previous-year rule (Brazil A 231k ... Argentina A 366 rows). E4 M3 at h = 4 vs
deep B: district rho better in all countries (Brazil +0.44/+0.33, Peru +0.40/+0.63, Colombia +0.07/+0.21,
Argentina-from-Brazil B +0.68), within-week rho better except Colombia A, RMSLE lower everywhere, capture eff
better in Brazil (+0.42/+0.20) and Argentina B (+0.48), n.s. elsewhere. vs previous-year rule (Brazil): district
rho +0.15/+0.10, within-week +0.21/+0.22, RMSLE -0.32/-0.29, capture tie (+0.03/-0.05 n.s.). Colombia:
within-week rho worse than previous year in A (-0.18). At h = 12, Brazil B capture is worse than previous year
(-0.17 [-0.34, -0.04]). Small countries: capture CIs very wide.

**E4 contributions (`--mode ablation`, outputs/e4_forecast/ablation.csv):** log-score loss when a group is dropped
from M3 (refit). h = 4: own history largest everywhere (Brazil +0.06/+0.10, Colombia +0.09/+0.11, Peru
+0.15/+0.17); neighbours second (Brazil +0.03/+0.08); environment small but > 0 in Brazil A (+0.007), Peru
(+0.03/+0.06), Colombia B, all transfer B fits. h = 12: own history shrinks (Brazil +0.009/+0.005), season
becomes the largest in Brazil (+0.03/+0.15), environment > 0 in Brazil A, Colombia B, Peru B and transfers to
Argentina B, Colombia B, Peru B; < 0 (n.s.) in Brazil B.
- **Drop-one contributions** (`outputs/e4_forecast_v2/`, 2026-12-12; log-score loss when a group is removed from M3,
  reproduces v1 M3 - M2 within 4e-5): at h = 4 own history is the largest contribution in every in-sample fit
  (Brazil +0.06/+0.10, Colombia +0.09/+0.11, Peru +0.15/+0.17), neighbours second (Brazil +0.03/+0.08),
  environment smallest in Brazil (+0.007) but comparable to neighbours in Peru (+0.03/+0.06) and the largest
  group for Brazil -> Argentina (+0.045/+0.065). At h = 12 all contributions shrink; in transfer to Peru and
  Argentina the neighbour term can hurt (Brazil -> Peru A -0.19).
- **Same-row comparison** (`scripts/e4_same_rows.py`, `outputs/e4_same_rows/`): cube y and dump obs agree on 100 %
  of 433,725 rows. Re-run with a recent-cases rule (mean of weeks t-h-3..t-h) as the fair naive competitor.
- **Same-row result with the recent-cases rule (2026-12-12): the naive rule beats E4 M3** at h = 4 in every country
  on RMSLE (Brazil A 0.60 vs 0.70), within-week rho (Brazil B 0.62 vs 0.48) and district rho; same at h = 12 on
  most metrics. Two consequences:
  (1) District-level period aggregates (spearman_incidence, capture_pop20_eff) cannot judge short-horizon
      forecasts: a 4-week-lagged series has almost the same 2-year district totals as the target (rule reaches
      capture eff ~1.0). Use week-level metrics (log score, RMSLE, within-week rho) for E4.
  (2) E4 v1 is misspecified: history enters as log1p(counts) next to an offset log(population), so the model
      cannot reproduce "next weeks = recent weeks" (it would need coefficient 1 on log counts and no offset).
      Fix before reading the environment effect further: history in per-capita form, or the additive
      endemic-epidemic form (mu = pop*exp(endemic) + phi*own_recent + psi*nbr_recent), which nests the naive rule.
  The environment results (M3 - M2) were measured inside the misspecified model and must be re-checked.
- **E4 endemic-epidemic refit (2026-12-13)**: `scripts/e4_forecast_model.py --mode ee` (AdditiveNegBinRegression,
  E4EndemicEpidemic; tests in tests/test_e4_negbin.py incl. gradient check and naive-rule nesting, 7/7 pass).
  Models EE0 (endemic season+env), EE1 (own + last-year + neighbour, constant rates), EE2 (+season), EE3 (+env in
  endemic and own rate), EE3-pers, EE3-cont, naive (recent-cases rule, alpha only). Outputs outputs/e4_ee/;
  same rows in outputs/e4_ee_same_rows/ (`e4_same_rows.py --models EE3 EE2`). Reading rule unchanged (EE3 - EE2),
  plus EE3 - naive must be > 0 for the model to be worth reporting.
- HPC jobs 194645-194657 all exit 0; weekly dumps copied to outputs/weekly_dumps/{E2_north, E1_*_seed1}.
  extended_metrics.py: setting E2N (North, Admin1 clusters, 7 states) and E1 2-seed means.
- **EE results (2026-12-13)**: 168/168 fits converged. Log score: EE3 > naive rule in Brazil (h4 A +0.07, B +0.31;
  h12 A +0.30, B +0.77), Peru, Colombia B; tie in Colombia A and Brazil -> Colombia h4. Environment (EE3 - EE2) as in
  v1: Brazil A +0.006/+0.008 (CI > 0), Brazil B n.s. (h12 -0.051), Colombia B, Peru B and transfer to COL/PER > 0.
  Same rows (outputs/e4_ee_same_rows/), EE3 h4 vs recent-cases rule: RMSLE better in Brazil B (-0.17), Argentina,
  Peru B; tie Brazil A, Colombia B; slightly worse Colombia A (+0.03). Within-week rho better in Colombia, Brazil B;
  slightly worse Brazil A (-0.04). EE3 h4 beats deep model B, previous-year and neighbour rules on every country-period
  (RMSLE and within-week rho, CIs exclude 0 except Argentina A within-week). Argentina scores flagged: >4 nats margins
  vs naive come from the 0.05 floor in weeks with no recent reports.
- **E2 North + E1 seed 1 (extended metrics, 2026-12-13)**: North held out (Admin1 bootstrap, 7 states) loses skill vs
  in-sample in both periods (RMSLE A +0.11 [+0.02,+0.19], B +0.21 [+0.16,+0.30]; district rho A -0.20, B -0.09;
  within-week rho A -0.16), smaller than South in A (district rho -0.59) -> the region hold-out penalty replicates.
  Controls (Brazil excl. North) near 0. E1 seed 1 reproduces seed 0: losing all zeros (p1 - p0) raises RMSLE in A
  (+0.42 / +0.40 with / without suppression, 2-seed means) and lowers district rho (-0.07 / -0.09). New with 2 seeds:
  suppression with p1 is slightly worse, not better (RMSLE p1_sup5 - p1_sup0 A +0.055 [+0.033,+0.077], B +0.019),
  seed 0 alone was n.s. T4 now includes North (paper2_tables rebuilt 09:26). T6 still single seed: to update.
- **E1 2 seeds (e1_e2_analysis.py, 2026-12-13)**: seed 1 reproduces seed 0 on every metric. 2-seed p1 - p0:
  zero-week AUC -0.05 / -0.02 (sup5 / sup0), false-alarm mean lambda on zero weeks +2.1 / +2.0 cases, district rho
  A -0.06 / -0.07, B -0.06 / -0.09 (all CIs exclude 0). Suppression does not offset the loss: DiD AUC -0.030
  [-0.046,-0.015] (worse with suppression), B district rho +0.030 [+0.020,+0.041] (slightly better). T6 now shows
  2-seed means for p = 0 and 1; p = 0.5 is single seed (dagger), its difference is vs seed-0 p = 0 -> say so in
  the caption.
- **Cross-border contagion check (`--mode ee_x`, outputs/e4_ee_xborder/, 2026-12-13)**: EE3 + separate foreign
  neighbour term (other study countries' districts within 150 km, IDW). 289 border districts. All rows: no change
  (|EE3-x - EE3| <= 0.002 at h4, <= 0.015 at h12). Border districts only: Brazil B improves (h4 +0.045
  [+0.010,+0.087], h12 +0.33 [+0.11,+0.62]; 250 districts), Brazil A flat; Brazil -> Argentina transfer worse
  (h4 B -0.11 [-0.16,-0.00]): the Brazil-fitted foreign rate over-weights Brazilian pressure on Argentina.
  Colombia/Peru border: 3-6 districts, 1-2 states -> bootstrap degenerate, not interpretable. Foreign share of the
  predicted mean <= 0.7 % in-sample. Reading: robustness OK (main results unchanged); possible real effect on the
  Brazilian border in 2022-24 (Argentina epidemics) worth one sentence / supplementary table.
- **Tables T9 / T10 (2026-12-13)**: paper2_tables.py T9_forecast (same rows, h = 4: forecast model vs last-4-weeks
  rule, deep model B, previous year; RMSLE + within-week rho, EE3 - rule [CI]) and T10_contributions (drop-one
  log-score losses + EE3 vs rule, h = 4 / 12). T9 is 11 columns: split into RMSLE / rho panels for the journal.
- **T8 population channel**: training.py compute_loss_fn takes pop_map_input (input channel only, default pop_map);
  permutation_importance.py branch "popch" (exposure kept). CPU check passed. HPC job 194912
  (scripts/submit_split19_B_popch_permutation.pbs, branches popch,static); remote backups *.bak_20261213.
  Result -> outputs/permutation_importance_split19/B_normpop_182400_ep40_popch.json, then `paper2_tables.py --only T8`.
- **E3 regression saved (2026-12-13)**: covariate_overlap.py similarity_regression() / --regression_only ->
  outputs/covariate_overlap/similarity_regression.csv; T5b_regression in paper2_tables. The ad hoc 2026-11-23
  numbers could not be reproduced exactly (code lost): no-control clf effect is +0.159 (logged +0.100). Primary
  control now log cases per 100k: clf +0.045 [-0.008,+0.098], knn +0.003 [-0.035,+0.040]; log mean weekly cases
  +0.022 [+0.007,+0.038]; log total cases +0.008 [-0.031,+0.047] (= logged point). No variant shows similarity
  REDUCING error -> conclusion unchanged; text must quote the primary row, not +0.008.
- **T8 population channel (job 194912, 2026-12-13)**: same pool/baseline as the B run (baseline RMSLE and static
  branch reproduced exactly). Permuting B's population INPUT channel (exposure kept): dRMSLE +0.011 (SD 0.004,
  20 perms), dNLL -0.010 -> small; B leans on population mainly through the exposure term, not the input.
- **E4 hybrid (started 2026-12-13)**: deep model reads the environment, endemic-epidemic model carries history.
  HY: endemic pop*exp(season + b*D_o); own rate exp(season + g1*A + g2*(A-1)+ + g3*(-1-A)+); nbr rate x anomaly.
  D_o = log B prediction per person at the forecast origin (3-seed mean, mean over o-3..o); A = anomaly vs the
  district x calendar-month climatology of D over 2012-2018. HY-oracle = target-week D (upper bound, not a forecast).
  EE3-anom = same structure with lag-1 ERA5 anomalies + hinges. Fit window val (2019-01..2020-03-02, unseen by the
  deep model); EE2/EE3 refitted on it for comparison. Code: e4_forecast_model.py --mode anom|hybrid --fit_window.
  Dumps: training.py --dump_weekly_split val|train (test_dump_weekly.py file_name); HPC jobs 194923-25
  (submit_weekly_dump_B*_valtrain.pbs). Remote backup of test_dump_weekly.py failed (no PATH); local copy in
  scratchpad. Reading rule: HY - EE3 log score CI > 0 (and HY - EE2 > 0) in Brazil at h = 12 -> the deep
  signal adds over linear ERA5; HY vs EE3-anom says whether it adds over simple anomalies.
- **EE3-anom result (outputs/e4_anom_train/, 2026-12-13)**: refactor check exact (EE2/EE3/naive identical to
  e4_ee, 72 rows). ERA5 anomalies + extreme hinges (36 env coefficients over endemic, own rate and neighbour rate)
  are WORSE than no environment almost everywhere: Brazil A h4 -0.021 [-0.026,-0.018] vs EE2, Colombia B -0.089,
  Peru B -0.068 (h12 Peru -0.21/-0.27). Only Brazil B h12 is not worse (+0.015 n.s.). Likely over-parameterised
  and loses the level information linear ERA5 carries. Reading for HY: the hybrid has 7 env coefficients; if it
  also loses to EE2, "how extreme" terms do not transfer out of sample in this form.

## 2026-12-13 — E4 hybrid (deep model as environmental modifier), fit on val window — PROVISIONAL
`scripts/e4_forecast_model.py --mode hybrid --fit_window val` → `outputs/e4_hybrid_val/` (dump jobs 194923–5 exit 0).
Fits: Brazil, Colombia, Brazil→{ARG, COL, PER}; Peru own fit absent (too few val rows). Log score per district-week, Admin1 bootstrap.
- Pre-set rule (HY − EE3 CI > 0 in Brazil at h12): **not met**. Brazil h12 A −0.004 [−0.013, +0.005], B −0.031 [−0.069, −0.003].
  h4 Brazil A −0.007 [−0.011, −0.003], B −0.009 [−0.013, −0.005]. HY ≈ EE2 (no environment) in most cells.
- HY beats EE3 only in Brazil→Argentina h12 A (+0.175) and is worse in Brazil→Colombia h12 (−0.051 / −0.067).
- Oracle (deep signal at target week) adds ≤ 0.03 (Brazil h12 A +0.009 [+0.003, +0.017]; Brazil→Peru +0.03).
- EE3 − EE2 on this window matches the train-window fit (Brazil h4 A +0.007 vs +0.006): the refit is consistent.
- **Caveat that makes this provisional:** weekly dumps only cover zone-weeks inside patches selected that week
  (geography rule needs a record in the patch): 43% of zone-weeks (B_182400 val+test), origin coverage 0.392.
  Missing → climatology (A = 0), so HY runs without the deep signal for ~60% of origins, non-randomly.
  Fair test needs a dense dump (all patches, all weeks, no record requirement) for the 3 B seeds.
- 2026-12-13: dense dumps submitted (194944–6, `scripts/submit_weekly_dump_<seed>_dense.pbs`): new
  `--patch_selection coverage` (geography rule without the record requirement) + `--dump_all_zones` (every district
  with >= 50 % population in the patch, y = NaN where unreported), splits test/val/train → `outputs/weekly_dumps_dense/`.
  Then `e4_forecast_model.py --mode hybrid --fit_window val --deep_dump_dir outputs/weekly_dumps_dense
  --out_dir outputs/e4_hybrid_val_dense`. Remote backups `src/models/*.bak_before_coverage`.

## E4 hybrid, dense dumps (2026-12-13)
Dense dumps (`outputs/weekly_dumps_dense/`, patch_selection=coverage, dump_all_zones) raised deep-signal
origin coverage after 2018 from 0.392 to 0.641. Results in `outputs/e4_hybrid_val_dense/` are essentially
unchanged: pre-set rule not met (Brazil h12 HY-EE3: A -0.004 [-0.012,+0.005], B -0.028 [-0.074,+0.004]);
oracle adds <= +0.04. Written into paper 2 Results + Methods.
