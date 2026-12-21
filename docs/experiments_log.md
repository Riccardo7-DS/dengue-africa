# Experiment Log — dengue-africa

Reconstructed from git history, local `checkpoints/`, `outputs/`, PBS script comments/flags,
and saved memory (no single log existed before this file). All experiments train a
`DenguePredictor` transformer on Latin America dengue data and evaluate Africa 2024
zero-shot transfer. Loss is Poisson NLL (zone-level, logsumexp aggregation) unless noted.

**Caveat on sourcing**: dates before 2026-06-16 come from git commit history (reliable).
Everything from 2026-06-16 onward is **uncommitted** — all `submit_*.pbs` scripts for
risk-prior/suppression/pseudo-neg/ERA5v2/ablation experiments are untracked working-tree
files, dated only by filesystem mtime (which reflects last edit, a reasonable proxy for
"created around this time" but not authoritative). Where a job ID or metric could not be
traced to a source, it is marked "not recorded" rather than guessed.

---

## Phase 1 (2026-06-12 to 2026-06-15): Baseline / SM / LC / GPW exploration

Condensed from `outputs/notes/sm_lc_analysis.md` (the only narrative doc found pre-existing).

| Config | Job | Run dir | Best val (Poisson NLL) | Epoch | Notes |
|---|---|---|---|---|---|
| Baseline (2012–2023, no SM/LC) | — | run_20260612_175854 | **−22.571** | 96 | Best raw NLL of the whole phase — full date range wins |
| SM-only (2016–2022) | 106636 | run_20260613_172500 | −17.761 | 77 | Beats restricted baseline on same window → SM adds real signal |
| SM+LC (2016–2022) | 106638 | run_20260613_172504 | −14.071 | 52 | Underperforms SM-only; likely LC random-init noise + early stop at patience=10 |
| Restricted baseline v1 (2016–2022) | 106669 | run_20260613_201659 | −13.061 | 8 | Early-stopped ep18, premature — val spikes ate the patience counter |
| Restricted baseline v2 (2016–2022, min_ep=20) | 106689 | run_20260613_220120 | −15.213 | 62 | Fair comparison point; SM-only still wins by ~2.5 nats |
| Baseline+GPW, LR=5e-4 | 106671 | run_20260613_203006 | ~−12.9 | 38 | Killed; catastrophic val spikes |
| Baseline+GPW, LR=1e-4 | 106680 | run_20260613_215809 | −14.974 | 14 | Spikes reduced but not eliminated |
| Baseline+GPW, LR=1e-4, grad clip=1.0, min_ep=20 | 106807 | run_20260614_095032 | −14.620 | 54 | Best RMSLE of GPW variants (0.774) despite oscillation |
| Baseline+GPW+normalize_exposure | 107051 | run_20260615_111508 | −0.517 (normalized scale, not comparable) | 41 | RMSLE 1.044 — worse than unnormalized GPW (0.774); normalization over-weights rural zones |

**Conclusions carried forward:**
- Population-weighted (GPW) Poisson loss consistently destabilizes training (urban/rural gradient heteroscedasticity) and was **dropped** as the primary loss going into later phases — it resurfaces later only as a *static input channel* (Phase 6) or *risk prior source* (Phase 2), not as the loss itself.
- LC branch instability (SM+LC underperforming) was never conclusively diagnosed in Phase 1; the suggested fixes (freeze LC branch early, differential LR, LC-only ablation) do not appear to have been executed before the project moved to risk-prior-based approaches instead (Phase 2).
- SM requires restricting training to 2016–2022 (Sentinel-1 availability), which alone costs ~7 nats of NLL vs. the full 2012–2023 baseline — this tension (SM signal vs. data volume) is never resolved; SM does not reappear until the Phase 6 ablation (job 137048).

---

## Phase 2 (2026-06-16 to 2026-06-24): Seasonal encoding, Aedes suitability, risk-prior losses

Git commit `8181e5a` (2026-06-16) adds an Aedes suitability branch, seasonal (sin/cos) encoding,
and sin/cos ERA5 channels — this is the point where the project pivots from raw Poisson NLL
toward priors that inject epidemiological/ecological structure into the loss, and away from
GPW as the primary mechanism.

Commit `5f19af3` (2026-06-16) adds the **temporal train/val/test split** ("for comparable
cross-run evaluation") — this becomes the standard evaluation protocol for essentially all
subsequent experiments (`--train_end 2021-12-31 --val_end 2022-12-31`, i.e. train 2012–2021,
val 2022, implicit test 2023–2024 via the Africa transfer). This is why script names from here
on carry a `_temporal` suffix.

Two new loss terms appear (config confirmed by grep of the PBS scripts):
- `--risk_prior_weight λ`: adds `λ · (−Pearson correlation)` between predicted intensity and a static risk raster.
- `--risk_kl_weight λ`: alternative, KL-divergence-based prior (mutually exclusive with the above in observed scripts).

| Config | Script (mtime) | Job / checkpoint | Africa 2024 total (predicted cases)¹ | Notes |
|---|---|---|---|---|
| Baseline + LC + Pearson prior | `submit_baseline_lc_risk_prior_temporal.pbs` (n/a, superseded) | not traced | 1.21M (`africa_2024_baseline_lc_pearson_prior`) | risk_prior_weight not confirmed for this exact folder |
| Baseline + LC + KL prior | `submit_baseline_lc_kl_prior_temporal.pbs` (2026-06-22) | risk_kl_weight=0.05 | 6.79M (`africa_2024_baseline_lc_kl_prior`) | |
| LC + Pearson λ=0.10, restricted 2016–2023 | `submit_lc_risk_prior_temporal.pbs` (2026-06-21) | risk_prior_weight=0.10 | 5.83M (`africa_2024_lc_risk_prior`) | |
| LC + Pearson λ=0.10 (full 2012–2024) | — | **job 109033, ep9** | ~2.8M (per memory; exact output folder not traced — none of the local `country_annual_totals.csv` sums matched 2.8M within tolerance) | **Prior best model** per memory: RMSLE=1.0868, MAE=12.39, Bias=−5.70, LogRatio=0.8425 |
| LC + Pearson λ=0.05 | — | **job 109690, ep21** | 4.18M (`africa_2024_lc_pearson_0p05`, matches memory exactly) | |
| LC + Pearson λ=0.20 | — | job 109691 or 109102 (not disambiguated) | 10.29M (`africa_2024_lc_pearson_0p2`) | Higher λ → more predicted cases; no RMSLE recorded |
| LC + GPW-derived risk prior | `submit_baseline_lc_gpw_riskprior_temporal.pbs` (2026-06-22), `submit_lc_gpw_temporal.pbs` (2026-06-21) | risk_prior_weight=0.10, `--gpw_path` (GPWv4 as prior source, not loss) | 38.2M (`africa_2024_lc_gpw_riskprior`), 52.0M (`africa_2024_lc_gpw_temporal`) | Large predicted totals — outcome/conclusion not recorded anywhere; looks like a dead end (no follow-up scripts build on this GPW-as-prior idea) |
| LC "suitability" variant | — | not traced | — (`africa_2024_lc_suit` exists, 2026-06-16) | Likely the Aedes suitability branch from commit `8181e5a`; no config or metric recorded |
| LC restricted / temporal-split sanity checks | — | not traced | 0.96M (`lc_restricted`), 16.5M (`lc_temporal`), 33.0M (`lc_temporal_ep15_with_lc`) | Appear to be split-protocol validation runs around the `_temporal` transition; no written conclusion found |

¹ "Africa 2024 total" = sum of `country_annual_totals.csv` across all African countries in that
output folder — used here as a rough cross-run comparability proxy since per-run validation
metrics (RMSLE/MAE/Bias) were **not saved locally** for most of these runs (only checkpoints +
Africa-transfer predictions were kept; training stdout/stderr logs live on SpaceHPC and were not
found in this repo).

**Gap / uncertainty flag**: many job-ID ↔ output-folder mappings in this phase could not be
confirmed because `scripts/predict_africa_2024.py` takes checkpoint paths as runtime CLI args
rather than hardcoding them per PBS script (that convention only starts in Phase 6, see below).
Treat the job numbers above as best-effort inference from file mtimes and memory cross-references.

---

## Phase 3 (2026-07-07 to 2026-07-09): Suppression weight + zone-confidence sweeps

Adds an "ecological suppression" loss term (confirmed from in-script comment):

```
L = L_Poisson + 0.1 · (−Pearson) + suppression_weight · mean[(1−r)² · exp(pred)]
```

Penalizes predicted intensity in low-risk pixels. All runs in this phase use
`risk_prior_weight=0.1` fixed and sweep `suppression_weight`.

| suppression_weight | Script | Africa 2024 total | Notes |
|---|---|---|---|
| 0.01 | `submit_baseline_lc_suppression_temporal.pbs` | not directly traced (folder `lc_suppression_1p0`/`5p0` naming suggests this weight wasn't kept as a named output) | Comment says weight "not competitive with Poisson NLL (~−7 to −30)" — motivates the next row |
| 1.0 | `submit_baseline_lc_suppression_1p0_temporal.pbs` | 2.56M (`lc_suppression_1p0`), 4.46M (`lc_suppression_1p0_ep9`) | Increased "to make the term competitive" |
| 5.0 | `submit_baseline_lc_suppression_5p0_temporal.pbs` | 6.37M (`lc_suppression_5p0_ep9`) | Comment: "create stronger spatial contrast" — this becomes the value used in the eventual best model |
| 5.0 + `--use_zone_confidence` | `submit_baseline_lc_suppression_5p0_zconf_temporal.pbs` | 4.64M (`lc_suppression_5p0_zconf_ep22`) | Adds per-zone confidence c_z; comment: "zones that reliably report zero get full suppression; zones always reporting positive cases are not suppressed" |

In parallel, risk-prior weight itself was re-swept at finer granularity (0.075, 0.125), alongside suppression:

| risk_prior_weight | Script | Africa 2024 total |
|---|---|---|
| 0.075 | `submit_baseline_lc_risk_prior_0p075_temporal.pbs` | 11.19M (`lc_rp0p075_ep15`) / 10.51M (`_fixed` rerun) |
| 0.125 | `submit_baseline_lc_risk_prior_0p125_temporal.pbs` | 1.63M (`lc_rp0p125_ep15`) / 1.98M (`_fixed` rerun) |
| 0.10 + suppression 5.0 | (combined run) | 9.97M / 4.54M (`lc_supp5_rp0p10_ep15_fixed`, `_ep22_fixed`) |

Note the `_fixed` suffix on several July output folders/logs (`predict_115987_ep15_fixed.log` etc.,
all dated 2026-08-04) — these are **re-runs of July checkpoints with a fixed prediction script**,
not new training. `scripts/predict_africa_2024.py` is marked modified (`M`) in git status,
consistent with a bug fix applied retroactively to inference, not training. The nature of the bug
being fixed is not recorded anywhere found (commit not yet made — working-tree change only).

**Pseudo-negative loss** introduced same week (`--use_zone_confidence --pseudo_neg_weight 0.01
--pseudo_neg_conf_threshold 0.5 --pseudo_neg_gamma 2.0`, adds `0.01 · mean[c_z² · λ_z]`, targeting
zones with >50% historically-zero weeks):

| Config | Script | Job / checkpoint | Africa 2024 total |
|---|---|---|---|
| LC + Pearson λ=0.125 + pseudo-neg 0.01 | `submit_baseline_lc_pseudoneg_0p01_temporal.pbs` (2026-07-08) | run_20260708_194538_116176 | 3.10M (ep9), 3.88M/3.84M (ep20, orig/`_fixed`) |
| Resume from ep9 | `submit_lc_pseudoneg_0p01_resume_ep9.pbs` (2026-07-09) | resumed from 116176 | 10.28M (`lc_pneg_ep26`) |
| + FAO terrain (elevation/slope) added | `submit_baseline_lc_rp0p125_pneg_fao_temporal.pbs` (2026-07-09) | not traced to specific job | 9.41M (`lc_pneg_fao_ep18`) |

**Outcome for this phase**: no written conclusion found comparing these suppression/pseudo-neg
sweeps against each other — the project appears to have used the Africa-total sensitivity as an
informal signal and moved on to the ERA5v2 upgrade (Phase 5) rather than settling on a specific
suppression/pseudo-neg value from this sweep alone. The later official pseudo-neg verdict comes
from Phase 5 (job 136535, see below), not from this phase's runs.

---

## Phase 4: FAO terrain integration

`scripts/preprocess_fao_terrain.py` (untracked) and `--fao_path` first appear in Phase 3
(`..._rp0p125_pneg_fao_temporal.pbs`, 2026-07-09) as elevation + slope static channels
(`static_in_ch` 1→3). By Phase 5, `--fao_path` becomes a default in `training.py` (per comment
in `submit_baseline_lc_rp0p125_pneg_fao_temporal.pbs`: "is now the default in training.py;
listed here for clarity"). No standalone ablation isolating FAO's contribution was found —
its effect is entangled with the ERA5v2 upgrade in every subsequent run.

---

## Phase 5 (2026-08-05 to 2026-08-06): ERA5v2 (24-ch) + current best model

`submit_verify_era5_cache.pbs` (2026-08-05 11:08) precedes the ERA5v2 training runs — a cache
verification step before committing GPU time, consistent with the "ERA5 zarr cache must be
loaded into RAM before training" lesson from Phase 1 memory.

| Config | Script | Job | Epoch | Val metrics | Africa total |
|---|---|---|---|---|---|
| **ERA5v2(24ch)+FAO+LC+Pearson λ=0.10+Sup5** | `submit_lc_sup5p0_era5v2_temporal.pbs` | **136534** | **19** | **RMSLE=1.0407, MAE=12.25, Bias=−4.76, RMSE=30.62, LogRatio=0.7734** | 4.77M (no LC at inference) / 4.84M (with LC) |
| + pseudo-neg 0.01 | `submit_lc_sup5p0_pneg0p01_era5v2_temporal.pbs` | 136535 | 15 | Worse on all val metrics (per memory) | not recorded |

**136534 is the current best model** — checkpoint at
`checkpoints/run_20260805_161032_136534/checkpoints/checkpoint_epoch_19/`.
Improvement over prior best (109033, ep9): RMSLE −4.2%, LogRatio −8.2%, Bias closer to zero.
Driver: 24-channel ERA5 cache (t2m, d2m→RH, swvl1-4, u10, v10) + FAO terrain, `--med_in_ch 30`.

**136535 (pseudo-neg) result — documented lesson (from memory, not re-derived here):**
adding pseudo-neg weight 0.01 on top of suppression 5.0 is counterproductive — suppression_raw
drops 0.008→0.001, spatial discrimination collapses (mean_pred ratio 2.66×→1.60×), all val
metrics get worse. **Conclusion: do not combine pseudo-neg with high suppression weight** — the
two loss terms fight each other (suppression pushes low-risk-pixel intensity down; pseudo-neg's
zone-level penalty apparently interferes with that gradient).

---

## Phase 6 (2026-08-06 to 2026-08-07+): Feature-contribution ablations vs. job 136534

Three ablations were explicitly designed (per in-script comments) to quantify what job 136534's
components each contribute, all using the 136534 config as the control:

| Ablation | Script (mtime) | Change vs. 136534 | Job (from predict script) | Checkpoint reached | Local result? |
|---|---|---|---|---|---|
| No VIIRS nightlights | `submit_ablation_no_viirs_temporal.pbs` (2026-08-06 10:15) | `--zero_viirs` (VIIRS zeroed pre-forward), `--med_in_ch 30` | **not traced** — no corresponding `submit_predict_africa_*.pbs` found | unknown | **No local record of this ablation completing or its result.** |
| + Sentinel-1 soil moisture | `submit_ablation_sm_temporal.pbs` (2026-08-06 10:15) | `--add_sm`, date range constrained to 2016–2022 (train 2016–2019, val 2020) | **137048** | epoch 20 | **Best val RMSLE: 0.9160** (recorded as a comment in `submit_predict_africa_sm_ep20.pbs`, not in a metrics file). No `outputs/africa_2024_*` folder exists locally, so MAE/Bias/RMSE/LogRatio and the actual Africa 2024 prediction totals were never generated or synced — only the headline RMSLE survived. |
| GPW as static channel (not loss) | `submit_ablation_gpw_static_temporal.pbs` (2026-08-06 11:21) | `--zero_viirs --use_gpw_static`, extended window 2000–2024, `static_in_ch=4` | **137291** | epoch 31 | Same situation: checkpoint + predict script exist (`submit_predict_africa_gpw_static_lc_ep31.pbs`, 2026-08-07), but **no metric of any kind and no local prediction output**. |

**SM ablation result needs a big caveat before treating 0.9160 vs. 1.0407 as "SM helps":**
job 137048's RMSLE=0.9160 is **not on the same validation split** as job 136534's RMSLE=1.0407 —
137048 validates on 2020 (train 2016–2019, within the SM-availability window), while 136534
validates on 2022 (train 2012–2021, full window). Different val year, different training data
volume, different task difficulty. The number is directionally interesting (SM did not tank
performance the way it did in the Phase 1 experiments, and looks numerically better) but it
cannot be read as "SM improves the model by ~0.12 RMSLE" without rerunning 136534's config on the
same 2016–2022/train-2019/val-2020 split for a fair comparison. No such controlled rerun exists
locally.

**This is still a notable gap in the project history**: three ablations were carefully designed
with explicit hypotheses ("does population density as a static feature replace nightlight
signal?", "quantify SM contribution", "quantify nightlight contribution"). All three reached a
trained checkpoint; only the SM one left behind even a headline number, and it isn't on a
comparable split. The no-VIIRS ablation has no predict script at all, and the GPW-static ablation
has a predict script but no recorded metric. **Recommended next step: SSH to SpaceHPC and check
`qstat`/job logs for 137048, 137291, and the no-VIIRS job for full validation metrics, and check
whether `submit_predict_africa_sm_ep20.pbs` / `submit_predict_africa_gpw_static_lc_ep31.pbs` were
ever actually submitted — and if repeating the SM ablation, match 136534's exact date/split
convention (or rerun 136534 on 137048's split) for a fair comparison.**

---

## Phase 7 (2026-09-18 to 2026-09-20): ERA5 data-integrity fix + swvl1-in-med-branch ablation

**Root-cause finding**: while implementing branch-level permutation importance (`docs/research_notes.md`
item 1), discovered that `t2m`, `d2m`, `swvl1-4`, `u10`, `v10` were **100% NaN** in every Latin
America ERA5 file, for every year 2000–2024 — meaning `t2m_mean/min/max` and `rh_mean/min/max`
(6 of job 136534's 24 ERA5 channels) had been silently zeroed via `nan_to_num` in **every training
run to date, including job 136534 itself**. Root cause: `scripts/download_era5_extra_vars.py`'s
merge step (`ds_base.assign(extra_data)`) relied on exact coordinate-value alignment between two
separately-downloaded CDS files; the two requests landed on grids differing by one row/column
(684×542 vs. 685×543), so the merge silently NaN-filled the newly-added variables.

**Fix**: rather than patch the merge (a reindex-based fix was built and validated on one year, but
risked producing a grid inconsistent with the other 24 years), the entire Latin America ERA5
dataset (2000–2024, all 16 variables) was **redownloaded from scratch** via the existing `Era5CDS`
class (`src/eo_data/era5.py`, using the original country-derived bbox: Peru/Brazil/Colombia/
Panama/Argentina). All 25 years landed on an identical grid (684×542) and validated as mutually
consistent (`xr.open_mfdataset` combines cleanly; every variable shows the same 0.5832 NaN
fraction across all 25 years). Synced to SpaceHPC (43GB); the stale `era5_weekly.zarr` cache
(built from the broken data) was deleted and rebuilt.

**New ablation — swvl1 added as a raw `x_med` channel** (`src/models/model_utils.py:
_era5_to_weekly`, `temp_vars` list): rather than only feeding soil moisture through the derived
Aedes suitability index, `swvl1` (top-layer volumetric soil water content) now gets its own
mean/min/max weekly stats like the other ERA5 variables — med branch 24→27 raw channels,
`--med_in_ch` 30→33. Trained via `submit_lc_sup5p0_era5v2_swvl1_temporal.pbs`: identical to
136534's config except `--med_in_ch 33` and `--disable_suitability` (suitability branch off, to
isolate the swvl1-in-x_med effect on its own).

| Config | Job | Epoch | Val metrics | Notes |
|---|---|---|---|---|
| ERA5v2+swvl1(33ch)+FAO+LC+Pearson λ=0.10+Sup5, **no suitability**, corrected ERA5 data | **157518** | 22 | **MAE=11.87, Bias=−4.27, RMSE=30.27, RMSLE=1.0296, LogRatio=0.7552** | Beats 136534 on every metric (RMSLE −1.1%) |

**Confound — do not yet credit this to "swvl1 helps"**: job 157518 also benefits from the ERA5
data-integrity fix (real t2m/rh, vs. 136534's dead zeros). The improvement over 136534 reflects
the *combination* of both changes, not swvl1 in isolation. A clean isolation requires a control
run: 136534's exact config (`--med_in_ch 30`, no swvl1, no suitability change) retrained on the
now-corrected ERA5 data. **Not yet run** — this is the natural next experiment.

**Operational note**: job 157518 exited with PBS status 1 despite training completing
successfully (early-stopped cleanly at epoch 37, "Training finished." logged at 00:30:10) — an
NCCL watchdog fired exactly 2 hours later during DDP shutdown (`ProcessGroupNCCL` collective
timeout), likely triggered by a recurring benign `Unexpected tensor shape torch.Size([0])`
data-loading error (one per epoch or so) causing rank desync at exit. Did not corrupt the
checkpoints or metrics, but worth fixing before longer future runs — possibly related to the
ERA5 grid size change (685×543→684×542) creating an edge-case patch that didn't exist before.
**Same exact 2-hour-post-completion NCCL hang recurred on job 157596** (below) — now 2/2 long
runs, confirmed reproducible, still not root-caused.

---

## Phase 8 (2026-09-20): reporting-bias country filter (Brazil+Peru only) — a bigger, more
fundamental transfer problem than any single covariate

**Motivation**: `Spatial_extract_V1_3.csv` shows Colombia (0.001%) and Argentina (0%) admin2
records have essentially no confirmed true-zero case reports, vs. Brazil (62.5%) and Peru (0.7%)
— strong evidence Colombia/Argentina's surveillance is presence-only/case-triggered, not
continuous. Training on all 4 countries risks the model learning "this country reports at all →
expect some cases" as a country-level artifact. Added `--countries` filtering to `training.py`
(masks `FAO_GAUL_code`/`dengue_total` to -1/NaN by zone-code identity, sourced from
`Spatial_extract_V1_3.csv` since it does NOT match `GAUL_2024.zip`'s `gaul2_code` scheme — a
different GAUL vintage, verified 0% overlap; a bbox-only restriction was also ruled out since
Colombia's territory falls almost entirely inside a Brazil+Peru bounding rectangle). Validated
end-to-end on real data before submitting (5,585 allowed codes, 3,018 zones retained of 4,057).

| Config | Job | Epoch | Val metrics | Notes |
|---|---|---|---|---|
| Same as 157518, `--countries BRAZIL,PERU` | **157596** | 9 | MAE=16.22, Bias=−8.12, RMSE=39.65, RMSLE=1.1098, LogRatio=0.8871 | Worse raw val metrics than 157518, but **not comparable** — the val set itself is now Brazil+Peru-only (smaller, different population), not a fair apples-to-apples number |

**Held-out-country evaluation (the actual point of this run)**: Colombia and Argentina were
*never seen at all* during training (all dates, not just val) — a genuine geographic holdout,
scored via Spearman rank correlation (not NLL/RMSLE, which would look artificially bad regardless
of skill given Colombia/Argentina's zero-reporting gap). `scripts/evaluate_country_holdout.py`
reconstructs the exact training-time zone masking (for correct zone-embedding index alignment)
and separately loads raw unmasked rasters for scoring only.

- **(zone,time)-level Spearman ρ = −0.1884** (p=3.4e-198, n=24,957 — highly significant, wrong sign)
- **Zone-level (time-averaged) Spearman ρ = 0.0339** (p=0.32, n=868 zones — not significant)

**This is a more damaging result than a simple "reporting bias" story would predict.** Colombia
and Argentina are geographically/climatically much closer to Brazil/Peru than Africa is — if
reporting-artifact contamination were the main reason the 4-country model failed to transfer, a
Brazil+Peru-only model should show at least a modest *positive* correlation here. Instead: weakly
*negative* at fine resolution, null at zone level. Suggests the geographic-transfer problem is
more fundamental than any single confound identified so far (LC memorization, reporting bias,
dead ERA5 channels) — this architecture/training recipe may simply not learn a spatially
transportable relationship, even within Latin America.

**Africa 2024 zero-shot prediction** (`outputs/africa_2024_brazilperu_swvl1_ep9/`, local,
after fixing a real bug: `predict_africa_2024.py`'s `load_model()` used a hardcoded
`LATAM_NUM_ZONES=4057` instead of inferring zone-table size from the checkpoint — fails loudly
for any checkpoint trained with `--countries`, now fixed to infer `num_zones` the same way as
`zone_embed_dim`/`static_in_ch`):

| Model | Total predicted (Africa) | Top 5 countries | Correlation vs. OpenDengue (23 countries) |
|---|---:|---|---|
| 136534 (4 countries, dead t2m/rh) | 4.84M | DRC, Ethiopia, Nigeria, Angola, Tanzania | not computed |
| 157518 (4 countries, real climate) | 58,717 | Nigeria, Ghana, Mali, Niger, Côte d'Ivoire | Pearson −0.026, Spearman ≈0 |
| **157596 (Brazil+Peru only)** | **460,796** | Angola, Ethiopia, Tanzania, Sudan, Nigeria, Zambia, DRC, Kenya, Chad, Somalia | **Pearson −0.11, Spearman −0.101 (p=0.11)** |

**The headline finding across all of Phase 7+8**: three closely-related model variants (same
architecture, different training data) produce Africa totals spanning **two orders of magnitude**
(58.7K to 4.84M) and **three mutually near-disjoint top-country rankings**, while every single one
shows a **statistically indistinguishable-from-zero or negative correlation** with actual reported
patterns — both the Africa/OpenDengue comparison and the same-continent Colombia/Argentina
holdout. No single fix tried so far (correcting dead ERA5 channels, removing reporting-biased
training countries) produces a model whose spatial predictions track real-world case data. This
is the strongest evidence yet for RQ1 (`docs/research_notes.md`): **in-domain validation performance is
not currently predictive of any genuine geographic transfer skill**, and the problem looks
architectural/methodological rather than attributable to any single covariate or data-quality
issue fixed so far.

### Pseudo-negative construction (Argentina, Colombia) + post-processing diagnostic (2026-09-21)

**Motivation**: Colombia/Argentina's raw case rasters carry essentially no *confirmed* true-zero
labels — Argentina's zeros are a reporting-activity-conditional fill artifact
(`prepare_argentina_dengue.py` zero-fills a department only for weeks the national system was
active at all, not from confirmed local absence), and Colombia's raster is ~87% NaN with almost no
zero rows at all. Built a conservative, **model-independent and reporting-independent** pseudo-
negative label: a zone-month is flagged only if it is implausible on *both* a structural signal
(static dengue risk raster, near-zero outside plausible geography) and a seasonal signal (ERA5-
derived Aedes suitability climatology, 2016–2021), combined via max-aggregation over the exact
zone polygon (any single high pixel/month withholds the flag). Exact geometry sampled via
`rasterio.features.geometry_mask` against each source's native grid — no bbox approximation, no
resampling.

- `scripts/build_argentina_pseudo_negatives.py`: `departamentos_no_antar_4326.gpkg` polygons,
  crosswalked to `FAO_GAUL_code` by majority spatial overlap. 165/165 zones matched, 5/165
  structurally negative, **826/1980 (41.7%) zone-months flagged**, strong Southern Hemisphere
  seasonality (Jan=14 → Jul=160 peak → Dec=19).
- `scripts/build_country_pseudo_negatives.py`: generalized, `--country`-parameterized version using
  `GAUL_2024.zip` (a *different* GAUL vintage from `FAO_GAUL_code` — same majority-overlap
  crosswalk needed, verified 0% direct code overlap). Colombia: 874/874 zones matched, 75/874
  structural, **1714/10488 (16.3%) flagged**, flat seasonality (Feb=201 max, ~121–155 elsewhere —
  consistent with Colombia's equatorial climate).

**Construction sanity check** (against real reported cases, independent of the model): Argentina's
flagged zone-months have far lower real reported cases than non-flagged (mean 1.24 vs 17.70,
91.8% vs 79.8% exactly zero) — the construction captures something real despite using zero
information from Argentina's own case data.

**Does the Brazil+Peru model (157596) respect this independent signal?**
`scripts/compare_argentina_predictions_vs_pseudo_neg.py` (country-agnostic despite the name) merges
held-out predictions with the pseudo-negative table:

| Country | Flagged mean pred. intensity | Not-flagged mean pred. intensity | Mann-Whitney (H1: flagged < not-flagged) |
|---|---:|---:|---|
| Argentina | 0.0912 | 0.0785 | p=0.93 (**wrong direction** — flagged predicted *higher*) |
| Colombia | 0.0227 | 0.0407 | p=6e-36 (correct direction) |

Argentina fails a basic sanity check outright; Colombia gets the direction right but on a much
smaller flagged fraction (3.4% vs 31.8%) and against a baseline (zone,time) Spearman already
indistinguishable from zero (ρ=−0.0087, p=0.031).

**Post-processing check** (`scripts/postprocess_check_pseudo_neg.py`) — before committing to a
two-stage (presence/absence + conditional rate) model rebuild, tested the cheap fix: hard-override
predicted intensity to 0 wherever pseudo-negative-flagged, and separately check ranking skill
restricted to the non-flagged subset alone:

| Country | Baseline ρ | Post-processed (flagged→0) ρ | Restricted (non-flagged only) ρ |
|---|---:|---:|---:|
| Argentina | +0.0366 (p=8.4e-08, n=21412) | **+0.1504** (p=1.7e-108) | +0.0445 (p=7.2e-08, n=14610) |
| Colombia | −0.0087 (p=0.031, n=61505) | +0.0130 (p=0.0013) | −0.0141 (p=6.1e-04, n=59395) |

**Conclusion**: post-processing lifts the *overall* correlation meaningfully for Argentina (driven
entirely by correctly zeroing the 31.8% obviously-implausible zone-months, which the raw model
scores as high-risk) but barely moves it for Colombia (only 3.4% of zone-months are flagged, so
there's little zero-inflation to correct there in the first place). In both countries, restricted
to the non-flagged/"plausible" subset alone, ranking skill is still ~0 (Argentina ρ=0.0445,
Colombia ρ=−0.0141) — **the model has no measurable ability to rank case intensity among plausible
candidates, independent of the zero-inflation problem**. This means: a two-stage
(presence/absence + conditional intensity) architecture would likely reproduce the post-processing
gain (fixing the "predicts risk where risk is structurally impossible" symptom, which is a real and
fixable failure) but would **not** by itself fix the deeper problem — the conditional-intensity head
would face the same near-zero ranking skill the current model already shows on non-flagged data.
Any two-stage design should budget for redesigning/improving the intensity-ranking objective itself,
not just isolating a presence/absence head.

---

## Phase 9 (2026-09-21 to 2026-09-28): Conditional-intensity diagnostic, branch ablations (LC / pseudo-negative labels / soil moisture / travel time), and their Africa zero-shot follow-through

Continuation of Phase 8's finding that the Brazil+Peru model (157596) fails a basic sanity check
against the pseudo-negative labels. This phase asks the deeper question the post-processing check
raised — **does the model contain any transferable conditional-intensity signal at all, once
zero-inflation is set aside** — and then tests four candidate fixes for the geographic transfer
failure (removing land cover, injecting real negative supervision for Argentina/Colombia, adding
Sentinel-1 soil moisture, adding travel-time-to-cities), each evaluated the same way: in-domain
branch/channel permutation importance, plus a genuine zero-shot Africa comparison against
OpenDengue.

### 9.1 Conditional-intensity diagnostic: does job 157596 (Brazil+Peru) contain any transferable
signal on Argentina/Colombia's plausible zone-months?

**Method**: `scripts/target_country_permutation_importance.py` — combines branch-feature caching
(as in `scripts/permutation_importance.py`) with `evaluate_country_holdout.py`'s zone-record
extraction, restricted to the plausible (non-pseudo-negative) subset from Phase 8. Branch-level
permutation uses Spearman ρ (not NLL — Argentina/Colombia have no confirmed real zeros) as the
metric; per-ERA5-variable permutation runs only if the whole `med` branch shows |Δρ| ≥ 0.02.
`scripts/source_domain_monthly_spatial_rho.py` separately measures the SAME checkpoint's in-domain
(Brazil+Peru) within-month cross-zone spatial ranking skill, to test whether the model has *any*
real spatial discrimination ability at all, even where it was trained and validated.

**Reproduction check** (required before trusting anything built on top): Argentina fresh ρ=+0.0470
(n=29,291) vs. reference ρ=+0.0445 (n=14,610, from Phase 8) — Δρ=+0.0025, sign matches; the larger
n reflects a deliberately larger `--n_samples` (12,000 vs. the original run's 6,000), not an error
(confirmed by re-running with the reference's own n_samples separately). Colombia: exact match,
ρ=−0.0141 (n=59,395). Both passed.

**Branch-level permutation on the plausible subset**:

| Branch | Argentina Δρ (n=29,291) | Colombia Δρ (n=59,395) |
|---|---:|---:|
| ERA5 climate | **−0.0517** | +0.0014 |
| Land cover | −0.0072 | +0.0122 |
| VIIRS nightlights | +0.0030 | +0.0012 |
| Zone embedding | +0.0012 | −0.0003 |
| Static terrain | +0.0009 | +0.0011 |
| Aedes suitability | 0.0000 | 0.0000 |

Argentina's ERA5 branch shows the only large, real effect (destroying it collapses the baseline
ρ=+0.047 to ~0) — well above the 0.02 trigger, so the per-variable ERA5 breakdown ran automatically.
Colombia shows no branch above threshold; that step was correctly auto-skipped.

**Argentina per-ERA5-variable breakdown** (subsample n=4,904, baseline ρ=+0.0072 on that subsample):
soil moisture (swvl1) Δρ=−0.0117 (largest), t2m −0.0087, stl4 −0.0069, stl2 −0.0060, stl1 −0.0057,
rh −0.0049, skt −0.0043, e −0.0039, stl3 +0.0006, tp −0.0001, pev −0.0001 — temperature and
soil-moisture-related channels carry the (still weak) signal; precipitation carries essentially none.

**Source-domain (157596, in-domain Brazil+Peru val 2022) branch importance**, for comparison:

| Branch | Source ΔNLL (in-domain) | Argentina Δρ (plausible) | Colombia Δρ (plausible) |
|---|---:|---:|---:|
| Land cover | +72.29 | −0.0072 | +0.0122 |
| ERA5 climate | +29.14 | −0.0517 | +0.0014 |
| VIIRS nightlights | +7.26 | +0.0030 | +0.0012 |
| Zone embedding | +2.12 | +0.0012 | −0.0003 |
| Static terrain | +0.98 | +0.0009 | +0.0011 |
| Aedes suitability | ~0.00 | 0.0000 | ~0.0000 |

(Different units by design: NLL in-domain, since Brazil/Peru have real confirmed zeros; Spearman ρ
for the target countries, since they don't. `suit` is exactly zero everywhere — checkpoint trained
with `--disable_suitability`.) **Land cover dominates in-domain fit by far but carries almost none
of it across to either held-out country** — the first hint that in-domain branch importance isn't
predictive of transfer, tested directly in §9.2.

**Prediction-vs-observation diagnostics** (`scripts/plausible_subset_diagnostics.py`, working
directly off the already-computed `predictions_vs_pseudo_neg.csv` files, no re-run needed):

| | Argentina (n=14,610) | Colombia (n=59,395) |
|---|---:|---:|
| Pooled (zone,time) Spearman ρ | +0.0445 | −0.0141 |
| Country-month temporal ρ | **+0.3120** (p=4.0e-08, n=297 months) | **+0.7919** (p=6.1e-100, n=459 months) |
| Zone-level total ρ | **+0.3511** (p=2.1e-05, n=140 zones) | **+0.6353** (p=1.3e-80, n=702 zones) |
| Within-month spatial ρ (mean / median) | +0.0142 / +0.0135 | −0.0351 / −0.0268 |
| Within-month spatial: % months significant | 6% (n=245) | 12% (n=380) |
| Compression ratio (std pred log-rate / std obs log1p) | 2.24 | 4.01 |

**The critical missing comparison — does the model have real spatial skill anywhere?**
(`source_domain_monthly_spatial_rho.py`, job 158071, Brazil+Peru in-domain val 2022, n=18,997
records, 52 weeks):

| Domain | Mean within-month spatial ρ | % weeks significant | % weeks positive |
|---|---:|---:|---:|
| **Brazil+Peru (in-domain)** | **+0.306** | **92%** | **100%** |
| Argentina (plausible subset) | +0.014 | 6% | — |
| Colombia (plausible subset) | −0.035 | 12% | — |

**Conclusion**: this rules out "the model can't rank zones at all" — in-domain it clearly can,
consistently, almost every single validation week. What's completely absent in Argentina/Colombia
isn't a general capability, **it's a geography-specific one that evaporates entirely outside
Brazil/Peru** — while temporal/seasonal signal (country-month and zone-level totals) partially
survives the transfer. This is close to Case C (temporal signal present, spatial signal absent) in
the pre-registered framework, sharpened by the source-domain comparison: the failure is a **real,
demonstrable capability that is domain-locked**, not evidence the architecture is incapable of
spatial discrimination in principle. Land cover was the leading suspect (by far the largest
in-domain driver) — tested directly next.

### 9.2 Land-cover ablation: is land-cover memorization responsible for the spatial-transfer failure?

**Method**: retrain the full 4-country config (matching job 157518 exactly) with `--disable_lc`
(new flag added to `training.py`; `--add_lc` previously had no way to be turned off). Job 158088.

**Training note**: hit an NCCL `ALLREDUCE` collective-timeout crash (a recurring SpaceHPC
infrastructure issue — see the callout at the end of this phase) after 33 epochs; best checkpoint
saved at epoch 18 (val RMSLE=1.1293), with patience (15) fully exhausted since the last improvement
— early stopping was imminent regardless, so this checkpoint is treated as converged.

| | B+P in-domain spatial ρ | Argentina plausible spatial ρ | Colombia plausible spatial ρ |
|---|---:|---:|---:|
| **Full model (with LC)** | +0.306 | +0.014 | −0.035 |
| **−Land cover** | **+0.323** | +0.009 | −0.003 |

**Conclusion: removing land cover does not fix the transfer failure — and barely moves any of the
three numbers.** In-domain spatial skill is not land-cover-dependent at all (it's marginally
*higher* without it, presumably picked up by ERA5/zone-embedding instead); the target-country
numbers stay at effectively zero regardless. **This rules out land-cover memorization as the
explanation.** Land cover's large in-domain branch importance (Phase 9.1) is a correlate of
in-domain fit, not the specific cause of the spatial-transfer failure.

### 9.3 Pseudo-negative-augmented training: does injecting real negative supervision for
Argentina/Colombia fix their contribution to the model?

**Method**: `scripts/augment_dengue_with_pseudo_negatives.py` — purely additive augmentation of the
raw admin2 case rasters: for every (zone, week) cell that is currently `NaN` (no report at all,
not even a confirmed zero) **and** whose (zone_code, month) was independently flagged
pseudo-negative in Phase 8 (confidence ≥ 0.5), set `dengue_total=0`. Any real reported value —
zero or nonzero — is never touched; Brazil/Peru are untouched entirely. Validated on a single-file
smoke test before running on all data (every changed pixel confirmed NaN→0.0 only, zone codes
confirmed Argentina/Colombia-only). Result: 34,377,635 pixels injected across 27 years, with a
declining injection rate in recent years (consistent with improving real reporting coverage, not
an artifact). New `training.py --admin_path` flag added to point training at this augmented copy
instead of the original.

**Training**: job 160428, full 4-country config matching job 157518 exactly except `--admin_path`.
NCCL crash (3rd recurrence) at epoch 26; best checkpoint epoch 9 (val RMSLE=1.0610, patience already
exceeded — 17 epochs since improvement vs. patience=15 — so early stopping should already have
fired). Val metrics not perfectly comparable to 157518's own (its val split now includes some
injected zero labels for 2022), so the real test is the Africa comparison below, which is
unaffected by that caveat.

**Africa 2024 zero-shot** (`outputs/africa_2024_pseudoneg_ep9/`, vs. OpenDengue properly filtered to
African countries, total reported = 167,578 across 24 countries with any data):

| Metric | 157518 (observed-data baseline) | Pseudo-negative model |
|---|---:|---:|
| Total predicted | 58,717 | **990,089** |
| Magnitude ratio (pred/reported) | 0.35× | **5.91×** |
| Spearman ρ (country-level) | +0.21 (p=0.13) | +0.09 (p=0.50) |
| Log-scale MAE | 4.22 | 6.44 |

**Risk-masking follow-up** (`predict_africa_2024.py --risk_mask_threshold 0.01`, reusing the
pseudo-negative construction's own threshold — new capability: resamples the risk raster onto the
model's output grid once, masks any pixel below threshold via `-inf` log-rate before the
log-sum-exp zone aggregation; handles the edge case of an entire zone being masked, which would
otherwise silently produce NaN):

| Metric | Unmasked | Risk-masked (r<0.01) |
|---|---:|---:|
| Total predicted | 990,089 | 800,404 (−19%) |
| Magnitude ratio | 5.91× | 4.78× |
| Spearman ρ | +0.09 | +0.13 (still n.s., p=0.35) |

The mask correctly suppresses desert false-positives specifically (Algeria −95%, Libya −97%, Egypt
−67%) but barely touches the tropical zone (DR Congo only −2%) — **most of the over-prediction sits
inside climatically plausible territory**, not in obviously-wrong locations, so this is a partial
fix for one specific failure mode, not the core magnitude/discrimination problem.

**Conclusion: injecting real negative supervision for Argentina/Colombia does not improve Africa
zero-shot transfer.** Spatial ranking and magnitude calibration both got *worse*, not better,
relative to 157518. The reporting-bias gap identified in Phase 8 is real, but fixing it this way
doesn't translate into better generalization.

### 9.4 Soil-moisture ablation (re-run under the current best-model config)

Supersedes the earlier `submit_ablation_sm_temporal.pbs` (pre-swvl1, `med_in_ch=30`, compared
against the old job 136534 baseline — stale relative to the current lineage).

**Training**: job 160427, 157518's exact config + `--add_sm --sm_data_path` (Sentinel-1). SM
availability restricts the training window to 2016+ (val year unchanged at 2022, so the val
comparison to 157518 is still meaningful). NCCL crash (2nd recurrence) at epoch 33; best checkpoint
epoch 18 (val RMSLE=1.0977, patience 15/15 exhausted) — worse than 157518 (1.0296) on every metric
(MAE 11.96 vs 11.87, Bias −6.99 vs −4.27, RMSE 30.30 vs 30.27).

**Permutation importance** (job 160502, pool=512, 20 reps, in-domain B+P+CO+AR val 2022):

| Branch | ΔNLL |
|---|---:|
| Land cover | +54.16 |
| VIIRS nightlights | +27.33 |
| ERA5 climate | +12.82 |
| **Soil moisture (Sentinel-1)** | **+8.24** (±1.02) |
| Static terrain | +1.56 |
| Zone embedding | +0.78 |
| Aedes suitability | ~0.00 |

Soil moisture shows real, low-variance, non-trivial importance — ranked 4th of 7 branches, clearly
above zone embedding and static terrain. Per-ERA5-variable breakdown for this same checkpoint:
t2m +3.27 (largest), ERA5's own swvl1 channel +2.49, evaporation +1.95, skt +1.46, rh +0.33,
stl4 +0.27, tp/pev ≈0, stl1 −0.64, stl2 −0.11, stl3 −0.59 — i.e. the new Sentinel-1 SM branch
(+8.24) carries noticeably more weight than ERA5's own soil-moisture channel alone (+2.49),
suggesting some complementary (not fully redundant) signal.

**Conclusion**: soil moisture is a real, non-trivial branch by permutation importance, but adding
it does not improve overall validation performance — most plausibly because the branch's benefit is
outweighed by the smaller (2016+) training window it forces, rather than the branch itself being
useless. Not tested zero-shot on Africa (Sentinel-1 SM has no readily available Africa-wide
equivalent at the same processing level as the Latin America product).

### 9.5 Travel-time-to-cities ablation

**Setup** (built directly, not by me in this session — found already in the repo):
`scripts/preprocess_travel_time.py` resamples the global Weiss et al. (2018) travel-time-to-cities
raster onto the same global grid as the risk raster and FAO terrain files (confirmed identical
bounds/shape: 3216×8640, −180..180 / −59..75), as `log1p(minutes)`, area-averaged so no single
remote 1km pixel dominates a ~4.6km training-grid cell. `training.py --travel_time_static_path`
appends it as a 4th static channel (order: risk, elevation, slope, travel; `static_in_ch` 3→4).
Because the source and reference grids are global (not Latin-America-cropped), the same
`travel_time_log1p.tif` works for Africa zero-shot inference with no rebuilding — confirmed and
wired into `predict_africa_2024.py` (`--travel_time_static_path`, appended to the existing FAO-tile
pipeline; `static_in_ch` is auto-inferred from the checkpoint as before).

**Training**: job 160587, 157518's exact config + the travel-time channel. NCCL crash (4th
recurrence) at epoch 30; best checkpoint epoch 15 (val RMSLE=**1.0172**, patience 15/15 exhausted)
— the *best* in-domain val RMSLE of any single-change ablation tried this phase, modestly beating
157518's 1.0296.

**Permutation importance** (job 160979, pool=512, 20 reps): branch-level —
Land cover +59.35, ERA5 climate +11.61, VIIRS +7.39, Zone embedding +2.23, Static (whole branch)
+1.74, Suitability ~0. **Per-static-channel breakdown** (isolating travel time specifically, since
it's a channel inside the static branch, not a separate branch — new
`run_static_channel_importance` capability, analogous to the existing per-ERA5-variable one):

| Static channel | ΔNLL |
|---|---:|
| Elevation | **+1.79** |
| **Travel time** | **+0.018** |
| Risk (zeroed by risk-prior masking) | ~0.000 |
| Slope | −0.012 |

**Travel time contributes almost nothing** — elevation alone accounts for essentially all of the
static branch's importance; travel time's own ΔNLL is two orders of magnitude smaller and barely
above the trivially-zero risk channel, consistent (tight std=±0.004) across all 20 repeats.

**Africa 2024 zero-shot** (`outputs/africa_2024_traveltime_ep15/`):

| Metric | 157518 | Pseudo-negative | Travel-time |
|---|---:|---:|---:|
| Total predicted | 58,717 | 990,089 | 271,379 |
| Magnitude ratio | 0.35× | 5.91× | **1.62×** (best-calibrated of any model tested) |
| Spearman ρ | +0.21 | +0.09 | **−0.04** (p=0.77) |
| Log-scale MAE | 4.22 | 6.44 | 5.55 |

**Conclusion**: the in-domain RMSLE improvement is best explained as training variance (a
different, possibly-lucky early-stop epoch) rather than travel time adding real signal — the model
barely uses the channel. The Africa result is consistent with this: total-magnitude calibration
improved (most likely an incidental side-effect of a different learned overall scale), but spatial
ranking did not improve — if anything it went slightly negative. A better-calibrated total is not
the same as better-calibrated geography.

### 9.6 Recurring infrastructure issue: NCCL collective-timeout crashes

**Four unrelated 4-GPU DDP training jobs this phase** (no-LC §9.2, pseudo-negative §9.3, soil
moisture §9.4, travel-time §9.5 — the last one not even launched by this session) **all crashed
with the identical failure**: `ProcessGroupNCCL::WorkNCCL::checkTimeout` on an `ALLREDUCE`, timing
out after exactly 7,200,000ms (2h), `SIGABRT` on one rank, `torch.distributed.elastic...
ChildFailedError`. Given it recurs across completely different configs, code paths, and (for the
travel-time job) a different submitter, this is almost certainly a SpaceHPC cluster
reliability issue (flaky node or NCCL fabric), not anything in this project's training code.
Fortunately every occurrence happened after the run had already converged (patience exhausted or
about to be), so the saved best checkpoint in each case is still usable — but this costs real
wall-clock time each occurrence and is worth escalating to SpaceHPC administrators.

### 9.7 Synthesis across all four ablations

| Ablation | In-domain val RMSLE | vs. 157518 (1.0296) | Africa magnitude ratio | Africa Spearman ρ |
|---|---:|---|---:|---:|
| **157518 (baseline)** | 1.0296 | — | 0.35× | **+0.21** |
| −Land cover | 1.1293 | worse | not tested | not tested (spatial-rho only, §9.2) |
| Pseudo-negative labels | 1.0610 | worse (not directly comparable) | 5.91× | +0.09 |
| +Soil moisture | 1.0977 | worse | not tested | not tested |
| +Travel time | **1.0172** | better | **1.62×** | −0.04 |

**None of the four candidate fixes tested this phase meaningfully improves Africa zero-shot
transfer.** Land cover is not the cause of the spatial-transfer failure (removing it leaves
in-domain spatial skill intact and target-country numbers unchanged). Injecting real negative
supervision for Argentina/Colombia actively hurts Africa transfer (both magnitude and ranking).
Soil moisture carries real in-domain importance but doesn't improve overall fit, most likely due to
its smaller forced training window rather than the branch being useless. Travel time carries
essentially no importance at all despite a modest in-domain RMSLE gain, which is best read as noise.

**The central finding of this whole phase**: the model has *real, well-demonstrated* spatial
discrimination skill in Brazil+Peru (92% of validation weeks individually significant), and *real*
temporal/seasonal skill that partially survives transfer to Argentina/Colombia — but the spatial
skill specifically is completely domain-locked, and none of land cover, extra negative supervision,
soil moisture, or travel time is the missing ingredient. This points toward something more
structural than any single covariate: most plausibly the model exploiting some combination of
Brazil/Peru-specific baseline-rate information (e.g. via the zone embedding or a joint pattern
across branches) rather than a transportable climate→risk relationship — worth investigating
directly (e.g. an ablation of the zone embedding's role in the in-domain spatial skill specifically)
before pursuing further single-covariate ablations of this kind.

---

## Phase 10 (2026-11-11 to 2026-11-24): fixed case cube, split19 lineage — the basis of paper 2

**Everything before this phase was trained on the buggy case cube** (GAUL name join: 46 % of Brazilian
cases missing incl. São Paulo, Brasília, Goiânia; ~52 % of Argentinian; municipalities sharing a GAUL code
averaged instead of summed). Fixed 2026-11-11/12 (`scripts/build_dengue_case_cube.py`, 99.9 % case
coverage, 7,081 zones vs 4,057). **Numbers from Phases 1–9 are not comparable and must not be used in
papers.** Argentina's imputed zeros are now treated as missing (`--records_only_countries ARGENTINA`).

**Data/loss defaults** (2026-11-13): geography patch selection; zero-truncated likelihood for positive-only
reporting (ARG/COL/PER always, Brazil from 2022); aux losses on district pixels only; GPWv4 partial-district
correction. Static stack: elevation, slope, travel time, surveillance (+ risk channel).

**split19** (2026-11-18): train 2012–2018, val 2019 + 2020 to week label 2020-03-02, **Test A** = rest of
2020 + 2021 (Brazil has explicit zeros), **Test B** = 2022–2024 (positive weeks only, epidemic years).

| Label | Job | What | Test RMSLE (all) |
|---|---|---|---:|
| V0 | 179159 | reference, 4 countries, Poisson | 1.244 |
| V1 | 179160 | + calendar pseudo-negative labels | 1.245 |
| V3p09 | 179246 | + GLM P(zero) ≥ 0.9 labels (exploratory) | 1.190 |
| V0-NB | 179432 | NB2 likelihood | 1.203 |
| V3-NB | 180503 | V3p09 labels under NB | 1.219 |
| V0-GPW | 179398 | population-weighted aggregation | 1.191 |
| V0-NB-GPW | 179581 (+182795/6 seeds) | NB + GPW | 1.251 / 1.281 / 1.327 (global, bootstrap script) |
| A | 182399 | V0-NB-GPW + static standardisation | 1.306 (global) |
| **B (base)** | 182400 (+182793/4 seeds) | A + log-population static channel | **1.267 ± 0.009** (global, 3 seeds) |
| C1 / C2 | 182791 / 182792 | B without travel+surveillance / only elev+slope standardised | 1.297 / 1.286 |
| V0-BR | 179381 | V0 config, Brazil only | (Brazil test only) |
| V0-NB-BR | 180504 | NB, Brazil only | (Brazil test only) |

Global RMSLE values (`outputs/bootstrap_test_metrics/`) differ from the batch-averaged `test_metrics.json`.
Seed SD (up to 0.039) exceeds most configuration differences; the Admin1 bootstrap alone does not include it.

Findings (details: `docs/next_steps.md`, memory notes):
- **Pseudo-negative labels** (V1, V3) do not help zero detection; V3's Poisson gain disappears under NB.
- **NB** −0.049 and **GPW** −0.074 RMSLE vs V0 (Admin1 bootstrap); NB-GPW blows up in sparse rural
  districts (Santa Catarina 10697 up to 40k cases/week); B reduces but does not remove it.
- **Permutation importance** (split19 val, `outputs/permutation_importance_split19/`): land cover dominant;
  VIIRS ΔNLL −80 % once population weighting is added (night lights ≈ population proxy); travel time and
  surveillance ≈ 0 even after standardisation (a static-scale bug had silenced them since 2026-11-12).
- **Country hold-out** (V0-BR scored with ARG/COL/PER unseen, 179633; `outputs/pseudo_negative_label_check/holdout_countries.csv`):
  district Spearman A/B, V0 vs V0-BR — Colombia 0.41/0.42 vs −0.05/0.17; Peru 0.54/0.63 vs 0.11/0.27;
  Argentina negative for both.
- **E3 covariate overlap**: domains separable (AUC 0.99); similarity effect ≈ 0 once incidence is controlled.
- **E1 censoring** (Brazil, p ∈ {0, 0.5, 1} × suppression {5, 0}): losing zeros lowers zero-week AUC and
  ranking, raises false alarms 4–6×; suppression does not offset it.
- **E2 South hold-out**: Test A ranking 0.62 → 0.07; Test B preserved (0.90).
- **Extended metrics with naive baselines** (`scripts/extended_metrics.py`, `outputs/extended_metrics/`):
  district climatology, last year, population and season floors, the target country's own weekly curve.

## Phase 11 (2026-12-12 →): paper 2 completion

See `docs/next_steps.md` "Paper 2 additions": E2 North (194645/194646), E1 seed-1 replicates (194647–194650),
weekly dumps (194653–194657), ecological-mask post-processing re-run (`scripts/pseudo_neg_postprocess.py`).

## Other untracked scripts not yet placed in a phase

These exist in the working tree but their experiments/outcomes could not be traced to a
specific run or result:

- `scripts/submit_baseline_gpw.pbs`, `submit_baseline_gpw_norm.pbs`, `submit_baseline_restricted.pbs`, `submit_baseline_temporal.pbs`, `submit_baseline_lc_seasonal.pbs`, `submit_baseline_lc_sm_seasonal.pbs` — all bulk-touched 2026-08-05 08:23 (same second-level timestamps), suggesting a mass file reorganization/copy rather than new experiment authorship on that date. Likely older Phase 1/2 scripts relocated into `scripts/` during a repo cleanup.
- `scripts/submit_gpw_diag.pbs`, `submit_gpw_batch_diag.pbs` (2026-06-15) — produced `outputs/diagnostics_out/gpw_concentration/summary.txt` and `gpw_batch_variance/*.png`. Concentration diagnostic finding: 65.7% of Admin2 zones have >50% of population in the top 10% of pixels, and 28.9% have >80% — meaning GPW's logsumexp gradient is dominated by a small number of pixels per zone. This is the diagnostic evidence behind the "heteroscedastic gradient" conclusion in Phase 1.
- `scripts/submit_viirs_c2.pbs`, `convert_viirs_to_int16.py`, `download_viirs_c2.py` — VIIRS Collection 2 data pipeline; no training run traced to this specifically.
- `scripts/download_gpwv4.py`, `download_era5_extra_vars.py`, `download_africa_eo_data.py`, `preprocess_fao_terrain.py` — data acquisition/prep scripts supporting the above phases, not experiments themselves.
- `src/diagnostics/` (untracked dir) — contains `gpw_batch_variance.py`, `gpw_concentration.py`, the source for the diagnostics above.

---

## Current best model (reference)

**Leading candidate (unconfirmed, confounded): ERA5v2+swvl1 (33-ch) + FAO terrain + LC +
Pearson λ=0.10 + Suppression 5.0, no suitability, corrected ERA5 data — job 157518, epoch 22**

- Checkpoint: `checkpoints/run_20260919_214500_157518/checkpoints/checkpoint_epoch_22/`
- Val (Latin America temporal split): MAE=11.87, Bias=−4.27, RMSE=30.27, RMSLE=1.0296, LogRatio=0.7552
- Beats 136534 on every val metric, but **confounded with the ERA5 data-integrity fix** (see
  Phase 7) — resolved by permutation importance (2026-09-20): the val-metric gain is dominated by
  `t2m`/`rh` (previously-dead channels), not swvl1 (ΔRMSLE≈0.00001 on its own). See Phase 7.
- **Do not treat this as the settled best model until the confound-control run (136534's exact
  config retrained on corrected ERA5 data) exists for a clean comparison.**
- **Africa 2024 zero-shot prediction (run 2026-09-20, locally, `outputs/africa_2024_era5v2_swvl1_ep22/`):
  total predicted cases = 58,717 — a ~100× *drop* from job 136534's 4.84M, and a completely
  different country ranking (Nigeria/Ghana/Mali/Niger/Côte d'Ivoire top the list here, a
  Sahel/West-Africa-heavy pattern, vs. 136534's DRC/Ethiopia/Nigeria/Angola/Tanzania). No bug
  found (clean run, channel order verified, checkpoint loaded without shape errors). Most likely
  explanation, consistent with the permutation-importance finding that `t2m`/`rh` now dominate the
  `med` branch: previous models were effectively blind to real African temperature/humidity
  (those channels were zero), so this is the first Africa transfer where the model actually
  responds to Africa's real climate signal — and that signal apparently differs enough from the
  Latin American training distribution to collapse predictions by two orders of magnitude.
  **Concerning framing**: 58,717 is now *below* the raw OpenDengue reported total (~161K, itself a
  known severe undercount across only 23 countries) — the model has swung from ~30× *over* the
  undercounted figure (136534) to ~3× *under* it. Neither extreme is validated against real burden
  (no admin-level Africa ground truth exists — see RQ1/RQ4), but going from wildly over to
  plausibly-too-low in one change is a large enough swing to warrant the covariate-attribution
  diagnostic (`docs/research_notes.md` experiment 6) — perturbing Africa's t2m/rh inputs directly to see
  whether the collapse is proportionate/plausible or a sign the model is extrapolating badly
  outside its training climate range — before trusting either number.

**Previous best (confirmed on its own data, but trained with 6 of 24 ERA5 channels silently
dead — see Phase 7): ERA5v2 (24-ch) + FAO terrain + LC + Pearson λ=0.10 + Suppression 5.0 —
job 136534, epoch 19**

- Checkpoint: `checkpoints/run_20260805_161032_136534/checkpoints/checkpoint_epoch_19/`
- Val (Latin America temporal split): MAE=12.25, Bias=−4.76, RMSE=30.62, RMSLE=1.0407, LogRatio=0.7734
- Africa 2024 predicted total: 4.84M cases (with LC) vs. ~161K observed in OpenDengue (only 23 countries, heavily underreported — not a fair ground truth comparison)
- Top predicted countries: DRC (852K), Ethiopia (293K), Nigeria (288K), Angola (267K), Tanzania (262K)
- Superseded: job 109033 ep9 (RMSLE 1.0868, λ=0.10 LC+Pearson only, no ERA5v2/FAO)
- Ruled out as improvements: pseudo-neg + high suppression (job 136535 — actively worse), population-weighted (GPW) loss (Phase 1 — unstable, worse RMSLE), exposure-normalized GPW (Phase 1 — worse RMSLE by ~0.27)
- Untested/unresolved: SM contribution (job 137048 — RMSLE 0.9160 but on a non-comparable split, see Phase 6), GPW-as-static-feature (137291 — no metric recorded), VIIRS ablation (no predict run traced) — none resolved on a fair comparison locally
