# Zero-Shot Geographic Transfer of a Latin-America-Trained Dengue Model to Africa: Methodology, Experimental Evidence, and a Diagnosed Transfer Failure

*Internal research report. Compiled from `docs/experiments_log.md`, `docs/research_notes.md`, source code, and output artifacts in this repository, cross-checked against fresh HPC job outputs and independently re-executed diagnostic scripts on 2026-09-21. All experiment IDs, checkpoint paths, and file names below are repository-verifiable unless flagged `[TO VERIFY]`.*

---

## 1. Abstract / Executive Summary

We investigate whether a dengue incidence model trained exclusively on Latin American (LatAm) admin-level surveillance data, using Earth Observation (EO) and climate covariates, transfers **zero-shot** to Africa — i.e., without any fitting or fine-tuning on African case data. Across roughly three months of experimentation (Phases 1–8, `docs/experiments_log.md`), the project progressed from loss-function and covariate engineering on the source domain to a direct empirical test of geographic transfer.

The central, best-supported finding is negative but informative: the model shows strong, statistically robust **within-month spatial ranking skill** on its Brazil+Peru training/validation domain (mean weekly Spearman ρ ≈ +0.31 across 52 held-out weeks, 92% individually significant, 100% positive-signed; job 157596, in-domain validation), but this skill is **essentially absent** on two same-continent, geographically held-out Latin American countries never seen during training (Argentina: mean ρ ≈ +0.01 across 245 weeks, 6% significant; Colombia: mean ρ ≈ −0.04 across 380 weeks, 12% significant) and the model's Africa 2024 zero-shot predictions show **no measurable agreement** with OpenDengue reported totals (Pearson r ≈ −0.03, monthly country-level) — while three closely related model variants produce Africa totals spanning two orders of magnitude (58.7K to 4.84M predicted cases) with almost entirely different country rankings. Branch-level permutation importance shows land cover dominates in-domain predictive skill (ΔNLL = +72.3, more than double the next-largest branch) yet contributes comparatively little to the (already weak) target-domain ranking skill, while ERA5 climate variables show the opposite pattern in Argentina specifically. A model-independent, conservative pseudo-negative signal (derived from a static risk raster and seasonal Aedes-suitability climatology, not from Argentina/Colombia's own reported case data) shows the model fails a basic sanity check in Argentina (predicts *higher* intensity in independently-flagged-implausible zone-months) and passes it only weakly in Colombia; hard-overriding flagged predictions to zero substantially improves Argentina's overall rank correlation (ρ: +0.037 → +0.150) but leaves ranking skill on the remaining "plausible" subset still statistically indistinguishable from zero in both countries.

Taken together, the evidence is more consistent with **geographic-transfer failure that is architectural/methodological in nature** than with any single fixable covariate or data-quality confound identified so far (several of which — dead ERA5 channels, missing suitability input, reporting-bias-driven zero labels — were found and corrected over the course of the project without resolving the core transfer problem). We report this as a diagnosed, ongoing failure mode, not a solved problem, and lay out the specific next experiments (already partly underway; see §9) needed to determine whether the failure is fixable within this architecture.

---

## 2. Research Objective and Questions

**Overarching objective.** Determine whether a dengue risk model trained on Latin American surveillance and EO/climate covariates can be transferred **zero-shot** to Africa: applied to African covariate data with no African case labels used for fitting or model selection at any point.

This is explicitly a **geographic extrapolation** problem, not a temporal forecasting problem: the model must generalize across a training/target domain shift in climate regime, land cover distribution, surveillance system, and population structure, with no target-domain labels available for calibration. This is distinct from (and harder than) the temporal train/validation split used for in-domain model selection (`--train_end 2021-12-31 --val_end 2022-12-31`, introduced commit `5f19af3`, 2026-06-16), which only tests generalization across time within the same countries.

**Research questions** (`docs/research_notes.md`):

- **RQ1 — Transfer validity.** Does in-domain (LatAm, temporal holdout) validation performance predict out-of-domain (geographic) predictive skill — either same-continent (Colombia/Argentina holdout) or cross-continent (Africa)?
- **RQ2 — Covariate transportability.** Which covariates encode a transportable biophysical relationship (e.g., climate-driven vector suitability, terrain) versus a region-specific correlation that fits Latin America but does not generalize (e.g., land-cover embeddings, nightlight-intensity distributions calibrated to LatAm urbanization patterns, zone-identity embeddings)?
- **RQ3 — Loss/objective design.** Why does population-exposure weighting (GPW-weighted Poisson loss) consistently destabilize training, and does it recur as a useful signal in a different role (static input channel, risk prior)?
- **RQ4 — Burden estimation under known underreporting.** Are gaps between predicted and OpenDengue-reported totals in Africa evidence of real underreporting (independently plausible for dengue in Africa) or of miscalibration inherited from a different training-domain reporting regime? The current pipeline cannot yet distinguish these.

This report is organized primarily around **RQ1 and RQ2**, since Phase 7–8 experiments (§6, Experiments C, G, H) produced the first direct, quantitative evidence bearing on them.

---

## 3. Data and Surveillance Limitations

### 3.1 Case data source

Both the Latin American training targets and the African evaluation reference come from a single extract, `data/Spatial_extract_V1_3.csv` (2,821,791 rows; columns `adm_0/1/2_name`, `FAO_GAUL_code`, `calendar_start/end_date`, `Year`, `dengue_total`, `case_definition_standardised`, `S_res`, `T_res`, `UUID`). The `UUID` prefixes (e.g., `WHOEMRO-ALL-2021-Y01-05`) and column schema are consistent with an OpenDengue-style multi-source compiled extract; this report follows the codebase's own terminology in calling it "OpenDengue" data but the exact provenance/version of this specific extract is `[TO VERIFY]` (no data dictionary or source citation was found in the repository).

### 3.2 Latin American training data

Training targets are Admin2-level weekly dengue case rasters (`dengue_admin2_cases_*.nc`, loaded via `XarraySpatioTemporalDataset`/`DengueDataset` in `src/models/training.py`), spanning four countries: **Brazil, Peru, Colombia, Argentina**, covering `2012-01-01` to `2024-12-31` in the current pipeline (`--start_date`/`--end_date` in e.g. `scripts/submit_lc_sup5p0_era5v2_swvl1_brazilperu_temporal.pbs`). Zone identity is carried by `FAO_GAUL_code`.

**Reporting-completeness asymmetry across countries** — this is the motivating finding behind Phase 8 (§6, Experiment C) and is quantified directly from `Spatial_extract_V1_3.csv`'s admin2-level records (per the `submit_lc_sup5p0_era5v2_swvl1_brazilperu_temporal.pbs` comment and `docs/experiments_log.md` Phase 8):

| Country | Confirmed zero-case admin2 records | Interpretation |
|---|---:|---|
| Brazil | 62.5% | Dense, presumably continuous surveillance including confirmed absence |
| Peru | 0.7% | Sparse but present zero-reporting |
| Colombia | 0.001% (2/199,489) | Presence-only/case-triggered reporting — essentially no confirmed negatives |
| Argentina | 0% (0/2,781) | Presence-only/case-triggered reporting — essentially no confirmed negatives |

Critically, Argentina's apparent zeros in the *training raster itself* (as opposed to the raw admin2 extract above) are **not confirmed epidemiological absences** — `src/data/prepare_argentina_dengue.py` zero-fills a department for a given week only if the *national reporting system was active at all that week*, not from a confirmed local absence (documented in `scripts/build_argentina_pseudo_negatives.py`'s docstring). Colombia's raster is ~87% NaN with almost no zero rows in a spot check (0/5,092, per `scripts/build_country_pseudo_negatives.py`). Treating either country's raster zeros as confirmed absence would be a reporting-artifact-driven mislabeling, not a data-quality nuance — this motivated both the Brazil+Peru-only training run (Experiment C) and the pseudo-negative construction (Experiment E).

**Implication for supervised learning and transfer**: a model trained on all four countries risks learning "this country reports at all → expect some cases" as a country-level artifact rather than a genuine covariate-driven relationship, and doing so would inflate apparent in-domain skill without any of it being transportable. This is the direct motivation for Phase 8's country-filtered training run (job 157596, §6 Experiment C).

### 3.3 African evaluation data

The African evaluation reference is the same `Spatial_extract_V1_3.csv` extract, filtered to African countries. We independently re-derived its actual coverage (not previously documented in `docs/experiments_log.md`/`docs/research_notes.md`) by intersecting `adm_0_name` against a standard African-country name list:

- **23 countries** with at least one record (matches the "23 countries" figure used throughout `docs/experiments_log.md` Phase 8): Angola, Benin, Burkina Faso, Cabo Verde, Cameroon, Central African Republic, Chad, Côte d'Ivoire, Eritrea, Ethiopia, Ghana, Guinea, Kenya, Mali, Mauritania, Mauritius, Niger, São Tomé and Príncipe, Senegal, Seychelles, Sudan, Togo, United Republic of Tanzania.
- **391 total rows**, all at spatial resolution `S_res = "Admin0"` — **country level only**, not admin1/admin2. This is a materially important constraint the task brief flagged for verification: the African reference data supports **no subnational spatial validation at all**, only country-month (or country-year) aggregate comparison.
- Temporal resolution: 379/391 rows `T_res = "Month"`, 12/391 `T_res = "Week"` (all in 2019) — **predominantly monthly**, not weekly.
- **Actual temporal coverage: 2019-07-28 to 2025-03-31** — this is **not** a clean two-year window, contrary to a naive assumption. Row counts by year: 2019 (12), 2023 (67), 2024 (255), 2025 (57); **no rows in 2020–2022**. Coverage is heavily concentrated in 2024 (which is why the modeling pipeline targets "Africa 2024" specifically), but even within 2024 coverage is incomplete across the 23×12 = 276 possible country-months (255 present).

This means any Africa-vs-model comparison is a **country-month aggregate comparison against a sparse, incompletely-covered reference series**, not a validated spatial or dense temporal benchmark. Given OpenDengue's own known severe underreporting for the continent (`docs/research_notes.md` RQ4), this reference should be treated as a weak, partial signal — informative about gross implausibility (e.g., wrong sign, wrong order of magnitude), not a precision validation target.

### 3.4 EO/climate covariate sources

- **VIIRS nightlights** — MODIS/VIIRS nighttime-lights composites, high-resolution tiled input (`HighResBranch`/`HighResBranchTiTok`, Swin/TiTok backbones).
- **ERA5 climate reanalysis** — originally 18 channels (3 accumulated vars × 1 + 5 temperature-family vars × 3 stats: mean/min/max), later expanded to 24 channels ("ERA5v2", Phase 5) and then 27 raw `x_med` channels with `swvl1` added directly (Phase 7), for `--med_in_ch` up to 33 after concatenation with additional context. **Critical data-integrity issue (Phase 7)**: `t2m`, `d2m`, `swvl1-4`, `u10`, `v10` were found to be **100% NaN** (silently zeroed via `nan_to_num`) in every Latin America ERA5 file, every year 2000–2024, in every training run through job 136534 — traced to a grid-alignment bug in `scripts/download_era5_extra_vars.py`'s merge step (two CDS downloads landed on grids differing by one row/column, 684×542 vs. 685×543). The full LatAm ERA5 dataset (25 years, 16 variables) was redownloaded and validated before Phase 7's runs.
- **Static dengue-risk raster** (`data/riskmaps/DEN_riskmap_wmean_masked.tif`) — produced from a presence/absence Logit or GAM model (`src/eo_data/dengue_risk.py`) fit on independent risk-map survey data; used both as a Pearson-correlation/KL regularization prior during training (not a direct model input in the risk-prior configurations, per `_risk_prior_loss`'s comment: "raster excluded from model input") and as one of two independent signals in the pseudo-negative construction (§3.5).
- **Elevation/terrain (FAO)** — added Phase 3/4 (`scripts/preprocess_fao_terrain.py`, `--fao_path`), becomes a default input from Phase 5 onward (`static_in_ch` 1→3).
- **Land cover** — MODIS `LC_Type1` (17 classes + water + fill), embedded via `LandCoverEmbeddingBranch` (`nn.Embedding(19,16)` → CNN → 128-d vector), `--add_lc`.
- **Admin2/zone embeddings** — `ZoneEmbeddingBlock`, a learned lookup table indexed by training-time zone ID (`num_zones` fixed at model construction; index `-1`/out-of-zone maps to a reserved padding embedding, index 0).
- **Aedes climatic suitability** — a hand-derived index (`src/eo_data/aedes_suitability.py`) computed from ERA5 temperature, humidity (from dewpoint via the Magnus formula), precipitation, and (in formulation C) soil moisture (`swvl1`), combined multiplicatively (`S = S_T × S_H × S_R [× S_S]`). **Not wired into training until 2026-09-18**: `training.py`'s `main()` never passed a `suitability=` argument to `DengueDataset` through job 136534 inclusive, so the suitability branch received constant-zero input in every checkpoint through 136534. This is not retroactive — permutation importance on 136534 correctly (but vacuously) shows ~0 suitability importance because of this, not because suitability is uninformative in general.
- **Soil moisture (Sentinel-1)** — `SoilMoistureData`, 2-channel design (value + validity mask, to avoid the SM-NaN→zero→BatchNorm-collapse failure mode documented in Phase 1), restricted to 2016–2022 availability; used in a small number of ablations (job 137048).

### 3.5 Pseudo-negative construction (methodology, results in §6 Experiment E)

Because Colombia and Argentina lack reliable confirmed-negative labels (§3.2), a **model-independent, reporting-independent** pseudo-negative signal was built (`scripts/build_argentina_pseudo_negatives.py`, `scripts/build_country_pseudo_negatives.py`) from two physically-grounded sources, evaluated on each zone's **exact polygon geometry** (`rasterio.features.geometry_mask`, no bounding-box approximation, no resampling — each source is sampled on its own native grid):

1. **Structural** (year-round, per zone): max value of the static dengue-risk raster within the zone's exact polygon. Below `--risk_threshold` (default 0.01) → structurally implausible in every month.
2. **Seasonal** (per calendar month, per zone): max value of a monthly Aedes-suitability climatology (averaged over 2016–2021, computed from the *corrected* post-Phase-7 ERA5 data, formulation C with `swvl1`) within the zone's exact polygon. Below `--suitability_threshold` (default 0.05) for a given calendar month → implausible that month.

Geometry crosswalk: Argentina uses department polygons (`departamentos_no_antar_4326.gpkg`, keyed by `in1`, the same key `prepare_argentina_dengue.py` uses) matched to `FAO_GAUL_code` zones by majority pixel overlap on the admin2 raster's native grid. Colombia uses the global `GAUL_2024.zip` shapefile (`gaul2_code`), via the same majority-overlap crosswalk, since `GAUL_2024.zip`'s zone numbering is a **different GAUL vintage** from `FAO_GAUL_code` (verified 0% direct code overlap). Department/polygon-level values are aggregated up to `FAO_GAUL_code` zones by **MAX** (conservative in the sense that one non-flagged sub-polygon is enough to keep the whole zone from being flagged).

**Discrepancy flagged for correction** — `[VERIFIED DISCREPANCY]`: `docs/experiments_log.md`'s Phase 8 narrative and the task brief for this report both describe the two signals as combined by logical **AND** ("a zone-month is flagged only when it is implausible under both"). Reading the actual flagging logic in both `build_argentina_pseudo_negatives.py:254` and `build_country_pseudo_negatives.py:227` shows a logical **OR**:
```python
confidence = 1.0 if (structural_neg or seasonal_neg) else 0.0
```
A zone-month is flagged pseudo-negative if the zone is *either* structurally implausible year-round *or* that specific month is seasonally implausible — not both. This makes the construction more permissive (flags more zone-months) than an AND combination would, though it remains conservative relative to using either signal alone at a looser threshold, or relative to trusting the raw (reporting-artifact-prone) case data. The reported flagged fractions below reflect this OR logic as actually implemented; the "both/AND" framing in `docs/experiments_log.md` should be corrected in that file.

**Construction results** (independently re-executed against `outputs/argentina_pseudo_negatives/argentina_pseudo_negatives.csv` and `outputs/colombia_pseudo_negatives/colombia_pseudo_negatives.csv`, exactly reproducing the logged figures):

| Country | Zones matched | Structurally negative (year-round) | Zone-months flagged | Seasonality |
|---|---|---|---|---|
| Argentina | 165/165 | 5/165 | 826/1,980 (41.7%) | Strong Southern-Hemisphere pattern: Jan=14 → Jul=160 (peak) → Dec=19 |
| Colombia | 874/874 | 75/874 | 1,714/10,488 (16.3%) | Comparatively flat: Feb=201 (max), ~120–155 in other months, consistent with Colombia's more equatorial, less seasonally variable climate |

**Independent construction sanity check** (against real reported cases, not used in the construction itself): Argentina's flagged zone-months have far lower mean reported cases than non-flagged ones (mean 1.24 vs. 17.70 in the raw comparison table; mean/median/zero-fraction reported in `pseudo_neg_comparison_summary.txt` as 91.8% vs. 79.8% exactly zero — verified directly from `outputs/argentina_holdout_157596/pseudo_neg_comparison_summary.txt`). This gives some confidence the construction captures a real signal despite using no information from Argentina's own case data.

---

## 4. Model Architecture and Training Methodology

### 4.1 Architecture

`DenguePredictor` (`src/models/transformer.py:351`) is a multi-branch encoder with a shared decode head, `fusion = torch.cat(parts, dim=1)` (`transformer.py:475`):

| Branch | Module | Input | Notes |
|---|---|---|---|
| High-res (VIIRS) | `HighResBranch` (Swin) or `HighResBranchTiTok` (ViT + TiTok bottleneck) | tiled high-res imagery, attention-pooled over patches | |
| Medium-res (ERA5 [+ swvl1]) | `MediumResBranchAttention` | `[B,T,C,H,W]`, CNN per timestep + spatial attention + temporal self-attention | Also reused architecture for the optional SM branch |
| Static/terrain | `StaticBranch` (small CNN) | FAO terrain (elevation/slope); risk-raster channel zeroed at model input when used only as a loss prior | |
| Aedes suitability | `StaticBranch` (separate instance) | monthly suitability raster | Mandatory branch in the architecture, but its actual input was constant-zero through job 136534 (§3.4) |
| Zone identity | `ZoneEmbeddingBlock` | `nn.Embedding(num_zones+1, embed_dim, padding_idx=0)`, pooled over the tile | Index `-1` (out-of-zone / unseen zone, including all of Africa and any held-out country) always maps to the same padding embedding — structurally incapable of encoding location-specific information for unseen zones |
| Land cover (optional) | `LandCoverEmbeddingBranch` | MODIS `LC_Type1`, `nn.Embedding(19,16)` → CNN | `--add_lc` |
| Soil moisture (optional) | `MediumResBranchAttention` | 2-channel (value + validity mask) | `--add_sm` |

Fused features pass through a small MLP (`fc`) then a convolutional decoder to a pixel-level log-rate map of shape `output_size` (default 86×86; `nn.AdaptiveAvgPool2d((86,86))` appears in `GPWv4Population`'s target sizing, `model_utils.py:1357`, `301`).

### 4.2 Tile-to-zone aggregation

Pixel-level log-rates are aggregated to zone-level log-expected-cases via a numerically-stable **log-sum-exp** over each Admin2 zone's pixel mask (`MaskedAdmin2Loss.zone_aggregate`, `model_utils.py:925`):

- Without population weighting: `log λ_z = logsumexp(ŷ_i for i ∈ z)`.
- With population weighting (GPWv4, tried and abandoned as the training loss — see §4.3): `log λ_z = logsumexp(log P_i + ŷ_i for i ∈ z) ≡ log(Σ P_i·exp(ŷ_i))`, kept entirely in log-space to avoid overflow. All arithmetic uses a per-zone max for logsumexp stability, computed under `torch.no_grad()` since it is a constant stabilizer, not a learnable quantity.
- Out-of-zone pixels (`zone_map < 0` or `>= num_zones`, including the `-1` sentinel used both for ocean/no-data and for country-filtered-out pixels, §4.4) are excluded from the sum.

For Africa inference, the same Admin2 (GAUL2) zone grid is used internally (`build_africa_zone_map`, `scripts/predict_africa_2024.py:202`, 0.05° resolution), then **aggregated further to country level** for comparison against OpenDengue, since the African reference data is Admin0-only (§3.3) — there is currently no subnational ground truth against which to validate the model's Admin2-level Africa outputs directly.

### 4.3 Training objective

Base loss: Poisson negative log-likelihood on zone-level expected counts (`--loss_fn poisson`). Three optional regularization/prior terms, all confirmed from `src/models/training.py`:

- **Risk-prior (Pearson) term** (`_risk_prior_loss`, `training.py:58`): `L += risk_prior_weight × (−corr(exp(pred), risk_raster))`, per-sample Pearson correlation over the spatial dimension, masked to raster pixels with `risk > 0`. Minimizing this maximizes spatial agreement between predicted intensity and the (independent, non-model) risk raster without constraining absolute magnitude.
- **Risk-prior (KL) term** (`_risk_kl_loss`, `training.py:105`): forward KL divergence between softmax-normalized predicted log-rate and normalized risk raster, over valid pixels. Used in a small number of Phase 2 runs, mutually exclusive with the Pearson term in observed configurations.
- **Ecological suppression term** (`_suppression_loss`, `training.py:187`): `L_sup = mean[c_z · (1−r)^γ · exp(pred)]`, penalizing predicted intensity in pixels with low risk-raster value `r`. `c_z` is an optional per-zone confidence weight (`--use_zone_confidence`), computed as the fraction of a zone's *observed* weeks that were confirmed zero (`_compute_zone_confidence`, `training.py:147`) — zones that reliably report zero get full suppression weight; zones that always report some cases get `c_z→0` (no suppression pressure).
- **Pseudo-negative term** (`--pseudo_neg_weight`, requires `--use_zone_confidence`): adds a zone-confidence-weighted penalty on predicted intensity, targeting zones with a high historical zero-fraction. **Finding (job 136535 vs. 136534, Phase 5)**: combining pseudo-neg weight with the (already-tuned) suppression weight of 5.0 was actively counterproductive — `suppression_raw` collapsed 0.008→0.001, spatial discrimination collapsed (predicted-intensity ratio 2.66×→1.60×), and all validation metrics worsened. **Conclusion carried forward: do not combine pseudo-neg weighting with high suppression weight** in this loss formulation — the two terms appear to fight each other during optimization.

Optimizer/schedule (from `submit_lc_sup5p0_era5v2_swvl1_brazilperu_temporal.pbs`, representative of the current-generation runs, jobs 157518/157596): AdamW, `--learning_rate 1e-4`, `--weight_decay 1e-4`, `--max_grad_norm 1.0`, `--batch_size 8`, up to `--num_epochs 100` with `--min_epochs_before_early_stop 25` and `--patience 15`; distributed via `torchrun --nproc_per_node=4` (4×H100 DDP). Model selection uses the temporal holdout (`--train_end 2021-12-31 --val_end 2022-12-31`, i.e., train on 2012–2021, validate on 2022).

### 4.4 Country filtering (`--countries`, Phase 8)

`training.py:1256` masks `FAO_GAUL_code` to `-1` (the existing out-of-zone sentinel) and `dengue_total` to `NaN` for any pixel whose zone code is not in the requested country list, sourced from `Spatial_extract_V1_3.csv`'s `adm_0_name`/`FAO_GAUL_code` pairing (not `GAUL_2024.zip`, which uses a different GAUL vintage — verified 0% code overlap). This is deliberately **not** a bounding-box restriction, since Colombia's territory falls almost entirely inside a Brazil+Peru bounding rectangle. Setting the zone code itself (not just the case label) to `-1` ensures excluded countries' pixels are treated identically to ocean/no-data everywhere downstream — including that **no zone-embedding index is ever formed for them** — rather than leaving the model still learning zone embeddings for countries it is not supposed to have seen. Validated end-to-end before the training run that used it (job 157596): 5,585 allowed zone codes, 3,018/4,057 zones retained for `BRAZIL,PERU`.

For held-out-country evaluation (Argentina/Colombia never seen at any point during job 157596's training), `scripts/evaluate_country_holdout.py` reconstructs this exact masking for the **model-input side** (so `x_cond`/zone-embedding lookup is correctly aligned with what the checkpoint was trained on — all held-out-country pixels get the constant padding embedding) while separately loading the raw, unmasked admin2 rasters purely for **scoring** (recovering which pixels belong to which real Colombia/Argentina zone and what was actually reported there). This means any spatial pattern the model exhibits across different Colombia/Argentina zones comes entirely from the non-zone covariates (climate, nightlights, land cover, terrain) — the zone embedding cannot be encoding location-specific signal for these countries by construction.

---

## 5. Experimental Design

Two complementary evaluation regimes are used across the experiments in §6:

1. **In-domain (temporal) validation** — RMSLE, MAE, Bias, RMSE, LogRatio on the 2022 temporal holdout for whichever countries were used in training. Comparable *only* across runs trained on the same country set and same val split; **not** comparable between e.g. the 4-country model (136534/157518) and the Brazil+Peru-only model (157596), since the val population itself differs (§6, Experiment C).
2. **Geographic-transfer evaluation** — Spearman rank correlation between predicted intensity and reported cases, at three levels of spatial/temporal aggregation:
   - **(zone, time)** — finest resolution available, most statistical power, most sensitive to reporting noise.
   - **Zone-level (time-averaged)** — collapses temporal variation, tests whether the model ranks zones correctly on average.
   - **Within-month cross-zone** — computed separately per week/month, then averaged; explicitly designed to strip out broad temporal/seasonal covariation and ask whether the model distinguishes higher- from lower-incidence zones *within the same time period* (§6, Experiment G). This is the metric most directly relevant to spatially-resolved burden mapping, which is the actual downstream use case.

Rank correlation (rather than NLL/RMSLE) is used for geographic-transfer evaluation specifically because Colombia/Argentina/Africa's incomplete negative-label coverage (§3.2, §3.3) would make likelihood-based metrics look artificially bad regardless of whether the model has learned anything transportable.

---

## 6. Results, by Experiment

### Experiment A — Initial source-domain model (Phase 1–2)

Brazil+Peru(+Colombia+Argentina, unfiltered) training established the baseline architecture and loss. Key early finding: population-exposure-weighted (GPW) Poisson loss consistently destabilized training (best raw NLL of the whole Phase-1 sweep, −22.571, came from the **unweighted** full-date-range baseline, job untraced; GPW variants at best reached −14.6 to −14.97 with persistent val-loss spikes even at reduced learning rate and gradient clipping). A follow-up diagnostic (`scripts/submit_gpw_diag.pbs`, `outputs/diagnostics_out/gpw_concentration/summary.txt`) found 65.7% of Admin2 zones have >50% of population in the top 10% of pixels (28.9% have >80%) — i.e., the GPW-weighted logsumexp gradient is dominated by a small number of pixels per zone, a plausible mechanistic explanation for the instability. GPW loss was dropped as the primary objective after Phase 1; it resurfaces later as a *static input channel* (untested, job 137291, §6 Experiment F/limitations) and as the *source raster* for the risk-prior loss terms (Phase 2 onward), not as the loss itself.

### Experiment B — Covariate and model diagnostics: the soil-moisture (`swvl1`) experiment, job 157518

Job **157518** (epoch 22) added raw `swvl1` as its own `x_med` channel (27 raw ERA5 channels, `--med_in_ch 33`) with the Aedes suitability branch disabled (`--disable_suitability`), on the *corrected* post-data-integrity-fix ERA5 data (§3.4). Validation: **RMSLE=1.0296, MAE=11.87, Bias=−4.27, RMSE=30.27, LogRatio=0.7552** — better than the prior best (job 136534: RMSLE=1.0407) on every metric.

**This improvement is confounded and was subsequently resolved by permutation importance** (`outputs/permutation_importance_157518/`, verified against the checkpointed CSVs): per-ERA5-variable channel permutation shows the gain is dominated by `t2m` (ΔNLL=+4.42) and `skt` (ΔNLL=+3.39) — exactly the channels that were silently dead (NaN→zero) in every run through job 136534 — while `swvl1`, the variable actually newly added this session, ranks 6th of 11 with **ΔRMSLE ≈ 0.00001, essentially no individual contribution**. Conclusion: the RMSLE gain from 136534→157518 is attributable almost entirely to the ERA5 data-integrity fix, not to soil moisture as a raw input channel. Whether soil moisture as an `x_med` channel helps *in addition to* the fix, isolated from that confound, has not been directly tested (would require job 136534's exact config, no `swvl1`, retrained on corrected data — not yet run).

This illustrates a general point emphasized throughout this report: **source-domain permutation importance measures predictive contribution on the source validation distribution and does not, by itself, establish geographic transferability** — it answers "does this variable help fit Brazil+Peru's 2022 validation set," not "does this variable's learned relationship hold elsewhere."

### Experiment C — Brazil+Peru-only training and held-out Latin American countries (job 157596)

Job **157596** (epoch 9) is identical to 157518's configuration (`--med_in_ch 33`, `--disable_suitability`, `--add_lc`, `risk_prior_weight=0.1`, `suppression_weight=5.0`) with one change: `--countries BRAZIL,PERU` (§4.4). Rationale: eliminate the possibility that Colombia/Argentina's unreliable zero labels (§3.2) contaminate training with a country-level reporting-activity artifact, and obtain a genuine same-continent geographic holdout.

In-domain validation on this run's own (smaller, Brazil+Peru-only) val set: MAE=16.22, Bias=−8.12, RMSE=39.65, RMSLE=1.1098, LogRatio=0.8871. **These numbers are not comparable to 157518's**, since the validation population itself differs.

**Held-out-country evaluation** (`scripts/evaluate_country_holdout.py`, §4.4; Colombia and Argentina never seen at any date during training, scored by Spearman rank correlation rather than NLL/RMSLE for the reasons in §5):

| Metric | Value |
|---|---|
| (zone, time)-level Spearman ρ | **−0.1884** (p=3.4×10⁻¹⁹⁸, n=24,957) — highly significant, wrong sign |
| Zone-level (time-averaged) Spearman ρ | **+0.0339** (p=0.32, n=868 zones) — not significant |

Colombia and Argentina are geographically and climatically much closer to Brazil/Peru than Africa is. If reporting-artifact contamination in the 4-country model were the dominant reason for poor Africa transfer, a Brazil+Peru-only model would be expected to show at least a modest positive correlation on this same-continent holdout. Instead the fine-resolution correlation is weakly *negative* and significant, and the zone-level correlation is null. **This is the first piece of direct evidence in the project that the geographic-transfer problem is not fully explained by any single confound identified so far** (LC memorization, reporting bias, dead ERA5 channels) — it appears at least partly architectural or methodological.

### Experiment D — Africa zero-shot inference

Three model variants, same architecture family, different training configurations, produce substantially different Africa 2024 predictions (all totals independently re-verified against `outputs/*/country_annual_totals.csv`):

| Model | Countries trained on | ERA5 climate channels | Total predicted (Africa, all countries) | Top-5 predicted countries |
|---|---|---|---:|---|
| 136534 | Brazil, Peru, Colombia, Argentina | Dead (silent NaN→0) | **4,836,360** (with LC at inference) | DRC (852K), Ethiopia (293K), Nigeria (288K), Angola (267K), Tanzania (262K) |
| 157518 | Brazil, Peru, Colombia, Argentina | Real (fixed) + `swvl1` | **58,717** | Nigeria (8.6K), Ghana (7.0K), Mali (6.4K), Niger (5.9K), Côte d'Ivoire (4.7K) |
| 157596 | Brazil, Peru only | Real (fixed) + `swvl1` | **460,796** | Angola (45.2K), Ethiopia (32.1K), Tanzania (31.5K), Sudan (31.3K), Nigeria (26.7K) |

**Correlation against OpenDengue** (country-month resolution; independently re-executed from `outputs/africa_2024_era5v2_swvl1_ep22/vs_opendengue_monthly.csv`, n=253 country-months): job 157518 gives **Pearson r=−0.0256, Spearman ρ=+0.0013** — reproducing `docs/experiments_log.md`'s reported "−0.026, ≈0" to within rounding. At the annual/country-level resolution (n=23), correlation is even more degenerate (Pearson r=0.0003, Spearman ρ=−0.037). Job 157596's reported correlation (Pearson r≈−0.11, Spearman ρ=−0.101, p=0.11, per `docs/experiments_log.md`) could not be independently re-derived in this session — the underlying comparison script/CSV for 157596 vs. OpenDengue was not found in the repository — but the reported p-value is internally consistent with a Spearman correlation of that magnitude computed on a comparable country-month sample size (n≈253: expected SE ≈ 1/√(n−1) ≈ 0.063, giving z≈−1.6, p≈0.11), which is at least a plausibility check, not full reproduction. **`[TO VERIFY]`: 157596's OpenDengue comparison script/artifact is missing from the repository; the correlation figure is sourced from `docs/experiments_log.md` only.**

**Summary**: three closely related model variants produce Africa totals spanning **two orders of magnitude** with **three largely non-overlapping top-country rankings**, and none shows a correlation distinguishable from zero against reported cases. This instability across otherwise-similar configurations is itself evidence against robust, demonstrated transferability — it does not by itself prove the model contains no useful biological signal, but no configuration tried so far demonstrates one either.

### Africa covariate-attribution diagnostic (perturbation on the Africa inference pass itself)

This experiment was proposed as future work in `docs/research_notes.md` (item 6) but **has since been completed** for job 157518 (`scripts/africa_covariate_attribution.py`, output `outputs/africa_covariate_attribution_157518/country_totals_by_condition.csv`, 56 African GAUL0 units, independently re-summed):

| Condition | Total predicted Africa cases | Change vs. baseline |
|---|---:|---:|
| Baseline (all real inputs) | 58,717 | — |
| ERA5 climate zeroed | 110,557 | **+88%** |
| VIIRS nightlights zeroed | 35,057 | −40% |
| FAO terrain zeroed | 42,510 | −28% |
| Land cover zeroed | 30,533 | −48% |

Zeroing VIIRS, terrain, or land cover each *reduces* total predicted Africa cases (these covariates are net contributors to the magnitude of the prediction), but zeroing ERA5 *increases* the total by ~88% — i.e., the model's real African climate signal is net-**suppressing** predictions relative to what a climate-blind version of the same model would predict. This is directly consistent with, and mechanistically corroborates, the Phase 7 finding that fixing the dead-ERA5-channel bug caused Africa's total to collapse ~100× (136534→157518, §6 Experiment D): the model's response to Africa's actual (out-of-training-distribution) climate values appears to be a dominant driver of that collapse. Note also that the zone-identity embedding was *not* included as a perturbation condition here because it is already a structural constant for every Africa tile (`x_cond=-1` everywhere, same padding embedding as any unseen zone) — a direct, Africa-specific confirmation of the same zone-embedding-cannot-transfer property established for held-out LatAm countries in §4.4.

### Experiment E — Pseudo-negative construction

See §3.5 for full methodology, thresholds, geometry, and the AND/OR discrepancy correction. Summary of results (independently re-verified against `outputs/argentina_pseudo_negatives/` and `outputs/colombia_pseudo_negatives/`):

| Country | Zones matched | Structurally negative | Zone-months flagged | Seasonal pattern |
|---|---|---|---|---|
| Argentina | 165/165 | 5/165 | 826/1,980 (41.7%) | Strong Southern-Hemisphere seasonality (July peak) |
| Colombia | 874/874 | 75/874 | 1,714/10,488 (16.3%) | Comparatively flat |

The pseudo-negative mask is explicitly a **model-independent, structural-plausibility filter** derived from an independent risk raster and a seasonal climatology — it is **not** a set of verified epidemiological absences, and should not be described as ground truth. It is validated only in the weak sense that flagged zone-months independently correlate with lower reported case counts where those are available (§3.5).

### Experiment F — Pseudo-negative evaluation and post-processing

**Does the Brazil+Peru model (157596) respect the independent pseudo-negative signal?** (`scripts/compare_argentina_predictions_vs_pseudo_neg.py`, Mann-Whitney U test, H1: flagged-predicted-intensity < not-flagged-predicted-intensity; independently re-verified against `outputs/{argentina,colombia}_holdout_157596/pseudo_neg_comparison_summary.txt`):

| Country | Flagged mean pred. intensity | Not-flagged mean pred. intensity | Mann-Whitney p (H1: flagged < not-flagged) |
|---|---:|---:|---|
| Argentina | 0.0912 | 0.0785 | p=0.93 — **wrong direction**: flagged zone-months predicted *higher*, not lower |
| Colombia | 0.0227 | 0.0407 | p≈6×10⁻³⁶ — correct direction |

Argentina fails this basic sanity check outright (flagged/implausible zone-months are predicted with *higher*, not lower, intensity). Colombia gets the direction right, but on a much smaller flagged fraction (3.4% of matched records vs. Argentina's 31.8%) and against a baseline (zone,time) correlation already indistinguishable from zero.

**Post-processing check** (`scripts/postprocess_check_pseudo_neg.py`; hard-overrides predicted intensity to 0 wherever pseudo-negative-flagged, and separately re-scores ranking restricted to the non-flagged/"plausible" subset only; **independently re-executed in this session, reproducing the logged numbers exactly**):

| Country | Baseline ρ | Post-processed (flagged→0) ρ | Plausible-subset-only ρ |
|---|---:|---:|---:|
| Argentina | +0.0366 (p=8.4×10⁻⁸, n=21,412) | **+0.1504** (p=1.7×10⁻¹⁰⁸) | +0.0445 (p=7.2×10⁻⁸, n=14,610) |
| Colombia | −0.0087 (p=0.031, n=61,505) | +0.0130 (p=0.0013) | −0.0141 (p=6.1×10⁻⁴, n=59,395) |

**Interpretation**: post-processing lifts Argentina's overall correlation meaningfully (+0.114), driven by correcting the 31.8% of zone-months the raw model scores as risky but which are structurally implausible. It barely moves Colombia's (+0.022), because only 3.4% of Colombia's zone-months are flagged, leaving little zero-inflation to correct. In **both** countries, ranking skill restricted to the plausible subset alone is still ~0 (Argentina +0.0445, Colombia −0.0141) and, per §6 Experiment G below, is corroborated by a near-zero within-month spatial-ranking result on the same subsets. **This means a two-stage (presence/absence + conditional-intensity) architecture would likely reproduce the post-processing gain (correctly fixing the "predicts risk where risk is structurally impossible" symptom) but would not, by itself, fix the deeper problem** — the conditional-intensity head would face the same near-zero ranking skill the current single-stage model already shows on non-flagged data. This diagnostic result should not be read as evidence that conditional intensity prediction is "solved" by post-processing; it isolates a real and fixable failure mode (zero-inflation in structurally-implausible zones) from a still-unsolved one (ranking among plausible zones).

### Experiment G — Within-month spatial ranking

This metric strips out broad temporal/seasonal covariation and asks whether the model correctly ranks higher- vs. lower-incidence zones **within the same time period** — the most direct test of spatially-resolved skill, and the most relevant to burden-mapping use cases. Computed per week (the underlying cadence is weekly, not monthly, despite the diagnostic scripts' `monthly_spatial_rho` naming — confirmed from the actual date index in `outputs/source_domain_monthly_spatial_rho/monthly_spatial_rho.csv`, e.g. `2022-01-03, 2022-01-10, 2022-01-17, ...`), independently re-verified against the underlying `summary.json`/`plausible_diagnostics.json` files (all figures below reproduce exactly):

| Domain | Weeks | Mean ρ | Median ρ | Significant weeks (p<0.05) | Positive weeks |
|---|---:|---:|---:|---:|---:|
| Brazil+Peru source validation (job 157596, in-domain 2022 holdout) | 52 | **+0.306** | +0.297 | 92.3% | 100% |
| Argentina plausible subset (job 157596, held out) | 245 | **+0.014** | — | 6.1% | 35.9% |
| Colombia plausible subset (job 157596, held out) | 380 | **−0.035** | — | 11.6% | 41.3% |

Pooled Brazil+Peru zone-time correlation (all weeks combined, not averaged per-week): **ρ=+0.344, p≈0, n=18,997**. Both the "plausible" subsets above exclude pseudo-negative-flagged zone-months (§3.5), so this isolates ranking skill among zones the model is not being penalized for predicting risk in structurally-implausible places.

**Main finding**: the model shows consistent, statistically robust source-domain spatial ranking skill (92% of weeks individually significant, 100% positive-signed), but that skill is **nearly absent** in both held-out countries (6% and 12% of weeks significant, means near zero, Colombia's mean weakly *negative*). This is the cleanest, most direct evidence in the project for a genuine geographic-transfer failure in the specific capability (within-period spatial ranking) that matters most for burden mapping — as distinct from temporal/seasonal aggregate agreement, which can be much stronger even when spatial ranking is near zero (see §7 for the reconciliation).

### Experiment H — Branch permutation importance across domains

Feature-level permutation (`scripts/permutation_importance_157596_source.py` for the source domain, `scripts/target_country_permutation_importance.py` for Argentina/Colombia): cached per-branch feature vectors (the tensors feeding `torch.cat` at `transformer.py:475`) are permuted across the evaluation pool, the cheap decode tail is re-run, and the resulting metric change is recorded, `K` repeats per branch (K=20 for the source-domain run; K=5 for the target-country runs, over pools of n=512/n≈12,000 samples respectively — a smaller K for the target runs, worth noting as a methodological asymmetry).

**Sign convention** (read directly from source: `target_country_permutation_importance.py:284`, `permutation_importance.py:446`) — `delta = mean(permuted_metric) − baseline_metric` in **both** the source (NLL) and target (Spearman ρ) tables. Because higher NLL is *worse* but higher ρ is *better*, the practical interpretation of a positive vs. negative delta **flips between the two columns**:
- **ΔNLL > 0** → permuting the branch away *increases* loss → the branch was helping (matters for in-domain fit).
- **Δρ < 0** → permuting the branch away *decreases* rank correlation → the branch was contributing (weakly) positively to the already-weak target-domain ranking skill.
- **Δρ > 0** → permuting the branch away *increases* rank correlation → the branch was net-unhelpful/noisy for target-domain ranking (removing it improves things).

All figures below independently re-verified against the raw CSVs on the HPC output filesystem (`outputs/permutation_importance_157596_source/permutation_importance.csv`, `outputs/{argentina,colombia}_target_permutation_importance/branch_permutation_importance.csv`), reproducing the logged values to the reported precision:

| Branch | Brazil+Peru source ΔPoisson-NLL | Argentina plausible Δρ | Colombia plausible Δρ |
|---|---:|---:|---:|
| Land cover | **+72.29** | −0.0072 | **+0.0122** |
| ERA5 climate (incl. swvl1) | +29.14 | **−0.0517** | +0.0014 |
| VIIRS nightlights | +7.26 | +0.0030 | +0.0012 |
| Zone identity embedding | +2.12 | +0.0012 | −0.0003 |
| Static/FAO terrain | +0.98 | +0.0009 | +0.0011 |
| Aedes suitability | ~0.00 | ~0.0000 | ~0.0000 |

**Interpretation, applying the sign convention correctly**:
- **Land cover dominates in-domain skill by a wide margin** (2.5× ERA5's ΔNLL). In Argentina its target-domain effect is small but in the *helpful* direction (Δρ=−0.0072, i.e. removing it slightly hurts the already-weak ranking); in Colombia it is in the *unhelpful* direction and the largest-magnitude effect of any branch there (Δρ=+0.0122 — removing land cover slightly *improves* Colombia's already-negative correlation). Land cover's large in-domain contribution therefore does **not** translate into a consistent, transportable target-domain contribution — in one held-out country it helps a little, in the other it actively hurts a little. This is consistent with (though does not, by itself, prove) the LC embedding encoding Latin-America-specific land-cover-to-dengue correlations rather than a transportable biophysical relationship.
- **ERA5 climate shows the largest target-domain effect of any branch, but only in Argentina** (Δρ=−0.0517 — removing it collapses Argentina's already-weak mean ranking from ρ≈0.047 baseline toward ≈0). In Colombia its effect is negligible (Δρ=+0.0014). This effect **should not be presented as evidence of a robust, transferable climate-ranking relationship**: it is a single-checkpoint, single-country result, and Experiment G already establishes that Argentina's within-month spatial ranking skill is itself close to zero (mean ρ=+0.014, only 6% of weeks significant) even *with* the ERA5 branch intact — so "ERA5 matters more than the alternative of not having it" is a different and much weaker claim than "ERA5 carries a genuine transferable spatial-climate signal." A supplementary, smaller-sample (n=4,904, vs. 11,997 for the whole-branch table — not directly magnitude-comparable) per-ERA5-variable breakdown for Argentina (triggered because the whole-branch effect exceeded a 0.02 trigger threshold; skipped for Colombia because its whole-branch effect (+0.0014) was below that threshold) ranks `swvl1` (Δρ=−0.0117) and `t2m` (Δρ=−0.0087) as the largest individual contributors within the branch, with `tp`/`pev` (precipitation/evaporation) essentially uninformative.
- **Zone embedding ranks 4th of 6 branches in-domain** — the hypothesis (posed explicitly in `docs/research_notes.md` as a specific, checkable prediction before this experiment was run) that the zone-identity lookup table dominates in-domain skill, and is therefore a large hidden reason for poor transfer, is **not supported**. This is a clean negative result for that specific hypothesis, even though the zone embedding remains structurally non-transportable by construction (§4.4) — it just isn't carrying most of the model's in-domain predictive power.
- **Aedes suitability shows ~zero importance in both domains for this checkpoint** — expected and uninformative about the branch's general usefulness, since job 157596 was trained with `--disable_suitability` (constant-zero input, same caveat as job 136534, §3.4). This is a property of this checkpoint's training configuration, not evidence the suitability formulation itself carries no signal.

**Methodological caveat carried forward from `docs/research_notes.md`, restated precisely**: the source-domain metric (ΔNLL) and target-domain metric (Δρ) are different quantities on different scales and **must not be compared numerically** — only within-column rankings (which branch matters most for that particular metric, in that particular domain) are meaningful.

---

## 7. Cross-Experiment Synthesis and Interpretation

1. **The Brazil+Peru model has measurable, statistically robust in-domain spatial predictive skill** (Experiment G: mean within-week Spearman ρ=+0.306, 92% of weeks individually significant, 100% positive-signed, pooled ρ=+0.344 on n=18,997 zone-weeks).
2. **That spatial skill collapses on geographically held-out Argentina and Colombia** — both in within-month spatial ranking (Experiment G: mean ρ=+0.014 / −0.035, 6%/12% significant) and, at finer resolution, in outright sign-reversal (Experiment C: (zone,time) ρ=−0.188, p≈0). This collapse occurs on a **same-continent** holdout, which argues against attributing the transfer problem entirely to cross-continent covariate shift.
3. **Land cover is the dominant source-domain predictive branch** (Experiment H: ΔNLL=+72.3, 2.5× the next-largest branch) **but its target-domain effect is small and inconsistent in sign between the two held-out countries** (mildly helpful in Argentina, mildly harmful in Colombia). The evidence is **consistent with, but does not by itself prove**, land-cover encoding domain-specific spatial associations rather than a transportable biophysical relationship — this remains a hypothesis pending the land-cover-ablation experiment currently underway (§9).
4. **ERA5 climate shows a real, sizeable target-domain effect, but only in Argentina, and should not be over-interpreted as evidence of a transferable climate-ranking mechanism.** Argentina's own within-month spatial ranking skill is itself close to zero even with ERA5 present (Experiment G); "removing ERA5 makes the already-weak signal collapse further toward zero" is a materially weaker claim than "ERA5 encodes a transferable spatial-climate relationship." The Africa covariate-attribution diagnostic additionally shows ERA5's effect on the *magnitude* of Africa's total prediction is large and in the *suppressing* direction (zeroing it roughly doubles the Africa total) — a different, and separately noteworthy, effect from its (weak) contribution to spatial ranking.
5. **Temporal aggregate correlations can coexist with near-zero spatial ranking skill, and should not be read as evidence of a transferable epidemiological mechanism on their own.** The `plausible_diagnostics.json` outputs (§6 Experiment G/underlying data) show Argentina's country-month temporal correlation is comparatively strong (ρ=0.312, n=297 months) and its zone-level time-averaged correlation is moderate (ρ=0.351, n=140 zones), even though its within-month *spatial* ranking is near zero. Colombia shows the same pattern even more starkly: country-month ρ=0.792 (n=459) and zone-level ρ=0.635 (n=702), alongside within-month spatial ρ=−0.035. The internal diagnostic text in `plausible_diagnostics.json` states this directly: *"Temporal (seasonal) signal present, spatial intensity ranking is not — model captures seasonality but not spatial intensity."* This is an important reconciliation point: **a model can show strong-looking aggregate/seasonal agreement while having essentially no ability to say which zones, within a given period, have relatively more or fewer cases** — and it is specifically the latter capability that spatially-resolved burden mapping (the actual downstream use case for the Africa application) requires.
6. **African predictions vary substantially across model variants and have not yet demonstrated robust, validated agreement with OpenDengue** — three variants span two orders of magnitude in total predicted cases with largely disjoint country rankings (Experiment D), and the correlation against available (sparse, country-month, Admin0-only — §3.3) OpenDengue data is statistically indistinguishable from zero for every variant tested. The covariate-attribution diagnostic on the Africa inference pass itself (§6, after Experiment D) shows the model's real response to African climate covariates is a dominant driver of the ~100× swing in total predicted cases between the dead-ERA5-channel checkpoint (136534) and the corrected-ERA5 checkpoint (157518) — consistent with, though not conclusive proof of, the model extrapolating poorly outside its Latin-American training climate range.

**Overall**: the accumulated evidence across Experiments C, D, G, and H is more consistent with a **geographic-transfer failure that is at least partly architectural or methodological** than with any single identified, fixable covariate or data-quality confound. Several genuine confounds *were* found and fixed over the course of the project (dead ERA5 channels, unwired suitability branch, reporting-bias-contaminated training labels) without resolving the core problem — each fix changed the Africa prediction substantially (in magnitude and in country ranking) without producing a configuration that demonstrates real transfer skill on either the same-continent or cross-continent test.

---

## 8. Limitations

- **Surveillance completeness and country-specific reporting practices** (§3.2) mean that "confirmed zero" is not a comparable label across Brazil, Peru, Colombia, and Argentina, and OpenDengue-derived Africa data (§3.3) is a compiled, heterogeneous, and independently known-to-be severely underreported source.
- **Recorded zeros, pseudo-negatives, and true epidemiological absence are three distinct things** and must not be conflated. The pseudo-negative mask (Experiment E) is an explicitly model-independent *structural plausibility filter*, not ground truth, and should never be described or used as verified absence data.
- **African temporal coverage is limited and uneven** (§3.3): 391 rows, Admin0-level only, spanning 2019–2025 with no data at all in 2020–2022, concentrated in 2024 (255/391 rows) but still incomplete (255 of 276 possible 2024 country-months). Any temporal correlation computed against this reference has limited statistical power and is sensitive to a small number of high-magnitude observations and to the specific subset of country-months available.
- **Seasonal structure and a handful of high-magnitude observations can dominate aggregate correlations** (§7, point 5) — this is precisely why the within-month spatial-ranking metric (Experiment G) was introduced, and why temporal/zone-averaged correlations alone should not be read as evidence of transferable spatial skill.
- **Differences in target definitions, reporting systems, spatial aggregation, and population coverage** exist between the LatAm admin2 training targets and the Africa Admin0 evaluation reference; the two are not directly comparable without the additional zone→country aggregation step described in §4.2, which itself discards all spatial resolution for the comparison.
- **Source/target covariate shift and extrapolation**: the model's ERA5, land-cover, and nightlight inputs for Africa lie at least partly outside the range seen during Latin American training; the covariate-attribution diagnostic (after Experiment D) shows this shift has a large, non-trivial effect on predicted magnitude, but the pipeline has no mechanism to detect or flag out-of-distribution extrapolation at inference time.
- **Branch permutation-importance effects depend on the evaluation distribution and metric** — a branch's importance on Brazil+Peru's 2022 validation set is not the same quantity as its importance on Argentina's or Colombia's plausible subset, and the ΔNLL/Δρ columns in Experiment H's table are on different scales and must not be compared numerically across domains.
- **Predictive association is not causal explanation.** Permutation importance (whether source- or target-domain) is a sensitivity diagnostic — it identifies which inputs the model's *output* is sensitive to, not why, and not whether the underlying relationship reflects a genuine biophysical mechanism versus a spurious correlation specific to the training data.
- **Plausible-looking maps or totals are not evidence of accurate transfer.** Job 157518's Africa total (58,717) is, coincidentally, close in order of magnitude to OpenDengue's raw (severely underreported) total (~161K for the 23 countries with any data) — but its correlation with the actual spatial/temporal pattern of those reports is statistically indistinguishable from zero (§6, Experiment D). A total that happens to land in a plausible range is not validation of the underlying spatial or temporal pattern.
- **Sample-size/methodology asymmetries within Experiment H**: the source-domain permutation run used K=20 repeats over a 512-sample pool; the target-country runs used K=5 repeats over a much larger (~12,000-sample) pool, and the supplementary Argentina per-ERA5-variable breakdown used a different, smaller (n=4,904) subsample with a materially different baseline correlation than the whole-branch table — these are not perfectly matched experimental conditions and should be read as directionally informative rather than precisely comparable.

---

## 9. Proposed Next Steps

The originally intended pipeline (`docs/research_notes.md`) was: (1) train on Brazil+Peru with observed labels; (2) evaluate zero-shot on Argentina/Colombia using pseudo-negative masks as a structural diagnostic; (3) train a full-Latin-America model, potentially incorporating pseudo-negative information; (4) apply zero-shot to Africa and compare with OpenDengue. Steps (1)–(2) are now substantially complete (Experiments C, E, F, G, H); step (3) has not been run; step (4) has been run for three model variants but has not produced a validated result. Given the Experiment G/H evidence that the transfer failure looks at least partly architectural, **this strategy should be revised to prioritize isolating the architectural question (is land cover, or the single-stage intensity objective, driving the transfer failure?) before investing in a full-Latin-America retrain**, since a retrain on the current architecture/objective would not by itself address the demonstrated within-month spatial-ranking failure.

**The following are proposals; none has been completed except where explicitly noted as in progress.**

1. **Brazil+Peru training ablation without land cover.** *Status: in progress, not yet complete.* Job **158088** (`scripts/submit_lc_sup5p0_era5v2_swvl1_brazilperu_noLC_temporal.pbs`, `--disable_lc`, otherwise identical to job 157596) was submitted 2026-09-21 and was still **running** (PBS state `R`, ~24 min elapsed of a 24h walltime request) at the time this report was compiled — no results exist yet. This directly tests whether removing land cover narrows the Brazil+Peru→Argentina/Colombia within-month spatial-ranking gap (Experiment G), motivated exactly by the Experiment H finding that land cover dominates in-domain skill without a correspondingly consistent target-domain contribution.
2. Compare a full-Latin-America observed-label model against a pseudo-negative-regularized variant, keeping the distinction between observed labels and weak structural priors explicit in any resulting analysis — not yet attempted.
3. Compare Africa predictions against a simple seasonal-naive baseline (e.g., predicting each country-month from the same month one year prior), conditional on whether the available African series (§3.3: sparse, gapped, concentrated in 2024) supports it at all — not yet attempted, and the 2020–2022 data gap may make a naive year-over-year baseline infeasible for most country-months.
4. Evaluate Africa at separated levels — country-month temporal association, within-country spatial ranking (blocked at present: §3.3 confirms the available OpenDengue-derived African reference is Admin0-only, so no subnational spatial ranking evaluation is currently possible without a different data source), and aggregate magnitude — rather than collapsing to a single correlation number.
5. Preserve a genuinely zero-shot evaluation discipline: do not use African labels for model fitting or any form of tuning (including checkpoint selection), consistent with the practice followed so far.
6. Finish the three Phase 6 architecture ablations (no-VIIRS, SM, GPW-as-static-feature) **on matched temporal splits** — currently blocked: the no-VIIRS ablation has no corresponding prediction run traced anywhere in the repository; the GPW-as-static-feature ablation (job 137291) reached a checkpoint but has no recorded validation metric; the SM ablation (job 137048, RMSLE=0.9160) validated on a different year/window (2020, train 2016–2019) than the current-generation models (2022, train 2012–2021) and is therefore not a fair comparison as reported.

---

## 10. Conclusion

Across eight phases of experimentation, this project has iteratively diagnosed and corrected a series of genuine methodological problems — an unstable population-weighted loss, a silently dead set of ERA5 channels, an unwired suitability branch, and reporting-bias-contaminated training labels — each of which materially changed model behavior and Africa predictions. None of these fixes, individually or in combination, produced a model that demonstrates robust geographic transfer skill, whether measured on a same-continent held-out country pair (Argentina, Colombia: within-month spatial ranking ρ≈0.01 and −0.04 respectively, vs. ρ≈0.31 in-domain) or on the actual cross-continent Africa target (correlation against OpenDengue statistically indistinguishable from zero across all three model variants tested, with total predicted cases varying by two orders of magnitude between variants). Branch-level permutation importance shows the single largest driver of in-domain skill (land cover) does not translate into a consistent target-domain contribution, while the branch showing the clearest target-domain effect (ERA5, in Argentina specifically) does so against a backdrop of near-zero overall spatial-ranking skill in that country — a pattern that argues for caution in attributing any of the observed target-domain associations to a genuinely transferable epidemiological mechanism. The evidence to date is best summarized as: **this architecture and training recipe, as currently configured, has not been shown to transfer spatial dengue-risk ranking skill geographically — within Latin America or to Africa — even though it fits its Latin American training/validation domain well.** Whether this is fixable by removing the land-cover branch, redesigning the intensity-ranking objective, or a more fundamental architectural change is the open question the next round of experiments (§9, one of which is already running) is designed to answer.
