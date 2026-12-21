# Technical validation of Sentinel-1 soil moisture against a dengue risk surface

Analysis date: 2026-11-07. Code: `scripts/s1_validation/`. Tables and figures: `outputs/s1_validation/` (gitignored).

## 1. Summary

**Does high-resolution S1 soil moisture add spatial information about dengue environmental risk beyond ERA5-Land? On this evidence, not once population and terrain are accounted for.**

| Question | Result | Evidence |
|---|---|---|
| Is S1 more strongly associated with risk than ERA5-Land `swvl1`? | Not demonstrably | ρ −0.22 vs −0.06; paired difference in \|ρ\| +0.16 (95% CI −0.10, 0.23); sign changes outside Brazil |
| How much of S1's spatial variation does the ERA5-Land grid lose? | Locally, about half | Within 0.1° cells: 14.7% of domain-wide variance; median 49% (IQR 33–64%) within 2° windows; split-half r = 0.98, an upper bound because swath and calibration artefacts also repeat |
| Does native resolution beat aggregated S1? | No, for the mean | ρ(native) − ρ(aggregated) at most 0.006 in magnitude, CIs include 0, from 0.1° to 1° |
| Does the full native distribution help at the 1/24° risk support? | Only without population | Beyond the 1/24° mean: +0.029 (0.019, 0.038) over ERA5-Land; −0.008 (−0.015, 0.001) with population; within-parent partial ρ at most 0.04 in magnitude |
| Do heterogeneity features add skill over ERA5-Land? | Yes, without controls | 0.1° cells: ΔR² +0.057 (0.014, 0.101), 9/10 folds |
| Does that survive population and terrain? | No | 0.1° cells: +0.008 (−0.006, 0.021). Admin2: −0.015 (−0.049, 0.019) |
| Does S1 add skill within countries? | Not after population | Random-effects mean, S1 mean at 1/24°, 8 countries: +0.019 (0.001, 0.038) over ERA5-Land; +0.004 (−0.004, 0.011) with population. No FDR-significant country gain with population |
| Does S1 track risk within ERA5 cells? | Essentially no | Anomaly ρ −0.026; partial ρ −0.010; median per-cell ρ 0.00 |
| Does S1 add skill for observed dengue? | No detectable gain | ΔR² −0.047 to +0.035, every CI includes 0 |
| Does S1 improve a count model of total cases, with surveillance quality controlled? | No | Held-out NB log-likelihood per unit −0.019 to −0.126, CIs include 0 in 17/18 tests. In-sample S1 rate ratio about 0.85 per SD, which does not transfer to held-out regions |
| Do S1 anomalies predict case anomalies beyond ERA5-Land anomalies? | Not robustly | Brazil 1.037 (0.993, 1.083) per SD; future S1 (placebo) 1.063 (0.964, 1.173); sign and significance depend on fixed effects and period |

**What the data do support:** S1 and ERA5-Land are distinct descriptions of the land surface (Admin2 ρ = 0.67), and S1 resolves floodplain structure and within-cell variability that ERA5-Land does not represent (Fig. 1). That complementarity is a defensible claim for the Data Descriptor. A claim that S1 improves dengue risk characterisation is not.

**This is a weak test of S1's epidemiological value.** The risk surface has no soil moisture input and is dominated by population and temperature, so it cannot reward soil moisture information that it never contained. The risk-surface analyses are climatological. S1's temporal dynamics are tested only against case anomalies (§7.2), and that test is weak.

## 2. Inspection and verification

| Item | Status | Finding |
|---|---|---|
| S1 product identity | Confirmed by the data owner | S1-DPA (Fan et al. 2025; PANGAEA 10.1594/PANGAEA.968754); files match it on coverage, resolution, scale and naming |
| S1 files | Verified | 5,094 global files, 2016-01-01 to 2022-12-31, 0.00898°, int16, scale 1000 |
| S1 value range | Verified | Floor 0.020, with a pile-up at 0.590 |
| S1 masks | Partly verified | Flags: 32767 (wetland, urban, snow/ice, water and apparently unobserved), 32766 (T < 275.15 K), 32765 (snow > 10%) |
| S1 sampling | Verified | About 0.3–4.6% of the domain valid per pass; a median Admin2 unit has 218 observations per pixel over 7 years. Counts in the western Amazon vary from about 150 to 550 with swath geometry |
| S1 after S1B loss | Sensitivity run | S1 mean with and without 2022 is near identical at Admin2 (ρ = 0.9997) |
| S1 independence from ERA5 | Per paper | SMAP L3 9 km calibration, MODIS NDVI, OpenLandMap clay; ERA5-Land used only for snow and temperature masks |
| "ERA5" files | Verified | Actually ERA5-Land at 0.1°, lat −55 to 13.3, lon −83 to −28.9 |
| ERA5 time sampling | Verified, **important** | Daily **00 UTC snapshots, not daily means** (`src/eo_data/era5.py:121`), about 18:30–22:00 local solar time with a longitude-dependent bias; `tp` at 00 UTC is the previous day's total |
| Risk raster source | Well supported, not byte-verified | Layout matches `Arbo_riskmaps_public` (Lim et al. 2025, *Nat Commun* 16:3418). Paper states 0.05°; the local raster is 1/24°, unresolved |
| Grid alignment | Verified | Risk, Admin0, Admin2, Tsuit, LandScan, elevation and slope: same CRS and shape, maximum corner shift 3×10⁻¹⁰°. S1 and ERA5-Land are on other grids and are mapped explicitly |
| Case data | Verified, **important** | See section 7 |
| LandScan units | Checked | Persons: 112M across the 2,907 merged Brazilian units |
| Land cover | Not available | Only Africa MCD12Q1 is local, so no land-cover stratification |
| Africa | Not analysed | Raw S1 is global, contradicting `docs/experiments_log.md`, but local Africa ERA5 covers only 2024–25. The matched domain is South America and southern Central America, excluding Mexico and northern Central America |

### Circularity of the risk surface

Soil moisture is **not** a covariate, and ERA5 is not a direct input. Independence still does not hold:

- **Direct, structural link to temperature.** Locally, every pixel with Tsuit below 4% of the raster maximum (226,622) has risk = 0. The smallest Tsuit value with risk > 0 is 226,621.9, and this rule explains 96% of all zeros globally. This reproduces the paper's post-hoc mask.
- **Shared physical signal.** The dengue model uses TerraClimate temperature and precipitation, which measure the same fields as ERA5-Land.
- **Population is an input** (LandScan). This is why population dominates the association (ρ = 0.60).
- **Shared NDVI pathway.** S1-DPA and the risk model both use MODIS NDVI. It cannot be controlled here because no MOD13 NDVI is local.

Everything below is therefore **consistency with a model-derived surface, not independent epidemiological validation.**

`docs/reports/zero_shot_transfer_africa.md:72` attributes this raster to the Logit/GAM in `dengue_risk.py` and calls it independent. The paper describes a random forest ensemble, so that statement needs correcting.

## 3. Methods

**Temporal aggregation.** Calendar-month-balanced climatologies, 2016–2022, so uneven S1 sampling across seasons does not become a spatial signal. Requires at least 3 observations per month and 10 valid months. ERA5-Land `swvl1` was also co-sampled on S1 dates. Wet and dry seasons are the extreme circular 3-month means.

**Supports.** Admin2 units; fixed 0.1° cells, thinned to every third cell in each direction for modelling; and 1/24° sub-cells within 0.1° cells.

**Sample flow (Admin2).** 8,377 units in window → 8,369 wholly inside the domain → 7,938 with ≥ 4 risk pixels → 7,784 with S1 valid fraction ≥ 0.5 → 7,291 not mostly masked by the temperature rule → **7,279 complete cases**. Brazil supplies 5,200 (71%).

**Inference.** Block bootstrap (2,000 draws, 9.9° blocks from the Moran zero-crossing of risk at 1,100 km, 25 blocks); Clifford-Richardson effective sample size on ranks; BH-FDR.

**Models.** Additive spline GAMs on logit(risk), lambda chosen by GCV on training data only. 10 folds of 5° blocks with a 1° training buffer, on identical samples and splits. M1 ERA5-Land; M2 + coarse S1; M3 + native S1; M4 S1 alone. Reported CIs are t intervals across folds.

**Leakage and analysis order.**

*Inside cross-validation.* Every fitted quantity is estimated on training folds only: GAM smoothing (GCV), spline bases (count-model test values are clipped to the training range), and the negative-binomial dispersion. Nested models share identical samples and folds, and the 1° buffer drops training units next to each test block.

*Fixed before any outcome model was fitted:*
- product thresholds (S1-DPA valid range and flags, the 0.590 cap)
- climatology rules (≥ 3 observations per month, ≥ 10 valid months, validity fractions)
- the wetness thresholds 0.30 and 0.40 m³/m³, taken from soil physics, not tuned
- block size, fold count and buffer
- the Experiment H eligibility rules, set from sample geometry
- the case-count design (`config.py`, "fixed before any count model was fitted")
- the example windows for Fig. 6, chosen by quantile rule

*Rules that use the outcome, and how.*
- **Temperature mask.** Exclusion by temperature suitability below 4% of its maximum reproduces the risk paper's published mask. It is applied to every model alike, so it changes the sample but not the comparison.
- **Bootstrap block size.** It comes from the autocorrelation range of risk. It affects confidence intervals only, not which features are selected.
- **Within-country models (Experiment H).** Features and logit(risk) are centred on country means from the full sample, so held-out units contribute to their country's mean. The effect is equal across nested models, but it was not quantified. Re-estimating the means on training folds only would remove it.
- **Count models.** Covariates are standardised on the full sample. This uses no outcome.

*Changed after seeing results.*
- **Experiment R** was prompted by the population result in Experiment A and the M3x result in Experiment C, so it is post hoc.
- **Experiments G and H and the case-count tests (§7.1–7.2)** were added after the main analysis was complete. Each design was fixed before its models were fitted.
- **The ≥ 80% completeness rule** was planned and then set aside, because it selects on the outcome (§7).
- **The negative-binomial dispersion estimator** was replaced after the first run, because known-useful controls lowered held-out likelihood (§7.1). The criterion was the controls' behaviour, not S1's, and S1 additions remained negative before and after.

Each post hoc analysis was specified as a test of an apparent gain and would have been reported whichever way it came out. None of them reversed the main conclusion.

## 4. Experiment A: spatial association

Admin2, n = 7,279 (Fig. 2; `expA_association.csv`).

| Variable | ρ | 95% CI | n_eff | FDR p | Within-country ρ | CV R² (univariate GAM) |
|---|---:|---:|---:|---:|---:|---:|
| Log population | 0.605 | 0.499, 0.733 | 102 | < 0.001 | 0.668 | 0.344 |
| S1 annual mean | −0.220 | −0.380, −0.046 | 44 | 0.705 | −0.126 | −0.088 |
| S1 wettest quarter | −0.220 | −0.360, −0.070 | 50 | 0.705 | −0.154 | −0.064 |
| S1 driest quarter | −0.200 | −0.372, −0.016 | 44 | 0.705 | −0.079 | −0.080 |
| Precipitation | −0.199 | −0.383, 0.081 | 37 | 0.709 | −0.161 | −0.129 |
| Temperature suitability | −0.114 | −0.321, 0.185 | 40 | 0.852 | −0.153 | 0.109 |
| t2m | −0.062 | −0.291, 0.240 | 40 | 0.852 | −0.151 | 0.131 |
| ERA5-Land `swvl1` mean | −0.058 | −0.235, 0.140 | 43 | 0.852 | −0.007 | −0.243 |
| RH | 0.055 | −0.155, 0.287 | 71 | 0.852 | 0.094 | 0.017 |

- **Only population survives correction.** The S1 bootstrap CIs exclude zero, but the Dutilleul test does not reject (p = 0.15, n_eff = 44). With 25 blocks the bootstrap is probably anti-conservative, so the conservative reading applies.
- **S1 is not demonstrably stronger than `swvl1`.** Paired difference in |ρ| +0.16 (−0.10, 0.23). Co-sampling ERA5-Land on S1 dates changes nothing (ρ −0.060), so sampling differences do not explain the gap.
- **The association is regionally unstable.** Brazil: S1 −0.18, `swvl1` −0.04. All other countries: S1 +0.08, `swvl1` +0.33, precipitation +0.37. Outside Brazil, S1 is the weakest of these variables.
- **It depends on capped retrievals.** Restricting to units with cap fraction ≤ 0.05 moves S1 from −0.22 to −0.05. Capped pixels concentrate in floodplains, where retrievals may reflect inundation, not soil moisture.
- **The sign is probably not vector ecology.** Wetter S1 goes with lower risk largely because the wet Amazon is sparsely populated. Partial ρ given climate, population and terrain falls to −0.072 (−0.163, 0.027).

**Missingness is informative.** Units dropped for low S1 validity have higher risk (median 0.81 vs 0.67, n = 154) and higher log population (6.74 vs 5.05). S1's urban exclusion therefore removes part of the highest-risk landscape.

## 5. Experiment B: resolution

**Aggregation (Fig. 3).** Native and 0.1° Admin2 means are almost the same variable (ρ = 0.996). ρ stays between −0.218 and −0.222 from native through 1°, and this holds in small units too (median 9 pixels). Averaging within Admin2 removes any advantage of the finer grid.

**Fixed 0.1° cells** (`expB_cell_associations.csv`, n = 130,321; n_eff about 20–110 after thinning to 8,000 cells):

| Feature | ρ with risk | Partial ρ given ERA5-Land |
|---|---:|---:|
| S1 0.1° mean | −0.178 | −0.291 |
| Within-cell SD | 0.210 | 0.218 |
| Fraction ≥ 0.30 m³/m³ | −0.259 | −0.391 |
| q90 | −0.136 | −0.213 |

These partial correlations do not control for population. The controlled result is in section 6.

**Within ERA5 cells** (`expB_within_cell.csv`, 738,596 sub-cells in 129,021 cells). Anomaly ρ −0.026 (−0.037, −0.011); partial ρ given elevation, slope and population −0.010 (−0.016, −0.002); median per-cell ρ 0.00; 47% of cells positive. The CIs exclude zero only because of sample size, and the effect is negligible. Only 12.6% of risk variance and 5.1% of S1 variance is within-cell, and each 0.1° cell holds only about 6 sub-cells, so this test has a limited dynamic range.

**Spatial information lost on the ERA5-Land grid (Fig. 6).**

*Method* (`scripts/s1_validation/aggregation.py`, `aggregation_scale_variance.csv`, `aggregation_windows.csv`):
- The native climatological mean (about 1 km) is split into between-cell and within-cell variance at each grid size from 0.05° to 1°.
- The within-cell share is the variance a grid of that size cannot represent.
- **Shared support.** Statistics use pixels valid in all years and in both halves (odd and even years).
- **Repeatability check.** Within-cell residuals are correlated between odd-year and even-year means, and the correlation is projected to the full record with Spearman-Brown. This separates repeatable structure from retrieval noise.
- **Example windows.** These were fixed by rule: 2° windows with ≥ 60% valid pixels (357 eligible), at the 10th, 50th and 90th percentile of the within-0.1° share. All three fall in Brazil.

| Grid | Within-cell share, whole domain | Repeatable share | Within-cell share, median 2° window (IQR) |
|---|---:|---:|---:|
| 0.05° | 11.6% | 11.4% | 39% (25–51%) |
| **0.1° (ERA5-Land)** | **14.7%** | **14.5%** | **49% (33–64%)** |
| 0.25° | 17.9% | 17.7% | 60% (43–76%) |
| 0.5° | 21.2% | 20.9% | 72% (56–85%) |
| 1° | 26.1% | 25.8% | 87% (76–95%) |

- **Across the domain**, about 15% of S1's spatial variance lies inside 0.1° cells. Most of the domain-wide contrast is between regions, which a 0.1° grid captures.
- **Locally**, the loss is large. Within a typical 2° landscape, about half of S1's spatial variation is below the ERA5-Land grid, and a quarter of windows lose two thirds or more.
- **The structure is repeatable.** The split-half correlation of within-cell residuals is 0.98 at every scale, so the lost variation is not random retrieval noise.
- **Repeatable is not the same as geophysical.**
  - Both halves share orbit geometry and S1-DPA's calibration parameters, so swath seams and parameter artefacts repeat as well.
  - Fig. 6 shows both: straight linear features, and square patches of uniform value at roughly 0.1° scale. Their edges do not align with the ERA5-Land 0.1° grid or the SMAP 9 km EASE grid, and the mean is a per-pixel time average, so they come from the product; their source is not identified.
  - The repeatable share is therefore an upper bound on real sub-grid soil moisture structure.
- **The earlier 5.1% figure** (within-cell share of 1/24° sub-cell means) is lower because each 0.1° cell holds about 6 sub-cell means, which already average away most pixel-scale variation.

**Reading for the Data Descriptor.** Aggregation to the ERA5-Land grid discards a substantial, repeatable part of S1's local spatial structure. This is the strongest direct evidence of complementary spatial information. It describes the land-surface field, not dengue: §6 shows that this sub-grid structure does not add skill for the risk surface once population and terrain are controlled.

### Experiment G: native S1 distribution at the 1/24° risk support

Added at the author's request after the main analysis, so it is post hoc. 1/24° (about 4.6 km) is the finest level at which risk exists. Each risk pixel holds a median of 20 native S1 pixels, summarised by mean, SD, q90, fractions ≥ 0.30 and ≥ 0.40 m³/m³, and seasonal amplitude. Masked pixels (risk = 0) are excluded, leaving 743,394 pixels. Tables: `expG_scale_curve.csv`, `expG_within_parent.csv`, `expG_gam.csv`.

**Scale curve** (every third pixel, n = 82,646). The S1 mean has the same association at every scale: ρ −0.163 at 1/24°, −0.164 at 0.1°, −0.162 at 0.25°, −0.161 at 0.5° and −0.163 at 1°. Paired CIs against the native mean include zero. Distribution features differ in level, for example SD ρ 0.222 (0.092, 0.316) and fraction ≥ 0.30 ρ −0.243 (−0.456, 0.018), but neither is distinguishable from the mean in the paired test.

**Blocked-CV GAMs (Fig. S1)** (every sixth pixel, n = 20,668). ΔR² with 95% CI across 10 folds:

| Added to base | ERA5-Land (R² 0.112) | + population (R² 0.490) | + population, terrain (R² 0.580) |
|---|---:|---:|---:|
| S1 1° mean | +0.126 (0.058, 0.194) | +0.058 (0.016, 0.101) | +0.003 (−0.007, 0.013) |
| S1 0.1° mean | +0.103 (0.044, 0.163) | +0.045 (0.008, 0.081) | +0.002 (−0.006, 0.009) |
| S1 1/24° mean | +0.098 (0.039, 0.157) | +0.041 (0.007, 0.074) | +0.002 (−0.004, 0.009) |
| S1 1/24° mean + distribution | +0.127 (0.069, 0.184) | +0.033 (0.001, 0.065) | +0.004 (−0.006, 0.013) |
| 1/24° mean beyond 0.1° mean | +0.002 (0.000, 0.003) | +0.000 (−0.000, 0.001) | +0.000 (−0.000, 0.001) |
| Distribution beyond 1/24° mean | +0.029 (0.019, 0.038) | −0.008 (−0.015, 0.001) | +0.001 (−0.008, 0.011) |

- **Finer is not better for the mean.** The 1° mean matches or exceeds the 1/24° mean in every column. Its contribution is regional, not fine-scale, and 1/24° adds at most +0.002 beyond 0.1°.
- **Distribution features carry real signal over ERA5-Land alone** (+0.029, 10/10 folds), but population removes it.
- **The S1 mean survives population but not terrain.** This differs from the distribution result, and it is consistent with S1 acting partly as a regional proxy that terrain also captures.

**Within coarser parent cells.** Rank anomaly correlation with risk, within 0.1° / 0.25° parents (partial ρ controls for elevation, slope and population):

| Feature | Anomaly ρ | Partial ρ, 0.1° parent (95% CI) | Partial ρ, 0.25° parent (95% CI) |
|---|---:|---:|---:|
| Mean | −0.026 / −0.037 | −0.010 (−0.017, −0.001) | −0.019 (−0.030, −0.007) |
| SD | 0.050 / 0.076 | 0.025 (0.011, 0.039) | 0.040 (0.020, 0.059) |
| q90 | 0.000 / 0.001 | 0.002 (−0.005, 0.010) | 0.001 (−0.007, 0.010) |
| Fraction ≥ 0.30 | −0.031 / −0.052 | −0.019 (−0.027, −0.010) | −0.035 (−0.047, −0.022) |
| Fraction ≥ 0.40 | −0.026 / −0.039 | −0.013 (−0.022, 0.000) | −0.020 (−0.033, −0.000) |
| Amplitude | 0.044 / 0.058 | 0.008 (−0.003, 0.018) | 0.014 (−0.004, 0.029) |

SD and fraction ≥ 0.30 are the most informative features, and their partial correlations are consistently non-zero. They remain very small, explaining at most about 0.2% of within-parent rank variance. Using the parent to remove regional structure leaves little signal even with the full distribution.

## 6. Experiment C: incremental information, with robustness

**Headline models** (`expC_gam_summary.csv`).

| Model | R² (fold mean) | Pooled R² | ΔR² vs M1 (95% CI) | ΔRMSE vs M1 (95% CI) | Folds better |
|---|---:|---:|---:|---:|---:|
| M1 ERA5-Land | 0.351 | 0.407 | | | |
| M2a + S1 0.1° mean only | 0.338 | 0.402 | −0.013 (−0.071, 0.046) | +0.0001 (−0.005, 0.005) | 7 |
| M2 + S1 coarse | 0.388 | 0.447 | +0.037 (−0.002, 0.075) | −0.006 (−0.010, −0.002) | 9 |
| M3 + S1 native | 0.398 | 0.459 | +0.047 (−0.014, 0.109) | −0.009 (−0.015, −0.002) | 9 |
| M4 S1 alone | 0.023 | 0.035 | −0.328 (−0.518, −0.138) | +0.047 (0.017, 0.076) | 1 |

M3 against M2 is +0.011 (−0.023, 0.044), so there is **no detectable gain from native over 0.1° features**. The S1 mean adds nothing (M2a), and the gain comes from amplitude and SD features. Fold 1 is poor for every model (M1 R² −0.58), which is why the fold-mean CIs are wide.

**Negative control.** The observed gain (+0.047) exceeds all 20 block-shuffled replicates (null mean −0.033, maximum +0.018). The empirical p of 0.048 is the smallest possible with 20 replicates. So S1 features contain real spatial signal. The controls below address what that signal is.

**Attribution (Fig. 4a; `expR_attribution.csv`).** Gain from adding native S1 to ERA5-Land plus:

| Control | Base R² | ΔR² (95% CI) | Folds better |
|---|---:|---:|---:|
| None | 0.351 | +0.047 (−0.014, 0.108) | 9 |
| Population | 0.468 | +0.017 (−0.003, 0.037) | 8 |
| Terrain | 0.493 | +0.010 (−0.093, 0.114) | 8 |
| Zone area | 0.615 | −0.002 (−0.012, 0.007) | 5 |
| Population + terrain | 0.645 | −0.015 (−0.049, 0.019) | 5 |
| Population + terrain + area | 0.705 | −0.019 (−0.054, 0.016) | 3 |

Zone area alone lifts M1 to R² 0.615 and absorbs the gain, because within-zone variability grows with zone size (ρ(`s1c_sd`, log area) = 0.525). Area is not a physical predictor, so **Admin2 skill is partly a property of how units are drawn**. Small units also mark dense settlement, so area is not purely an artefact.

**Fixed-area cells, where zone size cannot act (Fig. 4b; n = 14,453; `expR_cell_static_control.csv`).**

| Base | + S1 coarse | Heterogeneity beyond coarse |
|---|---:|---:|
| ERA5-Land (R² 0.118) | +0.100 (−0.020, 0.219) | **+0.057 (0.014, 0.101)** |
| + population (R² 0.504) | +0.034 (−0.024, 0.091) | +0.006 (−0.011, 0.022) |
| + population + terrain (R² 0.607) | −0.005 (−0.016, 0.006) | +0.008 (−0.006, 0.021) |

**Other sensitivities, adding native S1, without and with population + terrain.**

| Scenario | No static controls | With population + terrain |
|---|---:|---:|
| Excluding Brazil (n = 2,079) | +0.062 (−0.012, 0.136) | −0.013 (−0.026, 0.001) |
| Brazil only (n = 5,200) | −0.052 (−0.256, 0.153) | −0.024 (−0.076, 0.028) |
| Cap fraction ≤ 0.05 (n = 6,062) | +0.047 (0.007, 0.087) | −0.043 (−0.127, 0.041) |
| 3° folds | +0.049 (0.008, 0.091) | +0.003 (−0.004, 0.009) |
| 8° folds | +0.059 (−0.007, 0.125) | −0.027 (−0.104, 0.050) |
| 5° folds, seed 1 | +0.047 (−0.016, 0.109) | −0.018 (−0.060, 0.023) |
| 5° folds, seed 2 | +0.044 (−0.004, 0.091) | −0.021 (−0.066, 0.023) |
| Without post-S1B-loss data (2016–2021) | +0.069 (0.035, 0.104), 10/10 folds | −0.011 (−0.037, 0.015) |

The uncontrolled gain is consistent at about +0.05. No controlled estimate has a CI above zero.

**Leave-one-country-out: the one residual positive signal.** Adding native S1 improves R² in 9/9 held-out countries without static controls (+0.012 to +0.356) and in 7/9 with them (Brazil +0.059, Ecuador +0.076, Bolivia +0.019, Peru +0.015, Colombia +0.014, Panama +0.007, Paraguay +0.002; Argentina −0.022, Venezuela −0.021). There are no CIs here, and the fold CV above does not corroborate it, so at most it hints that S1 helps slightly with transfer between countries. Country names other than Brazil, Colombia, Argentina and Peru are inferred from centroids.

**What S1 heterogeneity appears to capture.** `s1n_sd` correlates with S1 valid fraction (ρ −0.46), zone area (0.36), elevation (−0.28), population (−0.25) and precipitation (0.29). Valid fraction encodes the urban and water mask, so part of the signal may be mask geometry instead of soil moisture.

### Experiment H: within-country models

Added at the author's request after the main analysis, so it is post hoc. It asks whether S1 adds information inside a country, as opposed to separating countries or large regions. Tables: `expH_eligibility.csv`, `expH_country.csv`, `expH_summary.csv`, `expH_fixed_effects.csv`; Fig. S2.

**Design.** Every country uses the same setup: 3° blocks, 5 folds, a 1° buffer, 5-knot splines, and a compact feature set (`t2m`, `tp`, RH, `swvl1`, with population and terrain as controls). A country qualifies with at least 200 units, 5 occupied blocks, and at least 100 training and 20 test units in every fold. These rules use sample geometry only and were fixed before any within-country outcome was seen, although the leave-one-country-out results were already known. Summaries are DerSimonian-Laird random-effects means with Hartung-Knapp CIs. FDR is Benjamini-Hochberg.

**Sample.** Four countries qualify at Admin2: Brazil (5,200), Colombia (739), Argentina (410) and Venezuela (250). Paraguay fails on training size (minimum 25). Eight qualify at 1/24° (every sixth pixel): those four plus Peru, Bolivia, Paraguay and Chile. With four countries, the Admin2 summaries have very wide CIs and should carry little weight.

**Random-effects summary across countries.** ΔR² with 95% CI:

| Added | Support (k) | ERA5-Land | + population | + population, terrain |
|---|---|---:|---:|---:|
| S1 native mean | Admin2 (4) | +0.048 (−0.162, 0.258) | +0.003 (−0.004, 0.010) | +0.003 (−0.006, 0.013) |
| S1 native mean | 1/24° (8) | +0.019 (0.001, 0.038) | +0.004 (−0.004, 0.011) | +0.002 (−0.005, 0.009) |
| Distribution, given native mean | Admin2 (4) | +0.055 (−0.099, 0.208) | −0.011 (−0.019, −0.003) | −0.009 (−0.030, 0.012) |
| Distribution, given native mean | 1/24° (8) | +0.020 (−0.006, 0.045) | −0.002 (−0.007, 0.003) | −0.001 (−0.003, 0.002) |

Excluding Brazil, the 1/24° S1 mean gain over ERA5-Land is +0.012 (−0.006, 0.030), positive in 6 of 7 countries.

**Per-country results.**

- Of 216 per-country tests, 5 have q < 0.05 across countries. Four are gains, and all four are over ERA5-Land alone: Argentina (Admin2 1° mean, +0.098), Colombia (Admin2 distribution, +0.181), and Brazil (1/24° mean, +0.037; mean plus distribution, +0.053). The fifth is a small loss in Paraguay (1/24°, 0.1° mean with all controls, −0.008). That loss is the only result that survives FDR across all tests on its support, and with five folds it should not be over-read.
- **No country shows an FDR-significant gain from S1 once population is included.** The closest is Peru (1/24° mean with all controls, +0.014, 95% CI 0.007, 0.022, 5/5 folds, q = 0.054), which does not meet the threshold.
- Large ERA5-only gains in some countries come from poor baselines. Colombia's +0.370 at Admin2 starts from R² −0.61, and its CI runs from −0.167 to 0.907. Bolivia's baseline R² is negative under every control set (−0.66 to −0.42), so its gains (+0.116 with all controls, CI −0.132, 0.364) are not interpretable.

**Pooled model with and without country fixed effects.** Countries with at least 30 units (Admin2 n = 7,187; 1/24° n = 20,658), 5° blocks, 10 folds. The fixed-effects model centres features and logit(risk) on country means and scores only within-country variance:

| Added | Support | Model | ERA5-Land | + population | + population, terrain |
|---|---|---|---:|---:|---:|
| S1 native mean | 1/24° | Pooled | +0.098 (0.039, 0.158) | +0.041 (0.007, 0.074) | +0.002 (−0.004, 0.009) |
| S1 native mean | 1/24° | Fixed effects | +0.027 (−0.016, 0.070) | +0.002 (−0.002, 0.006) | +0.001 (−0.002, 0.004) |
| S1 native mean | Admin2 | Pooled | −0.013 (−0.258, 0.233) | −0.032 (−0.169, 0.105) | −0.012 (−0.049, 0.026) |
| S1 native mean | Admin2 | Fixed effects | +0.051 (−0.035, 0.137) | +0.002 (−0.017, 0.020) | +0.006 (−0.008, 0.019) |
| Distribution, given mean | 1/24° | Fixed effects | +0.081 (−0.014, 0.176) | +0.013 (−0.032, 0.059) | +0.015 (−0.027, 0.057) |
| Distribution, given mean | Admin2 | Fixed effects | −0.026 (−0.135, 0.083) | −0.024 (−0.069, 0.021) | −0.015 (−0.050, 0.021) |

**Interpretation.** At 1/24°, the S1 mean's gain with population (+0.041) falls to +0.002 inside countries, so that gain mainly separates countries rather than ranking places within them. This is consistent with Experiment G's finding that the S1 mean survives population in pooled models. The within-country R² has a smaller denominator, which would tend to enlarge a ΔR², so the fall is not caused by the change of scale. The conclusion of the main analysis is unchanged, and it now holds within countries too. Heterogeneity between countries is high for some ERA5-only tests (I² up to 0.87), so a single pooled gain over ERA5-Land hides real differences.

**Limits.** Risk autocorrelation extends to about 1,100 km, wider than the 3° blocks and wider than many of these countries, so within-country folds are not independent. Fold-based standard errors from five folds are noisy and feed into the summaries. Fixed-effects country means use the full sample, so held-out units contribute to them; this affects nested models equally. No block-shuffled negative control was run per country. The compact feature set differs from M1–M4, so these gains are not directly comparable with Experiment C.

**Feature-set sensitivity at Admin2.** In this experiment the pooled Admin2 gain is negative for the S1 mean, while M3−M1 in the main analysis is +0.047. A one-off check on identical units and folds (not part of the reproduction commands) shows the difference comes mainly from what is added: adding the mean alone gives −0.012 with the full ERA5-Land set and −0.020 with the compact set, while adding all seven native features gives +0.047 and +0.080. These estimates depend heavily on a single fold. With the compact set, the worst fold is −1.08 and the median fold +0.108 for the mean. All four CIs include zero. Admin2 pooled gains are therefore fragile, and their sign should not be interpreted.

## 7. Optional epidemiological validation

> **Status, 2026-11-11: every case-based result in §7 must be re-run.** These results were computed on a case cube that is missing about half of Brazil's cases.
>
> - **What is wrong.** The cube `data/dengue_cases/dengue_admin2_cases_*.nc` was built with `FlexibleRasterizer`, joining OpenDengue to GAUL 2024 polygons on the lower-case name key `country_admin2name`.
>   - OpenDengue names have no accents ("SAO PAULO"). GAUL 2024 names do ("São Paulo").
>   - Every accented name therefore failed to join and was dropped without any error.
>   - The key has no state, so districts with the same name in different states were summed together and painted onto every polygon with that name.
> - **What was lost**, for Admin2 weekly data, 2016–2022:
>
>   | Country | Districts missing | Share of cases missing |
>   |---|---|---|
>   | Brazil | 2,461 of 5,269 | 46% |
>   | Argentina | 110 of 275 | 52% |
>   | Colombia | 130 of 953 | 10% |
>   | Peru | 4 of 104 | 1% |
>
>   The missing districts include São Paulo, Brasília, Goiânia and Cartagena. The list is in `outputs/s1_validation/followups/opendengue_districts_missing_from_cube.csv`.
> - **Consequence.** The results below describe the districts that survived, which are mostly smaller and less urban places. They do not represent the four countries as a whole.
> - **Fix.** The cube is rebuilt by joining on OpenDengue's `FAO_GAUL_code`, painted onto `Admin2_5k_raster.tif`. To re-run §7 and §7.3–7.7 on the rebuilt cube, follow §10.

**Secondary analysis.** The weekly Admin2 cube covers Brazil, Colombia, Peru and Argentina. The reporting audit shaped the design.

**The case cube has two structural properties that users need to know about.**

1. **Pixels hold the unit's weekly total, painted over the polygon, not a per-pixel count.** Summing pixels over a unit overcounts.
2. **Neighbouring values bleed across boundaries.** 1.0–2.1% of finite pixels per year differ from their unit's modal value, and in the 2019 peak week 89% of those were on boundaries, compared with 39% of pixels overall. Up to 44% of unit-weeks contain mixed values. My first version sampled one pixel per unit and summed to 46,002 cases in that week, against 48,082 from the mode. Counts here use the weekly mode, requiring at least 50% finite pixels.

`src/models/training.py` and other loaders read these files. I did not check how they aggregate, so this is worth reviewing.

**NaN means different things in different countries** (`epi_completeness_diagnostics.csv`).

| Country | Units | Median completeness | Reported weeks positive | ρ(completeness, positive weeks) | ρ(completeness, S1) |
|---|---:|---:|---:|---:|---:|
| Brazil | 2,907 | 0.73 | 31% | 0.91 | −0.33 |
| Colombia | 873 | 0.15 | **100%** | **1.00** | 0.41 |
| Peru | 109 | 0.22 | **100%** | **1.00** | 0.51 |
| Argentina | 165 | 0.58 (fixed window) | 7% | 0.18 | 0.04 |

Colombia and Peru record no zeros, so a missing week means "no positive record" and absence cannot be distinguished from non-reporting. A completeness threshold there **selects on the outcome**: the planned ≥ 80% rule left Colombia with 39 units, Peru with 9 and Argentina with none, and every remaining unit was non-zero. That rule is reported but not relied upon. The cube also holds only 2,907 of the 5,501 Brazilian Admin2 units. This is the name-join defect described at the top of §7. 2022 is sparse, with 28% of unit-weeks retained compared with 48–68% in other years.

**Design.** Within-country analysis across completeness thresholds (0.8, 0.5, 0.25, none), bracketed by two estimators: the rate over reported weeks (units with no record are excluded) and a lower bound that reads unreported weeks as zero. The lower bound is a sensitivity bound only, not an observation.

**Results at no completeness threshold (Fig. 5).** Spearman ρ with incidence, rate over reported weeks / lower bound:

| Variable | Brazil | Colombia | Argentina | Peru |
|---|---:|---:|---:|---:|
| Risk surface | 0.12 / 0.18 | −0.03 / 0.37 | 0.31 / 0.30 | 0.39 / 0.49 |
| t2m | 0.09 / 0.25 | −0.02 / 0.51 | 0.31 / 0.27 | 0.65 / 0.72 |
| S1 mean | −0.19 / −0.34 | −0.03 / 0.33 | 0.07 / 0.08 | 0.38 / 0.46 |
| ERA5-Land `swvl1` | −0.13 / −0.28 | 0.00 / −0.14 | 0.07 / 0.08 | 0.08 / 0.16 |
| Precipitation | −0.16 / −0.27 | −0.06 / −0.07 | 0.34 / 0.33 | 0.02 / 0.07 |

- **The risk surface passes as a positive control only partly.** It is positive in all four countries on the lower bound, but Colombia falls to −0.03 on the rate estimator.
- **S1 has no consistent direction.** Its sign follows S1's correlation with completeness in Brazil, Colombia and Peru, which suggests it may reflect a reporting or detection pattern. This cannot be separated from transmission with these data, because completeness and positive weeks are effectively the same thing there.
- **Temperature is the most consistent climate signal,** except for Colombia on the rate estimator.
- **Population is negative** in most strata, but the incidence denominator contributes to this, so it should not be read as an effect.

**Incremental skill** (`epi_sensitivity_skill.csv`; target: within-country incidence percentile). M3 against M1 across all threshold and estimator combinations ranges from −0.047 to +0.035, and **every CI includes zero**. Absolute skill is low (M1 R² mostly below 0.2).

Not reading this as evidence against S1 is important: skill is low for every model, and reporting artefacts are large.

### 7.1 Spatial count model of total cases

**Question.** Does S1 improve a model of total 2016–2022 cases per Admin2 unit when ERA5-Land, population, terrain and surveillance quality are controlled?

**Design** (`scripts/s1_validation/epi_counts.py`, fixed before any count model was fitted).

- **Model.** Negative-binomial (NB2) GLM, cases ~ natural cubic splines (4 df) of each covariate + country fixed effects, with a log person-time offset (LandScan population × exposure weeks). Dispersion is estimated by profile maximum likelihood.
- **Controls.** Three nested sets: ERA5-Land (t2m, tp, RH, `swvl1`); + population and terrain; + the surveillance-quality raster, as a unit mean.
- **Additions.** The S1 native mean alone, or all seven native S1 features.
- **Exposure.** Three definitions, because NaN means different things by country (§7):
  - *country-appropriate*: reported weeks in Brazil and Argentina, the full window in Colombia and Peru
  - *reported weeks* everywhere
  - *full window* everywhere
- **Skill.** Held-out NB log-likelihood per unit, 5° spatial blocks, 8 folds, 1° buffer, fold-paired t CIs. Also per-country Spearman ρ between predicted and observed rate.
- **Association.** Rate ratio per SD of linear `swvl1` and S1 mean terms, with country or Admin1 fixed effects and Admin1-clustered SEs.
- **Sample.** 3,634 units: Brazil 2,645, Colombia 745, Argentina 145, Peru 99.

**Check on the metric.** A first version used a moment estimate of dispersion. In that version every addition lowered held-out likelihood, including population and surveillance, which showed the metric was broken. With profile-ML dispersion, the surveillance control raises held-out log-likelihood under all three exposures (by 0.015 to 0.039 per unit), so the metric now responds to a known-useful covariate.

**Skill** (`epi_counts_spatial_skill.csv`). Δ held-out log-likelihood per unit, with 95% CI and folds improved out of 8:

| Exposure | Control | S1 mean | All S1 features |
|---|---|---|---|
| Country-appropriate | ERA5-Land | −0.045 (−0.133, 0.043), 4/8 | −0.077 (−0.201, 0.048), 2/8 |
| | + population, terrain | −0.067 (−0.186, 0.053), 4/8 | −0.126 (−0.310, 0.058), 2/8 |
| | + surveillance | −0.065 (−0.180, 0.050), 3/8 | −0.107 (−0.250, 0.037), 2/8 |
| Reported weeks | ERA5-Land | −0.037 (−0.102, 0.029), 4/8 | −0.052 (−0.146, 0.041), 3/8 |
| | + population, terrain | −0.059 (−0.151, 0.032), 3/8 | −0.116 (−0.314, 0.083), 3/8 |
| | + surveillance | −0.044 (−0.122, 0.034), 4/8 | −0.085 (−0.215, 0.046), 0/8 |
| Full window | ERA5-Land | −0.019 (−0.080, 0.041), 4/8 | **−0.057 (−0.103, −0.010)**, 2/8 |
| | + population, terrain | −0.032 (−0.092, 0.028), 4/8 | −0.075 (−0.153, 0.002), 1/8 |
| | + surveillance | −0.033 (−0.085, 0.020), 4/8 | −0.074 (−0.152, 0.004), 1/8 |

- **No S1 addition improves held-out likelihood.** Every point estimate is negative. One CI excludes zero, and it shows a loss.
- **Within-country ranking barely changes.** In Brazil, ρ between predicted and observed rate changes by −0.015 to +0.017. Colombia falls in 17 of 18 tests.

**Association** (`epi_counts_spatial_rate_ratios.csv`). In-sample, with all controls including surveillance and Admin1-clustered SEs:

| Exposure | FE | S1 mean, RR per SD | ERA5-Land `swvl1`, RR per SD |
|---|---|---|---|
| Country-appropriate | country | 0.856 (0.743, 0.986) | 1.017 (0.877, 1.179) |
| | Admin1 | 0.862 (0.750, 0.991) | 1.046 (0.870, 1.257) |
| Reported weeks | country | 0.879 (0.759, 1.017) | 1.014 (0.867, 1.186) |
| | Admin1 | 0.901 (0.788, 1.030) | 1.028 (0.859, 1.230) |
| Full window | country | 0.799 (0.674, 0.948) | 1.034 (0.892, 1.197) |
| | Admin1 | 0.824 (0.688, 0.987) | 1.013 (0.862, 1.190) |

**Interpretation.**

- In-sample, units that S1 sees as wetter than ERA5-Land have fewer cases, by about 15% per SD. This holds with surveillance quality and Admin1 fixed effects in most specifications.
- The association does not carry to held-out regions, so it does not amount to predictive information.
- It is conditional on `swvl1` and may reflect where S1 and ERA5-Land disagree, such as dense vegetation, floodplains or retrieval artefacts, rather than soil moisture itself. Land cover is not controlled.
- The 36 rate-ratio rows are strongly dependent variants of one test, so the count of p < 0.05 results should not be read as replication.

### 7.2 Temporal anomaly test

**Question.** Within a unit, do months after S1 is wetter than usual have more cases than usual, beyond what ERA5-Land anomalies explain? This is the only test here that uses S1's temporal information.

**Design.**

- **Anomalies.** Monthly zone means of S1 and ERA5-Land (`swvl1`, tp, t2m, RH) minus each zone's own calendar-month mean, which needs ≥ 4 years per calendar month. Covariates are mean anomalies over lags 1–2 months, scaled per SD.
- **Placebo.** The S1 anomaly over the following 1–2 months. A lagged soil-moisture effect predicts no association with future S1.
- **Model.** Poisson pseudo-maximum likelihood with zone and Admin1 × month fixed effects (so seasonality and state-level outbreaks are absorbed), and Admin1-clustered SEs. The estimator was checked against a dummy-variable GLM.
- **Sample.** Brazil primary uses complete months only (all weeks reported): 129,476 zone-months, 2,618 zones, 26 states. Colombia and Peru treat missing weeks as zero. Argentina uses complete months.

**Results** (`epi_temporal_rate_ratios.csv`). Rate ratio per SD of S1 lag 1–2 anomaly, adjusted for ERA5-Land anomalies:

| Scope | S1 lag | Placebo: future S1 |
|---|---|---|
| Brazil, primary | 1.037 (0.993, 1.083) | 1.063 (0.964, 1.173) |
| Brazil, country × month FE | 0.994 (0.922, 1.072) | **0.901 (0.818, 0.993)** |
| Brazil, 2016–2021 | **1.074 (1.037, 1.112)** | 1.083 (0.975, 1.201) |
| Colombia | 1.020 (0.932, 1.117) | 1.033 (0.989, 1.078) |
| Peru | 1.137 (0.925, 1.396) | 0.989 (0.732, 1.338) |
| Argentina (n = 1,392) | 0.660 (0.434, 1.004) | 1.054 (0.498, 2.231) |
| All four countries | 1.038 (0.998, 1.079) | 1.056 (0.971, 1.148) |

- **S1 alone** is positive in Brazil, 1.051 (1.010, 1.094), but adjusting for ERA5-Land anomalies takes it to 1.037 with a CI including 1.
- **In 2016–2021** the S1 association is significant, but the placebo is about as large. That pattern fits shared anomalies within a season better than a lagged effect.
- **With country × month fixed effects** instead of Admin1 × month, the S1 association disappears and the placebo becomes significantly negative. The results depend on how state-level outbreaks are absorbed.
- **Distributed lags 0–3** in Brazil: no single lag is significant.
- **ERA5-Land `swvl1`** shows no association in Brazil either. Peru's `swvl1` anomaly is positive (1.38, 1.02–1.86), based on 99 units.

**Interpretation.** The temporal test does not show that S1 anomalies carry information about dengue beyond ERA5-Land. The results depend on fixed-effects choice and period, the placebo is as strong as the lag, and the tests are not multiplicity-adjusted. A weak positive association in Brazil cannot be excluded. Monthly anomalies over 2016–2022 cannot separate it from seasonal confounding.

### 7.3 S1 follow-ups: wet end and land cover

All results in this section come from the old cube.

**Question.** Does S1 add held-out skill at the wet end, where S1 and ERA5-Land disagree most, or within land-cover groups?

**Scripts.** All are in `scripts/s1_validation/followups/` and write to `outputs/s1_validation/followups/`.

| Script | Role |
|---|---|
| `landcover_zones.py` | MCD12Q1 2019 land-cover fractions per district; run this first |
| `wet_end.py` | Exploratory curves |
| `wet_groups.py` | Exploratory wet groups |
| `wet_end_prespec.py` | **Pre-specified test** |
| `wet_end_detail.py` | Fold detail |
| `lc_groups.py` | Land-cover groups |

**Pre-specified rule.**
- Primary subgroup: S1 > 0.40. This gives 122 units, 73% of them forest, mostly in the Amazon.
- Secondary subgroup: the top 3% of S1.
- S1 counts as adding skill only if the block-bootstrap 95% CI of Δ held-out log-likelihood per unit excludes zero.
- Model: the §7.1 NB2 spatial count model.

**Results.** Table: `wet_end_prespec.csv`.

| Contrast | All units (n = 3,617) | S1 > 0.40 (n = 122) |
|---|---|---|
| + S1, no land cover | −0.057 (−0.154, 0.018) | +0.078 (−0.105, 0.226) |
| + S1, with land cover | −0.054 (−0.138, 0.012) | +0.059 (−0.108, 0.196) |
| + land cover only | −0.019 (−0.085, 0.032) | +0.039 (−0.015, 0.093) |

- **Wet end.** The pre-specified criterion is not met.
- **In-sample association.** The rate ratio at S1 = 0.43 remains below 1 after controlling for land cover: 0.61 (0.44, 0.86).
- **Land-cover groups.** In `lc_groups_skill.csv`, no group's CI excludes zero, whether the S1 spline is pooled, land cover is added, or S1 gets a group-specific slope.

### 7.4 VIIRS night lights: spatial and annual tests

All results in this section come from the old cube.

**Question.** Do VIIRS VNP46A3 night lights add information about reported dengue beyond static population (LandScan)? The rules were fixed on 2026-11-10, before fitting. They are set out in the docstring of `scripts/s1_validation/viirs_counts.py`.

**Spatial test.** This is the §7.1 model; controls are ERA5-Land, elevation, slope, LandScan `pop_log` and surveillance. Table: `viirs_spatial_skill.csv`. Δ held-out log-likelihood per district, 3,022 districts:

| Contrast | ΔLL (95% CI) | Folds improved |
|---|---|---|
| **Primary: + `viirs_log_mean`** | +0.023 (−0.001, 0.054) | 5/8 |
| All three VIIRS variables | +0.035 (−0.003, 0.079) | 6/8 |
| Travel time in both models | +0.012 (−0.001, 0.026) | 7/8 |
| GPWv4 in place of LandScan | +0.035 (−0.003, 0.088) | 6/8 |
| Positive control: no population covariate | +0.011 (−0.012, 0.032) | 7/8 |

The primary criterion is not met, narrowly. "All three VIIRS variables" uses the LandScan control; only the GPWv4 row swaps population sources.

**Annual test.** District-year Poisson with district and Admin1 × year fixed effects. Rate ratio per +0.1 log radiance (`viirs_temporal_rate_ratios.csv`):

| Scope | Lag t−1 | Lag in lag + lead model | Lead t+1 (placebo) |
|---|---|---|---|
| Brazil | 0.795 (0.632, 1.000) | 0.814 (0.662, 1.002) | 0.866 (0.631, 1.188) |
| All countries | 0.805 (0.647, 1.003) | 0.824 (0.675, 1.005) | 0.872 (0.644, 1.180) |

### 7.5 VIIRS night lights: monthly anomaly test

All results in this section come from the old cube.

**Method.**
- **Exposure:** within-district calendar-month anomalies of log(1 + radiance), using good- or poor-quality pixels (q01) with at least 50% of the district's pixels valid. The covariate is the mean over lags of 1–2 months.
- **Model:** the same as §7.2, with PPML convergence settings `demean_tol=1e-8, demean_iter=50000`.
- **Command:** `viirs_counts.py --only monthly`. Table: `viirs_monthly_rate_ratios.csv`.

**Results.** Rate ratio per SD:

| Scope | Lag | Lag + lead model: lag | Lag + lead model: lead (placebo) |
|---|---|---|---|
| Brazil (124,605 district-months) | 0.918 (0.847, 0.996) | 0.965 (0.914, 1.019) | 0.909 (0.810, 1.020) |
| All countries | 0.919 (0.851, 0.994) | 0.964 (0.913, 1.017) | 0.910 (0.813, 1.019) |

- The lead is as strong as the lag. This is a shared temporal pattern, not a leading signal.
- **Same-sample check** (`followups/monthly_same_sample.py`). The Brazil lag-only model refitted on the placebo sample gives 0.919 (0.839, 1.006). The attenuation therefore comes from adding the lead, not from the smaller sample.
- **Good-quality-only models (q0)** were not estimable.

**Prior hypothesis, not supported.** The hypothesis was that monthly night-light anomalies would act as a proxy for short-term human activity and precede *increases* in cases. The sign is negative and the lights do not lead cases.

### 7.5.1 Follow-ups to the monthly test: district brightness and future weather

New cube (rebuilt 2026-11-11), Brazil scope, q01 anomalies, the §7.5 model (district and Admin1 × month fixed effects, Admin1-clustered errors, ERA5-Land anomaly lags as controls). Both analyses are exploratory: they were specified after the §7.5 results, but before their own models were fitted. Rate ratios are per pooled SD of the night-light anomaly.

**Question 1. Is the association concentrated in dim districts?** In dim districts, daily VNP46A2 still carries lunar artefact after NASA's correction, together with zero-flooring (carnival worktree, Phase 0). An artefact explanation predicts an association in dim districts; a human-activity explanation predicts it in bright ones.
- **Script:** `followups/monthly_brightness_deciles.py`.
- **Tables:** `followups/monthly_brightness_deciles*.csv`.
- **Brightness decile:** the decile of the static `viirs_log_mean` among the Brazilian districts in the sample.
- **Models:**
  - lag × decile interactions, 231,739 district-months, 4,960 districts;
  - a linear brightness trend;
  - lag and lead × decile, 208,600 district-months.

| Decile | Lag only | Lag in lag + lead model | Lead in lag + lead model |
|---|---|---|---|
| 1 (dimmest) | 1.133 (0.761, 1.686) | 1.164 (0.667, 2.032) | 0.901 (0.590, 1.377) |
| 2–9 | 0.960 to 1.140, none significant | 0.922 to 1.165, none significant | 0.959 to 1.558; deciles 2 (1.558, p = 0.02) and 7 (1.173, p = 0.002) significant and positive |
| **10 (brightest)** | **0.909 (0.841, 0.982)**, p = 0.016 | 0.988 (0.918, 1.064) | **0.877 (0.807, 0.954)**, p = 0.002 |

- **The negative association sits entirely in the brightest decile.**
  - Trend model: the rate ratio in the brightest decile is 0.758 (0.670, 0.859) times that in the dimmest.
  - This argues against a lunar or zero-flooring artefact, which would act in dim districts.
- **The pooled §7.5 estimate is effectively the bright-district result.** The brightest decile averages 70 cases per district-month against 4–22 elsewhere, and a Poisson model weights by counts.
- **Power is low in dim districts.** Their monthly anomaly barely varies (SD 0.011 in decile 1 against 0.079 in decile 10). The 0.5 nW/cm²/sr floor of VNP46A3, described below, contributes to this. Nulls there are weak evidence.
- **In the brightest decile the lead replaces the lag.** That is the §7.5 pattern of a shared temporal signal, not a leading one.
- The two significant positive leads in deciles 2 and 7 come from 20 unadjusted tests and run opposite to decile 10; they are not interpreted.

**Question 2. Does the lead reflect persistent weather that ERA5 already measures?** Weather anomalies persist across months, so night lights dimmed by cloud, haze or humidity in wet months could "predict" past cases.
- **Script:** `followups/monthly_lead_controls.py`.
- **Tables:** `followups/monthly_lead_controls_*.csv`.
- **Shared sample:** all four models use the same 208,247 district-months (4,898 districts, 490 in the brightest decile).
- **Night-light terms:** split into the brightest decile and the other nine.
- **Pre-set reading:** attenuation = 1 − log RR(lead, adjusted) / log RR(lead, reference). An attenuation of 50% or more would mean the lead mostly carries weather information already in ERA5.
- Future covariates are a diagnostic only, never a predictive model.

| Model | Brightest-decile lead | Attenuation |
|---|---|---|
| P0: ERA5 lags + night-light lag and lead | 0.875 (0.805, 0.952) | — |
| A1: P0 + ERA5 in month *t* and leads 1–2 | 0.882 (0.814, 0.955) | 6% |
| A2: A1 + overpass cloud (`tcc`, `hcc`) at lags, *t* and leads | 0.879 (0.811, 0.954) | 3% |

- **Attenuation is below 50%, and the lead still excludes 1.** By the pre-set reading, bright-district night lights carry something that monthly ERA5 weather and cloud do not.
- **ERA5 placebo (E1: ERA5 lags + ERA5 leads, no night lights).**
  - Future relative humidity is as strongly associated with current cases as past humidity: lead 1.267 (1.027, 1.563) against lag 1.220 (1.041, 1.430).
  - Future temperature is not: lead 0.936 (0.721, 1.216) against lag 1.255 (1.097, 1.435).
  - So the design can separate timing for some variables, and the night-light lead behaves like a persistent variable.
- In A2, future cloud is itself associated with cases (`tcc` lead 1.228, `hcc` lead 0.819), yet adjusting for it leaves the night-light lead unchanged.

**Black Marble user guide (v1.3, September 2022), checked 2026-11-19.**
- **How VNP46A3 is built:** it is the mean of daily lunar- and atmosphere-corrected VNP46A2 radiances, after removing outliers outside 1.5 × IQR. Composite values below 0.5 nW/cm²/sr are set to 0. The guide states no moon-phase restriction.
- **VNP46A3 quality flags count observations; they do not describe cloud:**
  - 0 = more than 3 observations;
  - 1 = 3 or fewer;
  - 2 = gap-filled from historical data;
  - 255 = fill.
  - The q01 variant therefore means "the month has real observations"; flag 1 marks months with few clear nights.
- **VNP46A2 `Mandatory_Quality_Flag`:**
  - 0 and 1 = high quality (persistent and ephemeral lights);
  - 2 = poor ("outlier, potential cloud contamination or other issues");
  - 255 = fill.
  - The Collection 2 files also contain the value 5, which this guide does not list. The Collection 2 guide could not be retrieved.

**Interpretation.**
- The monthly association is confined to the brightest districts and is driven by future rather than past night lights. Monthly ERA5 weather and cloud do not explain it, and residual moonlight is unlikely.
- It does not support night lights as an early indicator of dengue, and no causal reading is implied.
- **Untested candidates:**
  - COVID-19 lockdowns dimming large cities from late March 2020, just after the early-2020 dengue peak. A refit without 2020, or without 2020–21, would test this.
  - Night-time atmospheric conditions that monthly ERA5 cannot resolve.
  - Outbreak timing in large cities that Admin1 × month fixed effects do not absorb.
- One fit per model; tests are not multiplicity-adjusted.

### 7.6 VIIRS observation-quality artefacts

Old cube. Script: `scripts/s1_validation/viirs_quality.py`.

**Question.** Are the monthly VIIRS anomalies, and their association with dengue, driven by cloud or by quality artefacts in the wet season?

**Inputs.**
- **VIIRS quality flags.** The VNP46A3 quality flags are 0 (good), 1 (poor) and 2 (gap-filled); 254 is fill. Per the Black Marble user guide (checked later, see §7.5.1), 0 and 1 count observations (more than 3, or 3 or fewer) and 2 is gap-filled from historical data. They do not describe cloud directly.
- **Cloud proxy: ERA5 single-level cloud cover.** Monthly averages by hour of day, UTC 03–08, interpolated to the VIIRS overpass at 01:30 local solar time. Downloaded by `scripts/s1_validation/era5_cloud.py` to `data/ERA5/cloud_latin_america/`.
- **Missing weeks**, two rules for Colombia and Peru:
  - `missing_as_zero`;
  - `pseudo_negative`: complete months, plus months flagged by `scripts/build_country_pseudo_negatives.py`.
  - Brazil uses complete months only.

**Diagnostics** (`--only diagnostics`; tables `viirs_quality_*.csv`).
- **Quality is strongly seasonal.**
  - Brazil: 8% good-quality pixels in January against 66% in July.
  - Colombia: 33–59% gap-filled in April–November.
  - Peru: 27–51% gap-filled in December–March.
- **Within-district correlations.**
  - VIIRS anomaly with total-cloud anomaly: 0.02–0.04.
  - VIIRS anomaly with gap-filled-share anomaly: +0.12 to +0.19.
- **Variance left after fixed effects.** District fixed effects leave about 97% of the anomaly's variance; adding Admin1 × month leaves 57%.

**Adjusted models** (`--only models`, 94 fits, checkpointed in `cache/viirs_quality_fits/`; tables `viirs_quality_adjusted_*.csv`). Partial results at 92 of 94 fits, pooled scope with missing weeks counted as zero, rate ratio per SD:

| Night-light version | Unadjusted | + cloud and quality |
|---|---|---|
| q01, ≥50% coverage, lag | 0.919 (0.850, 0.994) | 0.917 (0.849, 0.990) |
| q01, ≥25% coverage, lag | 0.929 (0.859, 1.004) | 0.927 (0.859, 1.001) |
| q01, ≥75% coverage, lag | 0.898 (0.822, 0.981) | 0.899 (0.821, 0.985) |
| q012 (gap-filled included), ≥50% coverage, lag | 0.938 (0.867, 1.014) | 0.939 (0.867, 1.016) |

- Adjustment leaves the association unchanged.
- Stricter coverage makes the association slightly stronger, the opposite of a missing-data artefact.
- The pooled pseudo-negative scope gives 0.916 adjusted.
- Individual quality-share coefficients are not identified, because the shares sum to about 1. Read only their joint effect on the VIIRS term.

### 7.7 Exploratory: carnival in monthly VIIRS

This was a post-hoc check: is Brazil's carnival visible in monthly VNP46A3? Script: `followups/carnival_step0.py`; outputs `carnival_step0_*.csv`.

**Method.**
- The carnival bump is the February (or March) anomaly minus the mean of the January and April anomalies.
- Comparisons:
  - years with a February carnival (2015, 2016, 2018, 2020, 2023) against 2021, when carnival was cancelled;
  - 2019, when carnival was in March, against years with a February carnival.

**Results.**
- **All districts:** no bump. Median difference +0.003; 54% of districts positive.
- **Brightest decile, February-carnival years against 2021:** +0.020, but this comparison is confounded by COVID.
- **Brightest decile, the 2019 March-carnival test:** fails, at −0.002.
- **Carnival cities** (Salvador, Rio de Janeiro, Recife, Olinda, Belo Horizonte, Fortaleza, São Paulo):
  - Year-to-year swings of about ±0.1 dominate.
  - Several of the largest February bumps fall in years without carnival. São Paulo's largest February bump is in 2019 (+0.10); its most negative is in 2020 (−0.15).

**Conclusion.** Carnival is not detectable in monthly composites. Testing it would need daily VNP46A2. The São Paulo district (zone 11543) has VIIRS data but no cases in the old cube; that observation is how the cube defect was found.

## 8. Limitations

1. The target is a modelled surface with no soil moisture input and shared population and temperature signal, so the test is structurally unfavourable to S1.
2. The risk-surface analyses are climatological. The temporal case test (§7.2) is the only test of S1's temporal information, and it is limited by four countries, 26 Brazilian state clusters and reporting artefacts.
3. Admin2 means and the 1/24° raster limit what a 1 km product can show.
4. Controlling for population removes signal that S1 might legitimately share with human land use. The result says S1 is not additive, not that its signal is spurious.
5. Spatial blocks are limited (25 bootstrap blocks), and Brazil is 71% of the sample.
6. Post-hoc robustness analysis, and multiple comparisons in Experiment R are not corrected.
7. No land-cover or NDVI control. The shared NDVI pathway is unquantified.
8. Urban exclusion in S1 removes high-risk landscapes.
9. Saturated floodplain retrievals may not be soil moisture.
10. S1-DPA parameters are calibrated to 9 km SMAP, which may limit independent information below 9 km. I did not test this directly. Thin linear features at swath overlaps are also visible in the S1 mean.
11. ERA5-Land values are 00 UTC snapshots, which bias temperature and humidity with longitude.

**The most useful next step** would be a temporal test on a longer, more consistently reported case series, or with weekly rather than monthly anomalies, because the monthly test in §7.2 cannot separate a lagged effect from shared seasonal anomalies.

## 9. Draft text for the Technical Validation section

> We assessed whether Sentinel-1 soil moisture (S1) provides spatial information complementary to ERA5-Land, using a published dengue environmental risk surface (Lim et al., 2025) as a reference. This surface is model-derived, does not use soil moisture as a covariate, and shares signal with our predictors through temperature, precipitation, population and NDVI; the analysis therefore evaluates consistency with a modelled surface and does not constitute independent epidemiological validation.
>
> S1 and ERA5-Land `swvl1` were moderately correlated at Admin2 level (Spearman ρ = 0.67), and S1 resolved floodplain structure and sub-grid variability not represented in ERA5-Land. The association of S1 with risk was weak and not significant after accounting for spatial autocorrelation (ρ = −0.22; effective n = 44; FDR-adjusted p = 0.71), was not distinguishable from that of `swvl1` (difference in |ρ| 0.16; 95% CI −0.10 to 0.23), and changed sign outside Brazil. Aggregating S1 from native resolution to 1° did not alter the association.
>
> In geographically blocked cross-validation, S1 features improved prediction of the risk surface over ERA5-Land alone (Admin2 ΔRMSE −0.009, 95% CI −0.015 to −0.002; 0.1° cells, heterogeneity features ΔR² 0.057, 95% CI 0.014 to 0.101). These gains did not persist after adding population and terrain (Admin2 ΔR² −0.015, 95% CI −0.049 to 0.019; 0.1° cells ΔR² 0.008, 95% CI −0.006 to 0.021). We found no detectable gain in predicting observed Admin2 dengue incidence, for which reporting patterns differed substantially between countries. In negative-binomial models of total cases controlling for ERA5-Land, population, terrain and surveillance quality, S1 did not improve held-out likelihood in spatially blocked cross-validation; in a within-unit analysis of monthly anomalies, lagged S1 anomalies were not robustly associated with case anomalies beyond ERA5-Land anomalies, and a placebo using future S1 anomalies was of similar magnitude.
>
> These results support the use of S1 as a complementary description of land-surface moisture, but do not establish that it adds information about dengue risk beyond ERA5-Land, population and terrain. Because the reference surface contains no soil moisture information and the available case series is short and unevenly reported, they also do not exclude a role for S1 in epidemiological analyses with better outcome data.

## 10. Reproduction

```bash
python scripts/s1_validation/s1_climatology.py            # about 90 min on a loaded machine
python scripts/s1_validation/features.py --years_tag all
python scripts/s1_validation/features.py --years_tag pre_s1b
python scripts/s1_validation/features.py --granular --years_tag all
python scripts/s1_validation/experiments.py               # A, B, C, R, G, H
python scripts/s1_validation/experiments.py --years_tag pre_s1b --only A C
python scripts/s1_validation/epi_validation.py
python scripts/s1_validation/epi_counts.py              # spatial count model and temporal anomaly test
python scripts/s1_validation/aggregation.py             # Fig. 6 data; streams the S1 accumulators
python scripts/s1_validation/figures.py
```

Seeds are fixed in `config.py`. Note that `epi_validation.py` reuses `cache/epi_zone_weeks.parquet` if it exists, and `epi_counts.py` reuses `cache/epi_zone_static.parquet` and `cache/epi_zone_months.parquet`.

### 10.1 Re-running the case-based experiments after the cube rebuild

`epi_validation.py` is the only validation script that reads the case cube. Everything below it inherits the cube's district list, so delete the cube-dependent caches first. The risk-surface experiments (A, B, C, G, H, R) and the VIIRS, ERA5 and cloud zone tables do not depend on the cube and can be kept.

**Rebuilding the cube** (done 2026-11-11; the old cube has been deleted). The new cube uses the same grid, so any of its files can serve as the grid reference:

```bash
PYTHONPATH=src python scripts/build_dengue_case_cube.py \
    --grid_reference data/dengue_cases/dengue_admin2_cases_Brazil_Peru_Colombia_Argentina_2019.nc \
    --output_dir data/dengue_cases_staging
mv data/dengue_cases data/dengue_cases_old && mv data/dengue_cases_staging data/dengue_cases
PYTHONPATH=src python src/data/prepare_argentina_dengue.py   # Argentina from national data; run after the build
```

**Argentina overlay** (`src/data/prepare_argentina_dengue.py`, rewritten 2026-11-11). It replaces every Argentinian cell (GAUL Admin0 code 12) with the national weekly department data, painted by GAUL code like the rest of the cube. It must run on the files the build just wrote; re-running it on its own output is safe.
- **Painting by code.** Each INDEC department is mapped to one GAUL Admin2 code:
  - first by name within its province (GAUL names from OpenDengue), with a cell of that code within about 10 km. This fixes six small urban departments, Avellaneda, Vicente López, Tres de Febrero and three in San Juan, which had fallen onto a neighbour's code;
  - otherwise by the code covering most of its cells;
  - weekly cases are then summed per code.
  The earlier version painted INDEC polygons. Where INDEC and GAUL borders disagree by about one cell, CABA's values landed on the Avellaneda, Lanús and Lomas de Zamora codes, and every cell of a district no longer carried the same value. Now all cells of a code carry one value in every week, CABA appears only on GAUL code 4378, and nothing is written outside GAUL's Argentina.
- **Several departments per code.** GAUL 2015 keeps some older units, so several departments can feed one code. Examples: Morón includes Hurlingham and Ituzaingó; Río Grande includes Tolhuin; Chascomús includes Lezama. The crosswalk is in `data/dengue_cases/argentina_indec_to_gaul_crosswalk.csv`.
- **Rows corrected.**
  - 17 rows (100 cases) whose department name belongs to another department of the same province are moved to it, for example Orán 2021 filed under Anta.
  - Rows naming a department of another province are kept under their code.
  - Rows sharing a department-week key are summed. Previously the last one overwrote the others.
- **Weeks.** Epidemiological week *w* starts on the Sunday *d* of the Sunday-to-Saturday week that contains 4 January, plus 7(*w* − 1) days. It is labelled *d* − 6, as for OpenDengue, and written to the file of the label's year, so week 1 usually sits in the previous year's file. Before, the script matched each cube label to the ISO week of the label date, which places national week *w* about one week away from OpenDengue's week *w*.
  - Check against OpenDengue Argentina (MOH-ARG, 2019–2021): all 2,780 OpenDengue district-weeks have a cube value, and 90% are exactly equal. Shifting OpenDengue by one week drops this to 10%.
  - The 2025 file now uses the same labels.
- **Zeros and gaps.**
  - In a week with any national record, codes with a mapped department but no record are set to 0, because the file lists only weeks with cases.
  - Weeks with no record at all stay NaN.
  - Four of the 505 GAUL codes in Argentina have no department mapped to them and stay NaN.
- **Checks:** `argentina_overlay_check.csv` (national against cube totals per file) and `scripts/s1_validation/followups/argentina_overlay_verify.py`.

`build_dengue_case_cube.py` uses `ZoneCodeRasterizer` (`src/utils/analysis.py`) and joins on `FAO_GAUL_code` against `Admin2_5k_raster.tif`.
- **Reused from the old cube:** the grid, variable names, file names and week labels. A week starting on Sunday *d* is labelled Monday *d* − 6, as before.
- **Coverage:** the cube now holds 99.9% of OpenDengue weekly Admin2 cases in each country (`data/dengue_cases/case_cube_check.csv`).
- **Codes left out:** six codes cover no 5 km cell, for example São Caetano do Sul and San Andrés. They are listed in `case_cube_unmatched_codes.csv`.

**Then delete the caches and re-run:**

```bash
cd outputs/s1_validation
rm cache/epi_zone_weeks.parquet cache/epi_zone_static.parquet cache/epi_zone_months.parquet
rm -rf cache/viirs_quality_fits   # old-cube fits are kept in cache/viirs_quality_fits_oldcube
rm followups/count_sample.parquet
cd ../..

# Core case tests (§7, §7.1, §7.2); epi_counts.py rebuilds the S1 and ERA5-Land zone-months
python scripts/s1_validation/epi_validation.py
python scripts/s1_validation/epi_counts.py

# Pseudo-negatives for Colombia and Peru, used by §7.6
python scripts/build_country_pseudo_negatives.py --country COLOMBIA --output_dir outputs/colombia_pseudo_negatives
python scripts/build_country_pseudo_negatives.py --country PERU --output_dir outputs/peru_pseudo_negatives

# S1 follow-ups (§7.3)
python scripts/s1_validation/followups/landcover_zones.py
python scripts/s1_validation/followups/wet_end_prespec.py
python scripts/s1_validation/followups/lc_groups.py

# VIIRS (§7.4, §7.5, §7.6). Monthly fits are slow; run them detached with nohup
python scripts/s1_validation/viirs_counts.py --only features spatial temporal monthly
python scripts/s1_validation/followups/monthly_same_sample.py
# §7.5.1 (each lead model takes 1-4 h; --models runs a subset, one process per model in parallel)
python scripts/s1_validation/followups/monthly_brightness_deciles.py [--models M1 M2 M3]
python scripts/s1_validation/followups/monthly_lead_controls.py --models P0 E1 A1 A2
python scripts/s1_validation/viirs_quality.py --only diagnostics
nohup python scripts/s1_validation/viirs_quality.py --only models --workers 6 \
    > outputs/s1_validation/viirs_quality_models.log 2>&1 &

# Figures and the carnival check (§7.7)
python scripts/s1_validation/followups/viirs_figure.py
python scripts/s1_validation/followups/carnival_step0.py
```

**Checks after the rebuild.**
- `epi_within_zone_audit.csv` should show a similar mixed-pixel share.
- Brazil should now have about 5,000 or more districts, not 2,907.
- São Paulo (11543) should appear in `cache/epi_zone_static.parquet`.
- Update the district counts in §7 and every table in §7–7.7.

**Pseudo-negatives.** `build_country_pseudo_negatives.py` reads the cube's `FAO_GAUL_code` layer for its crosswalk, so re-run it after the rebuild.

**Scripts in `followups/`** were exploratory and copied in from a scratch directory. They use absolute repository paths, and some have no command-line interface. Run them from the repository root.

| Figure | Content |
|---|---|
| `fig1_maps` | Risk, S1, ERA5-Land `swvl1`, S1 within-cell SD |
| `fig2_association` | Experiment A, overall and by region |
| `fig3_resolution` | Native minus aggregated ρ |
| `fig4_incremental` | ΔR² by control set, Admin2 and fixed cells |
| `fig5_epidemiology` | Within-country associations with incidence |
| `fig6_aggregation` | Native S1 vs S1 on the ERA5-Land grid in three rule-chosen windows; within-cell variance share by grid size |
| `figS1_granular` | Experiment G: ΔR² by S1 feature set and control set at the 1/24° risk support |
| `figS2_country` | Experiment H: per-country ΔR² and random-effects means; intervals are cut at the axis limits |

## Sources

- [Lim et al. 2025 (PDF)](https://lshtm-eprints-repo-prod.lshtm-eprints.cdl.cosector.com/4675848/1/Lim-etal-2025-The-overlapping-global-distribution-of-dengue-chikungunya-Zika-and-yellow-fever.pdf)
- [Zenodo record](https://zenodo.org/records/15223772)
- [Arbo_riskmaps_public](https://github.com/ahyoung-lim/Arbo_riskmaps_public)
- [PANGAEA S1-DPA](https://doi.pangaea.de/10.1594/PANGAEA.968754)
- [Fan et al. 2025 (PDF)](https://opus.bibliothek.uni-augsburg.de/opus4/files/118061/1-s2.0-S0034425724006059-main.pdf)
