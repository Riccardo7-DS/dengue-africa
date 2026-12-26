# Transferability, personalisation and residual learning: implementation plan

> **2026-12-21: phase order superseded by `roadmap_v2.md`** (after the Phase 1 results). This file remains the specification of the support sets, the calibration methods, the residual offset mode (§3.2) and the country heads (§4).


Written 2026-12-21, before any code change. This plan comes from an audit of the repository as it stands, after V15 (`docs/v15/`) and E4 (`scripts/e4_forecast_model.py`). Section 0 lists the inconsistencies between the proposed methodology and the codebase. Those need a decision before implementation starts.

---

## 0. Audit findings that change the proposal

### 0.1 Facts about the current model

| Topic | What the code does | Where |
|---|---|---|
| Model | `DenguePredictor`. Its branches are VIIRS (Swin), ERA5 (temporal transformer, 33 channels, which include sin/cos season **and lat/lon of the patch centre**), static, land cover, and a **per-district embedding** (64-d, dropout 0.3). The branch outputs are concatenated into a fusion vector. The fusion vector goes through `fc` = Linear(·→256) → Linear(256 → 64·102·102), then a 2-layer conv decoder. The output is the pixel log rate per person. | `src/models/transformer.py:363` |
| Size of the "head" | The second `fc` layer alone has 256 × 665,856 ≈ **170 M parameters**, most of the model. "Fine-tune only the prediction head" therefore does **not** mean a light head here. | same |
| Aggregation to Admin units | `MaskedAdmin2Loss.zone_aggregate`: log λ_z = logsumexp_i(log P_i + ŷ_i) over a zone's pixels inside the tile. The target is the zone's **full** count, and tiles can cover part of a zone (`coverage_min` 0.5). | `src/models/model_utils.py:954` |
| Likelihood | Poisson, or NB2 with one learned α (`--loss_fn negbin`), with zero truncation for positive-only sources. V15 uses NB2. **The Poisson vs NB comparison already exists in the code.** | `model_utils.py:911`, `training.py:669` |
| Time alignment (corrected 2026-12-21) | ERA5: the training's weekly cache (`W-MON` bins, right-closed, labelled by the left edge) is queried up to 1 day before target week t, so the last value is the 00 UTC step at the start of week t; climate information ends with week t − 1, the same as the EE origin at h = 1. VIIRS: the composite of the **target month**, which includes up to about 4 weeks after the start of week t, a leak. Land cover: the target year. Fixed by `--viirs_lag_months 1 --lc_lag_years 1` (default 0 = all earlier runs). V15 is therefore an h = 1 forecast apart from VIIRS and land cover, not a horizon-0 nowcast. | `model_utils.py` `DengueDataset.__getitem__`, `ERA5Daily` |
| Unseen districts | Enter the model as index −1 (a zero embedding). `--holdout_unseen_countries` forces this for countries in the list. | `training.py:2152` |
| Fine-tuning | There is **no** pretrain → fine-tune code path. `--checkpoint/--checkpoint_run` resumes a run, optimiser included. | `training.py:2254` |
| Sampler | `DistributedSampler` over (tile, week). There is no per-country balancing. | `training.py:1250` |
| Endemic–epidemic (EE) baseline | NB2 additive endemic/own/last-year/neighbour model (EE0–EE3, L-BFGS) at horizons 4 and 12 weeks. **It covers only Brazil, Colombia, Peru and Argentina, on the old cube/LandScan zone table** (`em.zone_table`, `outputs/s1_validation`). It covers none of the V15 first-level countries, Panama included. | `scripts/e4_forecast_model.py:149` |
| EO on top of EE (already run) | `--mode hybrid`: the deep signal enters EE as level and anomaly terms (HY), and with the target-week signal (HY-oracle). `--mode anom`: ERA5 anomalies plus extreme hinges (EE3-anom). | `outputs/e4_hybrid_val_dense_l102_c05/`, `outputs/e4_anom_train/` |
| Metrics | `scripts/eval_metrics.py` has RMSLE, NB log score, truncated mean, Spearman by group, prorated capture and fitted α. `scripts/v15_panama_eval.py` has the unit cluster bootstrap and the 8-week moving-block bootstrap. | |

### 0.2 Inconsistencies to resolve

1. **What "full fine-tuning" means (clarified by you on 2026-12-21).** It is the V15 joint-training result: the target country is in training (2012–2018 labels) and is scored on the held-out periods, Test A and Test B (finding 1 in `docs/v15/findings.md`: S2 on Nicaragua, S3 on Peru and Colombia). That reference uses **about 84 months** of local labels and trains from scratch. It does not satisfy "identical adaptation samples". The plan therefore keeps it as reference **E0 (joint training)** and adds **E1 (sequential full fine-tuning)**: the pooled checkpoint is fine-tuned on the same k-month support sets as A–D. Only E1 belongs on the learning curves. E0 is the ceiling with the full history.
2. **"Pooled EO model" is already personalised at district level.** The district embedding gives every training district a learned code. In practice this is a district-level intercept learned from 2012–2018 cases, i.e. implicit case history. For seen districts the "EO-only" model is therefore **not** Scenario A. For unseen countries the embedding is zero, which is genuinely Scenario A. Every Phase 3/4 comparison needs a **no-embedding pooled baseline** (new flag `--disable_zone_embedding`). The lat/lon encoding in the ERA5 branch is a second location-identity channel. It needs a matching `--no_geo_encoding` ablation. Without both ablations, "shared representation vs country head" is confounded with "the model already memorises place".
3. **Head-only fine-tuning (D) must be redefined** because of the 170 M-parameter `fc`. The options are D1, decoder convolutions only (~37 k parameters), D2, `fc[0]` plus decoder, and D3, all of `fc` plus decoder, which is the literal definition and will overfit on 1–6 months of one country.
4. **Forecast horizon mismatch (Phase 2).** EE is a forecast issued at origin o = t − h, while the deep model reads ERA5 up to t and VIIRS for t's month. A residual over B_h with today's inputs uses future environment, the same information gap as HY-oracle. The phase needs a horizon-aligned data mode: ERA5 window ending at o, VIIRS month ≤ month(o) − 1, land-cover year ≤ year(o).
5. **EE must be ported to V15** before Phases 2 and 4. The port means: zone codes from cube v4 (first-level units are 2,000,000 + GAUL), GPW populations equal to the training zone populations (deviation 2 of the V15 plan), neighbours computed across mixed Admin1 and Admin2 units, and Panama, Bolivia, Venezuela, Nicaragua and Mexico included.
6. **Prior evidence for Phase 2 is negative.** HY vs EE3 in log score per row (higher is better):
   - Brazil, 4 weeks, Test A: −0.009 [−0.016, −0.002].
   - Brazil, 12 weeks, Test B: −0.051 [−0.109, −0.009] (from the paper-2 deck).
   - HY-oracle adds ≤ 0.005 in Brazil.

   The end-to-end residual can be nonlinear and is trained against B, so it is not the same test. Even so, the decision criterion (§4.9) should be fixed **before** any results are seen, and a null result planned for.
7. **Prior evidence for Phase 5 is mixed, and in the hypothesised direction.** EE3-anom vs EE3:
   - Worse within country: Brazil, 4 weeks, Test A −0.025 [−0.031, −0.019]; Colombia, 4 weeks, Test B −0.106.
   - Better in transfer: Brazil → Argentina, 12 weeks, Test A +0.114 [0.065, 0.168].

   Phase 5 should start from this result.
8. **There is no dynamic vegetation input.** The deep model has no NDVI/EVI; land cover is static and yearly. "Vegetation anomalies" need a new data source (MODIS or VIIRS NDVI on the ERA5 grid). Phase 5 can begin with ERA5 alone.
9. **The number of independent countries is small.** Ten countries have Test B rows (BRA, COL, PER, ARG, PRY, BOL, VEN, MEX, NIC, PAN). Ecuador has Test A only. The Dominican Republic and Honduras have no test years. Six source countries are first-level with only 9–30 units. Panama is the only country held out of every V15 model. Brazil has about 5,200 districts and dominates any sample-balanced loss.
10. **COVID-era reporting.** Support windows just before Test B (2020–2021) fall in the COVID reporting disruption, so calibrations learned there may be biased downwards. A second protocol is needed (§9.2, P2).
11. **The tile border problem.** Tiles mix countries, for example Panama with Costa Rica, and Brazil with its neighbours. Any country-specific parameter must therefore apply **per pixel or per zone through a zone → country lookup**, never per tile.

### 0.3 Assumptions (please confirm)

- **A1. Pooled model (confirmed 2026-12-21).** The pooled model is S4 (jobs 199966/68/70). Panama is held out of S1–S4. The Dominican Republic is in the S2/S4 training list but contributed no labelled rows (deviation 4 of the V15 plan), so in practice it is also held out of every step. It has no test years, though, so Phase 1 P1 cannot use it. Honduras was in training for S2/S4. S1 (Brazil-only) is the pseudo-LOCO model for every non-Brazil country.
- **A2.** The evaluation period is fixed at Test B (2022–2024) for protocol P1 and Test A for P2.
- **A3.** The primary likelihood is NB2. Poisson is a secondary comparison.
- **A4. Horizons (confirmed 2026-12-21).** h = 1, 4 and 12 weeks. h = 1 was added at your request. At 1 week, persistence dominates and EE is expected to beat any environment-only model by a wide margin. That is a result to report, not to avoid. The informative quantity is the EO increment over EE as a function of h, i.e. whether the EO residual's skill grows as persistence decays. EE (§3.1) is fitted at all three horizons.
- **A5.** Compute is SpaceHPC `gpu4_std`: 4 GPUs, 24 h walltime cap. A Brazil-only training took about 3 h.

---

## 1. Shared infrastructure (build first, used by every phase)

| Component | New or modified | Purpose |
|---|---|---|
| `scripts/adapt/support_sets.py` | new | Builds support and test index sets per (country, k ∈ {0, 1, 3, 6, 12, 24} months, replicate r). The support is the k months immediately before the evaluation start, plus R = 5 replicates drawn as earlier contiguous windows, every window ending before the evaluation start. Spatial variant: a fraction p ∈ {10, 25, 50, 100}% of Admin2 units, sampled by Admin1 strata. Writes `outputs/adapt/support/<country>_<k>_<r>.parquet`, the single source shared by all methods. |
| Dumps for support windows | PBS only | Weekly dumps (`--dump_weekly_split val/test`, `--patch_selection coverage --coverage_threshold 0.05`) for the S1/S2/S3/S4 seeds over 2018-01 → 2024 for every target country. Test dumps exist; the 2018–2020 val/train dumps for non-Brazil countries are missing. |
| `scripts/adapt/metrics_ext.py` | extends `eval_metrics.py` | Adds: bias per country and per unit (log observed/predicted totals); within-unit temporal Spearman; anomaly correlation against each unit's causal climatology (expanding mean of past years by week of year); outbreak AUPRC (threshold = unit's causal mean + 2 sd of past weeks, or the 75th percentile, computed with ≥ 2 past years only); PIT and interval coverage (NB2, truncated where needed); relative skill 1 − MAE_m/MAE_EE and 1 − LS_m/LS_EE; MAE, RMSE, RMSLE; NB and Poisson NLL. |
| `scripts/adapt/bootstrap.py` | refactor of the `v15_panama_eval` code | Paired two-stage block bootstrap: units resampled within country (Admin1 clusters for Admin2 countries), then 8-week blocks. Macro averages are computed over countries with country weights fixed in advance. |
| `--init_from_checkpoint PATH` | `training.py` | Loads model weights only, with a fresh optimiser and scheduler. `--checkpoint` is unchanged, so existing runs keep working. |
| `--freeze {none,encoders,all_but_decoder,all}` and `--trainable_regex` | `training.py` | Parameter freezing; BatchNorm in `StaticBranch` is held in eval mode while frozen. |
| `--train_zone_filter CSV`, `--train_window START:END` | `training.py` | Restricts the loss to support zone-weeks (the same parquet as above). |

Everything new defaults to off, so V15 scripts reproduce their checkpoints bit for bit (check with `--test_only` on 199966).

---

## 2. Phase 1: country-specific calibration (priority 1)

### 2.1 Level of application

The decision follows from the aggregation:

- **Intercept (A).** It is exact at either level: logsumexp_i(log P_i + f_i + b_c) = b_c + log λ_z.
- **Affine (B) and seasonal (C).** Both are applied at the **zone level on log incidence**, where the labels live:

  log μ_{z,t} = log E_z + a_c (ℓ_{z,t} − m_c) + b_c + s_c(t),  with ℓ = log λ_{z,t} − log E_z.

  m_c is the mean of ℓ over the target country's support rows, which decouples a_c from b_c. Applying a_c to pixel log rates instead would change the spread of rates within a zone, which no label constrains. The pixel version is kept only as a sensitivity check.
- **Partial-tile rows.** A zone seen in several tiles gets λ from the existing `load_weekly_dump` combination, which uses `share`, so calibration acts on the same zone-week λ that is scored.

### 2.2 Methods

| Id | Parameters per country | Fit |
|---|---|---|
| A | b_c | offline on dumps, NB2 with α from the checkpoint, zero-truncated where needed |
| A+α | b_c, α_c | same; the country dispersion also changes |
| B | a_c, b_c | same; penalty (a_c − 1)²/σ_a² with σ_a = 0.5 |
| C | B + K = 2 harmonics (4 parameters) | ridge penalty on the harmonics; **only with k ≥ 12 months**. For k < 12 the harmonics are shrunk to the pooled source-country seasonal shape (mean of the source countries' fitted harmonics). |
| C-RE | B + 12 monthly offsets | first-order random-walk penalty; k ≥ 12 only |
| D1 / D2 / D3 | decoder / `fc[0]` + decoder / all of `fc` + decoder | GPU. Encoder outputs (the fusion vector per tile-week) are cached once per checkpoint, so D1/D2 train on the cache within minutes. |
| E0 | target country in joint training | the existing V15 results (S2/S3/S4 on countries they contain) |
| E1 | all parameters | GPU, `--init_from_checkpoint`, k-month support, LR 1e-5, early stopping on the last 20% of the support (time-ordered) |
| T | target-country-only model | trained from scratch on the support (k ≥ 12), the same architecture, plus a no-EO NB model on the support (intercept + harmonics) |

A–C need no GPU: scipy L-BFGS over about 10⁴ rows per country, the same solver as `NegBinRegression`.

### 2.3 Design

- Pretrained models: S1 for all nine non-Brazil Test B countries (pseudo-LOCO without retraining); S2 for COL, PER, ARG, PRY, PAN; S3 for BOL, VEN, NIC, MEX, PRY, PAN; S4 for PAN.
- Grid: 3 seeds × 5 replicates × 6 budgets × the methods above.
- True LOCO for the pooled S4 recipe needs one retraining per held-out country (§9.3).

### 2.4 Commands (to be created)

```
python scripts/adapt/support_sets.py --countries PAN,COL,PER,ARG,PRY,BOL,VEN,MEX,NIC --protocol P1 --reps 5
qsub -v SEED=0,STEP=s1 scripts/submit_adapt_dumps.pbs          # val/train dumps 2018-2021, coverage 0.05
python scripts/adapt/calibrate.py --models s1,s2,s3,s4 --methods A,Aa,B,C,CRE --protocol P1
python scripts/adapt/cache_fusion.py --run <run_dir> --split val,test   (GPU, 1 job per checkpoint)
python scripts/adapt/head_finetune.py --variant D1|D2 --support ...      (GPU, cached features)
qsub -v SEED=0,COUNTRY=PAN,K=12,REP=0 scripts/submit_adapt_full_ft.pbs  (E1)
python scripts/adapt/report.py --phase 1   -> outputs/adapt/phase1/{curves.png,table.md}
```

### 2.5 Compute

| Methods | Cost |
|---|---|
| A–C | CPU, minutes |
| Dumps | about 12 checkpoints × 1 GPU-job |
| Fusion cache | 12 checkpoints, < 1 h each |
| E1 | 9 countries × 6 budgets × 3 seeds × 5 replicates = 810 runs, too many. Restrict to replicate 0 and k ∈ {3, 12, 24}, i.e. about 81 runs of under 1 h each on 1 GPU. |

### 2.6 Risks and leakage

- α comes from source rows. Refit A+α to check whether the log score gain is only dispersion.
- Early stopping must not use test weeks.
- The first-level countries have 9–30 units, so their intervals will be wide.
- COVID support (§0.2 item 10).

### 2.7 Criterion to proceed

Compute the share of the E0 gap (zero-shot → E0, on log score and RMSLE) that A and B recover at k = 12.

- **≥ 70% recovered, with no change in spatial Spearman:** the failure is mostly calibration. Phase 3 is then lower priority; go to Phase 2.
- **< 50% recovered, or ranking metrics improve only under D/E1:** the representation matters, and Phase 3 is justified.

Report the calibration and discrimination metrics separately. An intercept cannot change rankings within a country by construction.

---

## 3. Phase 2: residual learning over the EE baseline (priority 2)

### 3.1 Prerequisites

1. **EE ported to V15** (`scripts/e4_forecast_model.py` → new `ForecastPanelV4` reading `data/dengue_cases_v4`, the V15 zone table and GPW populations). Keep EE3 (or EE2 if environment is excluded, see 3.3) unchanged otherwise.
2. **Out-of-fold, causal B.**
   - For training-year rows (2012–2018): leave-one-year-out EE fits. The fit excludes year Y and the 52 weeks after Y, so no future information enters the forecast terms through the coefficients.
   - Validation and test rows: fit on 2012–2018 only, as now.
   - Saved as `outputs/ee_v4/oof_B_h{4,12}.parquet` (zone, week, B, α_EE).
3. **Horizon-aligned EO inputs:** new flag `--forecast_horizon_weeks h`. With h set, the ERA5 window ends at o = t − 7h days, VIIRS is the month ≤ month(o) − 1, and land cover is the year of o. With h = 0 the behaviour is unchanged.

### 3.2 Model

In `MaskedAdmin2Loss`, a new mode `offset`:

log μ_{z,t} = log(B_{z,t} + ε_z) + g · r_{z,t},  r_{z,t} = logsumexp_i(log P_i + f_i) − log Σ_i P_i

- **r.** The decoder output f_i is a pixel log relative risk, and r is its population-weighted mean over the zone's covered pixels. Coverage of the zone by the tile no longer biases the exposure: B carries the full-zone count, and r is a rate ratio.
- **Initialisation.** The last decoder conv starts with zero weights and zero bias, so r ≡ 0 and μ = B at step 0. The decoder bias initialisation `_training_base_rate` is skipped in this mode.
- **ε.** ε_z = 0.1 × (country median weekly incidence) × E_z. The EE endemic term is > 0, so B > 0 by construction. ε guards first-report districts and positive-only countries, where B can be about 10⁻⁴. A variant adds log B as an input (R-in, below), so the network can learn where B is unreliable.
- **Gate options:**
  - (i) fixed g = 1 with penalty λ_r · mean(r²);
  - (ii) learned scalar g = sigmoid(w_0), initialised at w_0 = −3;
  - (iii) row-level gate g = sigmoid(w·[z̄, log B, own_rep, nbr_rep]) on the pooled fusion features plus B-reliability covariates (the EE reporting indicators exist already), initialised closed.
- **Loss.** NB2 with α learned, and Poisson for the comparison. The zero-truncated term stays for positive-only rows; B is the untruncated mean.

### 3.3 Comparisons

All at h = 1, 4 and 12, on the same rows (`scripts/e4_same_rows.py` logic):

| Id | Model |
|---|---|
| EE | EE2 (no environment) and EE3 |
| EO | S4, horizon-aligned retrain (h = 0 S4 is the oracle-climate reference) |
| R-in | EO model with log B and own_log as extra input channels (a new branch, or concatenated to the fusion vector) |
| R-off | fixed offset, gate (i) |
| R-gate | gates (ii) and (iii) |

Use **EE2** (no environment) as the offset in the main comparison. Otherwise EE3 already holds ERA5 and the EO model competes with it for the same signal. Report both.

### 3.4 Data and dataloader

`DengueDataset` returns `B_zone` [num_zones] for the target week, and NaN where B is missing. The loss masks those rows. B is loaded once, as a dense array of zones × weeks, in the same zone order as `target`.

### 3.5 Commands

```
python scripts/e4_forecast_model.py --cube v4 --mode ee_oof --horizons 4 12      # B, CPU ~1-2 h
qsub -v SEED=0,H=4,MODE=off  scripts/submit_resid_s4.pbs                          # 3 seeds x 2 h x {R-in, R-off, R-gate-ii, R-gate-iii} x {NB, Pois}
python scripts/adapt/report.py --phase 2
```

### 3.6 Compute

48 trainings at about the S4 duration, too many. Run NB first (24 jobs), then Poisson only for the best gate. Brazil-only versions (about 3 h each) serve as canaries.

### 3.7 Risks

- In-sample B (avoided by OOF).
- Future ERA5 or VIIRS (avoided by the horizon flag).
- The VIIRS monthly composite is published with a delay: issuance month − 1 is the realistic choice.
- The neighbour term of B uses other districts' current reports, which is valid at origin o.
- Admin1 countries: neighbours across a few large units are weak.
- The gate can collapse to 0. That is the null result and should be reported as such.

### 3.8 Criterion

- **R-gate beats EE2:** paired log-score difference > 0 with the 95% interval above 0 in Brazil, plus a positive macro average over the other countries, at either h.
- **Otherwise:** environment adds no skill beyond case history at the forecast horizon, which is consistent with paper 2's conclusion. Phase 4 then reduces to "personalised EE" and is lower priority.

---

## 4. Phase 3: shared encoders with country heads (priority 3)

### 4.1 Head location

The head follows the FedRep/FedPer split.

- **Body:** everything up to and including the first decoder conv + ReLU, which gives 64 features per pixel, h_i ∈ ℝ⁶⁴.
- **Head:** the last 1×1 conv, applied **per pixel by the pixel's country**. The country map comes from `zone_map` and a zone → country lookup, with zero-padding outside zones.

### 4.2 Capacity ladder

| Capacity | Parameters per country | Implementation |
|---|---|---|
| Scalar intercept | 1 | bias_c |
| Affine | 2 | a_c · (w̄ᵀh) + b_c |
| Linear head | 65 | per-country 1×1 conv (64 → 1) |
| Small MLP head | 64·16 + 16 + 17 ≈ 1.1 k | per-country 1×1 convs 64 → 16 → 1 |
| FiLM / adapter | 2 × 256 | per-country scale and shift on `fc[0]` output |
| LoRA r = 4 on `fc[0]` | about 4 × (d_in + 256) | per country |
| Full fine-tuning | all | E1 |

All heads are stored as `nn.Embedding(n_countries + 1, n_params)`. Row 0 is the **global head ψ̄**, used for unseen countries and as the shrinkage centre.

### 4.3 Training regimes

`--personal_mode {joint,fedrep,fedbabu}`

| Regime | Procedure |
|---|---|
| joint | ψ_c and the body optimised together. Loss = Σ_c w_c NLL_c + λ Σ_c ‖ψ_c − ψ̄‖² / n_c^γ (shrinkage weaker where a country has more data, γ = 0.5). ψ̄ is trained on all rows through a random 20% "global head" assignment per batch, which gives a usable zero-shot head. |
| fedrep | Alternate per epoch: k_h = 5 head-only passes (body frozen), then 1 body pass (heads frozen). |
| fedbabu | Train the body with a single frozen random head (FedBABU), then fit per-country heads with the body frozen. |

Country weighting, `--country_weighting {sample, balanced, sqrt}`: w_c ∝ 1, 1/n_c or 1/√n_c, applied per zone-observation in the loss. That is simpler than resampling under DDP, and the existing `DistributedSampler` stays as it is.

### 4.4 Unseen countries

- **Zero-shot:** ψ̄, or the mean of the source heads (both reported).
- **Few-shot:** head-only fit on the support sets of §1, starting from ψ̄.

### 4.5 Mandatory ablations

- Embedding off (`--disable_zone_embedding`) and geo encoding off (`--no_geo_encoding`), for both the pooled model and the personalised model.
- The main 2 × 2 is pooled vs personalised × {embedding + geo, neither}.

### 4.6 Representation transfer test

Freeze each body (pooled, joint, fedrep, fedbabu) and fit the **same** head (linear) on the same k-month supports in held-out countries. A better learning curve means a more transferable body. This answers RQ2 directly.

### 4.7 Commands, compute and risks

**Commands.** New `submit_v16_p3_{joint,fedrep,fedbabu}_{w}.pbs`, using the S4 data recipe with Panama held out.

**Compute.**
- 3 regimes × 2 weightings × 2 ablation settings × 3 seeds = 36 trainings. Start with seed 0 on joint/balanced/no-embedding (2 jobs) as the canary.
- True LOCO (§9.3) multiplies the count by the number of held-out countries, so restrict LOCO to the winning configuration.

**Risks.**
- Heads of Admin1 countries with 9 units overfit, so shrinkage is essential.
- Brazil dominates the body unless balanced weighting is used.
- Heads are not surveillance parameters (wording rule, §11).
- Border pixels from non-labelled countries (Costa Rica, for example) get a head that no loss constrains. Use ψ̄ for them.

**Criterion.** A personalised body improves the frozen-body learning curve (§4.6) or zero-shot ψ̄ in ≥ 6 of 9 held-out countries, with a macro interval above 0. Without that, report a negative result and skip Phase 6.

---

## 5. Phase 4: personalised residual model (priority 4)

log μ_{z,t} = log(B_{z,t} + ε) + g · [r_{z,t} + ρ_{c,z,t}],  with ρ the country head output aggregated exactly like r.

- This reuses the Phase 2 offset mode and the Phase 3 heads unchanged.
- Shrinkage: λ_ψ / n_c^γ, as in Phase 3. The country part therefore stays near zero unless the country has data.
- All five rows of your comparison table come out of the same code with flags:
  - EE = offset with heads off and the decoder frozen at zero;
  - pooled = S4;
  - personalised = Phase 3;
  - residual = Phase 2;
  - personalised residual = this phase.

**Heterogeneity test.** Fit the Phase 1 affine calibration (a_c, b_c) per country on the outputs of (i) the pooled EO model and (ii) the residual model. If residualisation reduces heterogeneity across countries, the spread of b_c (and of a_c around 1) should shrink. Report the between-country variance of b_c with a country-level bootstrap interval. This is the operational check of "predicting deviations reduces conditional shift".

**Compute.** 2 configurations × 3 seeds × 2 horizons = 12 runs, only if both Phase 2 and Phase 3 pass their criteria.

---

## 6. Phase 5: environmental anomalies (priority 5)

**Data.**
- `scripts/build_era5_anomaly_cache.py` writes a weekly zarr next to the existing weekly cache (`ERA5Daily.precompute_weekly_cache`). For each pixel, variable and week of year, it stores the mean and sd over the reference period 2012–2018, smoothed with a ±2-week window.
- For training-year rows, a leave-one-year-out climatology avoids the target year entering its own anomaly.
- Variants, `--era5_features {abs, anom, zanom, abs+anom, abs+anom+acc}`:
  - abs = absolute values;
  - anom = anomalies;
  - zanom = standardised anomalies;
  - acc = lagged and accumulated anomalies (4, 8 and 12-week sums for precipitation and soil moisture, means for temperature and humidity).
- Absolute values are always kept in at least one arm, because of the temperature thresholds for transmission.

**Experiments.**
- (a) In the deep model: S1 (Brazil-only) per variant. Score zero-shot on the nine other countries. Transferability = the shrinkage of the gap between the in-country score and the zero-shot score.
- (b) In EE: the existing `--mode anom`, extended to V15 countries and to the accumulated windows. This is cheap and runs first.
- (c) In the residual model, if Phase 2 passed.

**Vegetation.** NDVI/EVI needs a new download (MODIS MOD13A2 16-day, 1 km, aggregated to the ERA5 grid). This is optional and deferred until (b) and (a) show an effect.

**Compute and criterion.** 5 variants × 3 seeds × Brazil-only training (about 3 h) = 15 jobs. Anomaly arms improve the zero-shot score in ≥ 6 of 9 countries without losing in Brazil.

---

## 7. Phase 6: meta-learning (conditional)

**Go/no-go.** Implement ANIL only if Phase 3 shows that head adaptation on a shared body beats calibration (A/B) at k ≤ 6 months.

**Statistical constraints.**
- At most 11–12 source countries can serve as tasks. Within LOCO, that leaves 10–11 per fold.
- With so few tasks, meta-overfitting to the task distribution is likely, and the gain over FedBABU plus head fine-tuning will be hard to separate from noise.

**Task augmentation.** Admin1 regions of Brazil, Colombia, Peru and Argentina, and year blocks, can add tasks. They are labelled as **non-independent** and evaluated only on the national held-out tasks.

**Procedure (ANIL).**
- Inner loop: 5 gradient steps on the head ψ (linear or affine) over the support set, which is k weeks of one source country.
- Outer loop: the body gradient through the adapted head on a query set from the next 12 weeks.
- The body features are computed once per episode, which avoids second-order gradients through the encoders. The cached fusion features (§2.2) make the inner loop cheap if `fc` is frozen. Otherwise train end to end with first-order ANIL.
- The final test country is excluded from meta-training and from hyperparameter selection. Use nested LOCO, with inner validation on another held-out source country.

---

## 8. Configuration summary

New flags all default to the current behaviour:

```
--init_from_checkpoint PATH        --freeze {none,encoders,all_but_decoder,all}
--train_zone_filter CSV            --train_window START:END
--disable_zone_embedding           --no_geo_encoding
--forecast_horizon_weeks INT       --offset_path PARQUET  --offset_eps_frac 0.1
--residual_gate {none,scalar,row}  --residual_l2 FLOAT
--personal_head {none,intercept,affine,linear,mlp,film,lora}
--personal_mode {joint,fedrep,fedbabu}  --personal_l2 FLOAT  --personal_gamma 0.5
--country_weighting {sample,balanced,sqrt}
--era5_features {abs,anom,zanom,abs+anom,abs+anom+acc}
```

Run configs go in `configs/v16/*.yaml`, and the PBS scripts pass `--config`. This needs a small loader. Until then, the existing per-script flag style is kept for consistency.

---

## 9. Experimental protocol

### 9.1 Deployment scenarios

| Scenario | Information available | Models |
|---|---|---|
| A, no local history | EO, climate and covariates only | pooled with embedding off (or index −1), personalised ψ̄ zero-shot |
| B, limited local history | k-month supports, used for B and/or adaptation | Phase 1 methods, EE, residual models |

Scenarios A and B are reported in separate tables and never ranked against each other.

### 9.2 Temporal protocols

- **P1.** Evaluation on Test B; supports end on 2021-12-31.
- **P2.** Evaluation on Test A; supports end on 2020-03-01. P2 is valid only for countries unseen by the model. It avoids COVID-era supports.
- In both protocols, a 0-week gap between support and evaluation matches h = 0. The forecast models use the h-week gap implicitly through their origin.

### 9.3 True leave-one-country-out for the pooled recipe

- One retraining per held-out country × 3 seeds: 10 countries × 3 = 30 S4-size trainings for **each** architecture.
- This is affordable only for the final 2–3 configurations.
- Default design: pseudo-LOCO from the ladder (§2.3) for exploration, and true LOCO for the final pooled vs personalised vs personalised-residual comparison.

### 9.4 Spatial label efficiency

Admin2 countries only (COL, PER, ARG, and BRA as a source sanity check): p ∈ {10, 25, 50, 100}% of units, stratified by Admin1, with the test on the **other** units (spatial hold-out) and the same weeks.

### 9.5 Hyperparameter selection

Nested inside LOCO folds, on a source country held out within the fold. The test country is never used.

### 9.6 Reporting

- For every metric, the number of countries, units, weeks and unit-weeks behind it.
- Per-country tables plus a macro average with equal country weights.
- Learning curves of the metric against k (log axis) for each method, with block-bootstrap bands.

---

## 10. Order of work and gates

1. Shared infrastructure (§1), then Phase 1 A/B/C offline on existing dumps, plus missing val dumps. *Gate: share of the E0 gap recovered.*
2. Port EE to V15 with OOF B, plus the horizon-aligned data flag. Then Phase 2 canaries (Brazil-only), then S4-scale. *Gate: R-gate vs EE2.*
3. Phase 5(b), anomalies in EE (cheap, CPU), alongside step 2.
4. Phase 3: the embedding and geo ablations first, then heads. *Gate: frozen-body learning curves.*
5. Phase 4, only if gates 2 and 4 both pass.
6. Phase 5(a, c).
7. Phase 6, only if gate 4 passes with head adaptation > calibration at k ≤ 6.

---

## 11. Interpretation rules

- Country heads and offsets are described as "country-specific conditional relationships between covariates and reported incidence", never as reporting probabilities. q and λ are not identifiable separately.
- Correlations of b_c with external indicators are reported as descriptive with n ≤ 12 countries, with an exact permutation p-value:
  - indicators: WHO/PAHO surveillance capacity, physicians per 10k, DENV diagnostic test availability, published expansion factors;
  - none of these is in the repository yet.
- With 10 Test B countries, statements are framed as "in k of 10 countries", next to the macro interval.
