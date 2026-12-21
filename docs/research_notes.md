# Research Notes — dengue-africa

Companion to `docs/experiments_log.md` (which logs *what was run*). This file is about *where the
research is going*: the underlying research questions, a draft methodology section, and a
prioritized backlog of experiments. Written 2026-09-18 after ~3 months of experimentation
(see `docs/experiments_log.md` for the full run history).

---

## Framing the actual research problem

Most experiments so far have optimized in-domain (Latin America) validation loss. But the
end goal — Africa dengue burden estimation — is a **zero-shot spatial transfer** problem: there
is no admin-level ground truth in Africa to fit or validate against (OpenDengue covers only 23
countries and is known to be heavily underreported). This means the real research question isn't
just "which covariate improves RMSLE" anymore, it's **whether improvements in in-domain fit
correspond to anything at all out-of-domain**. That reframing drives most of the open questions
and new experiments below.

---

## Research questions

**RQ1 — Transfer validity.** Does in-domain (Latin America, temporal holdout) validation
performance predict out-of-domain (Africa, geographic extrapolation) predictive skill?

**Update (2026-09-20, Phase 8 in `docs/experiments_log.md`): first real evidence, and it's negative.**
A model trained on Brazil+Peru only (job 157596) was evaluated on Colombia+Argentina — countries
never seen at all during training, geographically/climatically much closer to the training set
than Africa is. Result: Spearman ρ=−0.19 at (zone,time) resolution (p≈0, wrong sign) and ρ=0.03
at zone level (not significant). A model that can't produce a positive rank correlation on a
*same-continent* holdout is unlikely to do so on Africa, and indeed it didn't (Pearson −0.11 vs.
OpenDengue). Combined with 157518's own near-zero Africa correlation, and three model variants
producing Africa totals spanning two orders of magnitude with three near-disjoint country
rankings: **the answer to RQ1 looks like "no" as currently trained** — in-domain validation
performance (even on a clean, geographically-held-out split) is not tracking real out-of-domain
skill. This reframes the priority of items below: geographic transfer failure looks like it needs
an architectural or methodological answer, not another covariate fix.

**RQ2 — Covariate transportability.** Which covariates encode a transportable biophysical
relationship (climate-driven vector suitability, terrain) versus a region-specific correlation
that happens to fit Latin America but not Africa (land cover embeddings, nightlight-intensity
distributions calibrated to LatAm urbanization, zone-identity embeddings)? The existing finding
that LC barely moves Africa totals (+1.4%) while presumably helping LatAm validation is a
symptom of this.

**RQ3 — Loss/objective design.** Why does population-exposure weighting (GPW loss, in any of
its three variants tried) consistently destabilize training and hurt fit? This is backed by
multiple independent negative results now (unnormalized GPW loss, exposure-normalized GPW loss,
and the still-unresolved GPW-as-static-feature ablation) and is worth writing up as a finding in
its own right, not just a dead end.

**RQ4 — Burden estimation under known underreporting.** Is the ~4.8M predicted vs. ~161K
reported gap in Africa evidence of real underreporting (plausible — dengue in Africa is
independently believed to be dramatically undercounted) or evidence of miscalibration inherited
from training on a different reporting regime? The current pipeline cannot distinguish these.

---

## Draft methodology paragraph

> We frame dengue risk estimation as a spatio-temporal Poisson process over administrative
> zones, predicted from remote-sensing and reanalysis covariates (VIIRS nighttime lights, ERA5
> climate reanalysis, static terrain, land cover, Aedes suitability, and admin-zone identity) via
> a multi-branch transformer (`DenguePredictor`). Each covariate source is encoded by a dedicated
> branch (Swin/TiTok for VIIRS, an attention-based medium-resolution encoder shared by ERA5 and
> soil moisture, CNN encoders for static/terrain and suitability rasters, and a zone-identity
> embedding table), and branch features are concatenated before a shared fusion head that decodes
> to a pixel-level rate map. Pixel-level rates are aggregated to zone-level case-rate predictions
> via a population-weighted log-sum-exp, matching the spatial support of the surveillance data.
> The model is fit on Latin American admin-level dengue surveillance (OpenDengue) with a Poisson
> negative log-likelihood objective, augmented with a risk-prior regularization term (Pearson
> correlation between predicted rate and an independent suitability prior) and a suppression
> penalty discouraging over-prediction in low-incidence zones. Model selection uses a temporal
> holdout within the training domain. Because Africa lacks comparable admin-level ground truth,
> out-of-domain transfer is evaluated qualitatively against aggregate reported case totals
> (OpenDengue, 23 countries) and, where available, independent literature-derived burden
> estimates, rather than through direct supervised validation.

Adjust emphasis depending on which RQ becomes the paper's spine — a methods section built around
RQ1 (transfer validity) looks different from one built around RQ3 (loss design).

---

## Experiment backlog (prioritized)

### 1. Permutation importance per branch (current top priority)

**Why this first:** it's the most direct empirical handle on RQ2 and partially on RQ1 — it tells
you, quantitatively, how much each of the seven branches (VIIRS `high_branch`, ERA5
`med_branch`, terrain `static_branch`, suitability `suit_branch`, zone identity `zone_branch`,
and optionally `sm_branch` / `lc_branch`) actually drives predictions, as opposed to being carried
along in the architecture. `DenguePredictor.forward` (`src/models/transformer.py:459`) is a clean
concatenate-then-fuse design (`fusion = torch.cat(parts, dim=1)` at
`src/models/transformer.py:475`), which makes this cheap to implement well.

**Method — feature-level permutation, not raw-input zeroing.** Don't reuse the "replace with
zeros" approach already used for missing LC/SM at Africa inference — this project has already
been burned once by out-of-distribution zero-inputs (the SM NaN→zero→BatchNorm collapse bug
documented in `docs/experiments_log.md` Phase 1). Zeroing pushes a branch's *encoder* input outside its
training distribution, which conflates "this branch doesn't matter" with "this branch's encoder
breaks on unseen inputs." True permutation importance shuffles a branch's *input* across the
validation batch/set (breaking its sample-specific correlation with the target while keeping its
marginal distribution intact), which is the standard-in-the-literature way to avoid that
confound.

Concrete implementation, ranked by cost:
- **Cheapest / recommended first pass:** run one forward pass per validation batch, but cache
  the per-branch *feature vectors* (`f_high, f_med, f_static, f_suit, f_embed, [f_sm], [f_lc]` —
  the tensors going into `torch.cat` at `transformer.py:475`) instead of only the final output.
  Then, for each branch in turn, permute that branch's cached feature vectors across the batch
  dimension, re-run only the cheap tail of the model (`fc` + `decoder`, not the expensive
  encoders) on the permuted concatenation, and recompute the Poisson NLL / RMSLE on the
  validation set. Repeat each branch's permutation K times (e.g. K=20) to get a mean ± CI for the
  loss increase, rather than a single noisy number.
- **More expensive but higher-fidelity:** permute the raw *input tensors* (`x_high`, `x_med`,
  etc.) before the dataset collate step and re-run the full forward pass. Only worth it if the
  feature-level version gives a surprising or ambiguous result for a specific branch.

**A specific hypothesis to test with this:** `zone_branch` (`ZoneEmbeddingBlock`) is a lookup
table indexed by the *training* zone IDs (`num_zones` fixed at construction) — it is structurally
incapable of transferring to Africa, where zone IDs are entirely unseen and must fall back to
some default/mean embedding. If permutation importance shows `zone_branch` carries a large share
of in-domain (Latin America) predictive power, that is direct, quantitative evidence for why
transfer to Africa underperforms what LatAm validation numbers suggest — it would mean part of
the model's apparent skill is literally non-transportable by construction. This is a strong,
checkable link to RQ1 and RQ2 and would be a good finding regardless of which way it comes out.

**Output:** a ranked table (branch, ΔPoisson-NLL, ΔRMSLE, ΔMAE, mean ± std over K permutations)
computed on the current best model (job 136534, checkpoint
`checkpoints/run_20260805_161032_136534/checkpoints/checkpoint_epoch_19/`).

**Status (2026-09-20): run, results in.** Run against job **157518** (ep22 — the swvl1-in-x_med
model, current leading candidate; see Phase 7 in `docs/experiments_log.md`) rather than 136534, since
157518 is more current and its `med` branch now includes swvl1. 512-sample pool, 20 permutations
per branch, `outputs/permutation_importance_157518/permutation_importance.csv`:

| Rank | Branch | ΔPoisson-NLL | ΔRMSLE |
|---|---|---|---|
| 1 | **Land cover** | **+59.17 (±4.81)** | +0.689 |
| 2 | ERA5 climate (incl. swvl1) | +22.21 (±2.59) | +0.365 |
| 3 | VIIRS nightlights | +9.25 (±1.06) | +0.134 |
| 4 | Zone identity embedding | +2.04 (±0.52) | +0.046 |
| 5 | Static/FAO terrain | +1.43 (±0.35) | +0.029 |

**Two findings directly answer open questions from this doc:**

- **Land cover dominates in-domain skill by a wide margin (~2.7× ERA5's importance), yet barely
  moves the Africa 2024 prediction (+1.4% vs. LC zeroed at inference — see `project_best_model`
  memory).** This is strong, direct evidence for RQ2 (covariate transportability): the LC
  embedding is very likely encoding Latin-America-specific land-cover-to-dengue correlations that
  do not transport to Africa, rather than a transportable biophysical relationship. This is
  probably the single most important finding of the whole ablation program so far — LC is both
  the model's biggest lever on Latin American validation loss and one of its least trustworthy
  components for the actual Africa transfer task.
- **Zone embedding ranks 4th of 5 — the hypothesis that it dominates (and is therefore a big,
  hidden reason Africa transfer underperforms) is not supported.** This is a clean negative
  result: whatever the zone-identity lookup table is doing, it is not carrying most of the
  model's predictive power, which is mildly reassuring for transfer (less reliance on a
  structurally non-transportable component) even as the LC finding above cuts the other way.

**Follow-ups this motivates:**
1. Repeat this exact permutation-importance run on job 136534 (or a from-scratch retrain of it on
   corrected ERA5 data) to check whether the LC-dominance finding is specific to the swvl1 model
   or a general property of this architecture/training recipe.
2. RQ2's proposed leave-country-out geographic holdout (item 3 below) should now specifically
   target LC: does LC's contribution collapse under geographic holdout the way it apparently does
   under the LatAm→Africa transfer, or is the Africa-specific failure something else (e.g. Africa's
   actual land-cover *classes*/distribution differing enough from LatAm's that the same embeddings
   just don't fire correctly there, which a same-continent holdout wouldn't detect)?
3. Aedes suitability and SM branches were not included in this run (157518 was trained with
   `--disable_suitability` and without `--add_sm`) — still open, see item 2 below.

**Follow-up done same day — per-ERA5-variable channel importance within `med`, and it resolves
the job 157518 confound.** `scripts/permutation_importance.py` gained a `--med_channel_importance`
mode: permutes one named ERA5 variable's raw channel(s) (mean/min/max together, as one physical
unit) across the same 512-sample pool, re-running the full `med_branch` encoder per trial (not
just the cheap tail, since the permutation is upstream of the encoder here). Run against job
157518, `outputs/permutation_importance_157518/med_channel_importance.csv`:

| Rank | Variable | ΔPoisson-NLL | ΔRMSLE |
|---|---|---|---|
| 1 | **t2m** (2m air temp) | **+4.42 (±1.65)** | +0.092 |
| 2 | **skt** (skin temp) | **+3.39 (±0.79)** | +0.058 |
| 3 | stl3 (soil temp L3) | +2.40 (±0.78) | +0.038 |
| 4 | **rh** (relative humidity) | **+2.36 (±1.01)** | +0.036 |
| 5 | e (evaporation) | +1.40 (±0.39) | +0.028 |
| 6 | **swvl1 (soil moisture)** | **+0.55 (±0.37)** | **+0.00001** |
| 7 | stl2 | +0.41 (±0.26) | −0.002 |
| 8 | stl1 | +0.30 (±0.29) | +0.012 |
| 9 | tp (precipitation) | +0.006 (±0.003) | ~0 |
| 10 | pev | −0.0005 (±0.002) | ~0 |
| 11 | stl4 | −0.64 (±0.21) | −0.008 |

**This directly resolves the Phase 7 confound**: job 157518's improvement over 136534
(RMSLE 1.0407→1.0296) is dominated by `t2m` and `rh` — exactly the two channels that were
silently dead (NaN→zero) in every training run through 136534. `swvl1`, the variable actually
added this session, ranks 6th of 11 with **ΔRMSLE ≈ 0.00001 — essentially no individual
contribution**. Conclusion: **the observed gain is attributable almost entirely to the ERA5
data-integrity fix, not to adding soil moisture as a raw `x_med` channel.** The swvl1-in-x_med
question from the "how to add swvl1" discussion is therefore still open — a clean test now needs
job 136534's exact config retrained on corrected data (no swvl1) as the control, compared against
157518 (with swvl1), both with real t2m/rh.

**Two more findings worth a skeptical look, not full confidence yet:**
- `tp` (precipitation) and `pev` show essentially zero importance despite being classic
  dengue/vector drivers in the literature — either the model isn't extracting usable signal from
  them (weekly-sum aggregation, land/sea-mask NaN handling?), or admin-zone-level rainfall doesn't
  actually vary enough in this training population to matter once temperature/humidity are
  accounted for. Worth a literature-comparison sanity check before concluding rainfall doesn't
  matter to real dengue transmission.
- `stl4` (deep soil temperature) shows a small *negative* ΔNLL — permuting it slightly *improves*
  the loss. Within 3σ of its own noise band, so don't over-read a single run, but also don't
  ignore it — a repeat with a different seed would clarify whether this is noise or the model
  mildly overfitting to that specific channel.

**Aedes suitability data-pipeline gap: found, and now fixed for future runs (2026-09-18).**
`main()` in `training.py` never passed a `suitability=` argument to `DengueDataset`, so every
training run through job 136534 — including the current best model — fed the suitability branch
constant zeros. Root cause: `src/eo_data/aedes_suitability.py` (`from_era5_dataset`, computing a
monthly index from ERA5 t2m/d2m/tp/swvl1) was fully implemented but never called from the actual
training entry point. This has now been wired in: `main()` computes and caches a monthly
suitability index (rank-0-computes/others-wait, same pattern as the ERA5 weekly cache) and passes
it to `DengueDataset`, gated by a new `--disable_suitability` flag for controlled ablation. Two
consequences:
- **This is not retroactive.** Job 136534's checkpoint was fit entirely against zero suitability
  input, so running permutation importance against *that* checkpoint will still correctly show
  ~0 importance for `suit` — that's a fact about 136534's training data, not a live result.
- **Testing whether suitability actually helps now requires a new training run** — a matched-split
  rerun of job 136534's config with vs. without `--disable_suitability`, which folds naturally into
  item 2 below (finishing the stalled ablations on matched splits). This is arguably now a 4th
  ablation to add to that list, and probably the most promising one, since it's the only covariate
  change with a concrete, tested biophysical rationale (temperature/humidity/rainfall/soil-moisture
  suitability for the vector) rather than an architecture/loss variant.

Once ERA5 branch importance is measured on a real (non-suitability-confounded) run, the natural
follow-up (per the original recommendation) is a channel-level permutation within ERA5
(precipitation vs. evaporation vs. temperature vs. RH) if the whole-branch result is large.

---

### 2. Finish the three stalled architecture ablations, on matched splits

`docs/experiments_log.md` Phase 6: the SM ablation (job 137048, val RMSLE=0.9160) is not comparable to job
136534's RMSLE=1.0407 because they validate on different years/date windows (2020 vs. 2022, and
different training-set lengths). Rerun job 136534's exact config on job 137048's split (2016–2019
train / 2020 val), or vice versa, to get one confounder-free number for the SM contribution.
Do the same for the GPW-as-static-feature ablation (job 137291 — no metric recorded at all yet)
and the no-VIIRS ablation (no predict run traced). Cheap relative to a new training run, and
directly resolves an open thread rather than starting a new one.

### 3. Leave-country-out cross-validation within Latin America

The highest-value *new* training experiment for RQ1. Replace (or add alongside) the temporal
holdout with a geographic holdout: train with 2–3 entire countries excluded, validate on those
countries. The performance gap between temporal-holdout and geographic-holdout skill is a much
better proxy for expected Africa transfer performance than anything currently measured, since
Africa transfer is a geographic (not temporal) extrapolation.

### 4. Covariate-transport ablation, under the geographic holdout from (3)

Re-run the LC / VIIRS / SM ablations under leave-country-out rather than temporal holdout. If a
covariate (e.g. LC) helps under temporal holdout but hurts or is flat under geographic holdout,
that is direct evidence it's memorizing region-specific correlations rather than learning
transportable signal — consistent with, and would explain, the existing Africa LC result.

### 5. External validation against literature burden estimates

Compare Africa predictions against published continental dengue burden estimates (not just the
161K raw OpenDengue reports, which are a known severe undercount) — even an order-of-magnitude
sanity table against 2–3 independent estimates would strengthen RQ4 considerably.

### 6. Covariate attribution on the Africa inference pass itself

Extend the existing "zero out missing SM/LC at Africa inference" practice into a systematic
perturbation sweep: zero or permute one covariate at a time on the Africa forward pass and look
at which one drives the DRC/Ethiopia/Nigeria/Angola/Tanzania ranking. If nightlights or
population dominate over climate suitability, that's evidence the model is largely a
population/urbanization proxy rather than a dengue-suitability model in the Africa regime — a
finding that would also motivate RQ2. (Note: overlaps with experiment 1 above — permutation
importance run directly on Africa inputs, rather than on LatAm validation data, is a natural
second pass once the LatAm branch-importance pipeline exists.)

### 7. Suppression-weight sensitivity to rural/urban population mix

`suppression_weight=5.0, gamma=2.0` was tuned entirely on Latin American data. Africa has a
different rural/urban population balance; check whether the suppression term is disproportionately
zeroing out predictions in the kind of low-population rural zones that are far more common in
Africa than in the LatAm training set, before trusting the Africa burden totals.

---

## Notes on sequencing

Item 1 (permutation importance) is deliberately first — it's the cheapest of the open items to
implement (feature-level version needs no new training run, no new data pipeline, just one
extra caching pass through validation + repeated cheap tail re-runs), and its result directly
informs how much to trust the LC/SM/VIIRS ablations in items 2–4, especially via the zone-embedding
hypothesis. Items 3–4 are the most expensive (new training runs) and most likely to change the
paper's framing, so probably sequence them after item 1 gives a first read on which branches
matter.
