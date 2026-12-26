# Candidate independent validation sources: Africa and Asia

Scouting done 2026-12-23, before any data collection.

**Target:** subnational (ideally Admin2), weekly, at least a few months long, and not already in OpenDengue V1.4 at that resolution.

**"Independent"** means not part of the OpenDengue compilation at that space-time resolution. Most candidates come from the same national surveillance systems that feed OpenDengue's national totals. So subnational patterns are new information, but national totals are not an independent check.

## 0. What OpenDengue V1.4 already holds (computed from `data/opendengue_V1_4/raw/Spatial_extract_V1_4.csv`)

- **Africa:** Admin0 only, mostly monthly, mostly 2023–2026 (WHO). Weekly Admin0 exists only for a few outbreak years (CIV 2023, STP 2023, SEN 2018–23, SDN, REU 2006–21, ETH 2013–14). **Any subnational African series is new.**
- **Asia, sub-annual Admin2 already present:**

| Country | Data | Years | Units |
|---|---|---|---|
| Taiwan | weekly | 1997–2024 | 274 |
| Nepal | monthly | 2022–24 | 77 |
| Pakistan | weekly | 2021–22 | 39 |
| Philippines (Tycho) | monthly | 1994–2010 | 65 |

  These are not independent.
- **Asia, Admin1 sub-annual present:** THA (monthly to 2024, weekly 2025), IDN (monthly to 2024), VNM/KHM/LAO/MYS (Tycho, to 2010), SAU, JPN.
- **Admin0 weekly only:** Sri Lanka (2010–22), Philippines (2013–23), Vietnam, Malaysia, Singapore. Their subnational data would be new.

## 1. Asia: open now, samples downloaded and checked

### A1. Sri Lanka, district × week, 2007 to week 37 of 2026 (best candidate)

- **Source:** Epidemiology Unit Weekly Epidemiological Report (WER), compiled in the R package [`denguedatahub`](https://github.com/thiyangt/denguedatahub) (`srilanka_weekly_data`). The package also has a WER PDF scraper (`download_pdfwer_srilanka`, `convert_srilanka_wer_to_tidy`), so later weeks can be added.
- **Sample check:**
  - 26,753 rows across 26 units: the 25 districts plus Kalmunai, an RDHS split of Ampara that must be merged into Ampara for GADM/GAUL Admin2.
  - Every year 2007–2025 is complete (52 or 53 weeks × 26 units, 0 NaN).
  - Explicit zeros: 1–40% zero weeks per year.
  - Large epidemic contrast: 2017 has 175K cases, 2021 has 20K.
- **Admin level:** districts are GAUL/GADM Admin2.
- **ESA CHANGE:** [repo](https://github.com/ESA-CHANGE/CCI-Health-ENSO-driven-diseases-Sri-Lanka) (code only) and data on [Zenodo 22556274](https://zenodo.org/records/22556274) (CC BY 4.0, Liyanage & Rocklöv, ESA grant 4000149181/25/I-LR).
  - `data_Case_6.csv`: 25 districts × month, 2007–2025, dengue and leptospirosis, plus ONI/DMI, rainfall and NDVI. Source: Epidemiology Unit.
  - `covariate_matrix_Full.csv`: district land-cover classes, settlement index (HSI), soil moisture, NDVI.
- **CHANGE quality check against the WER weekly series summed to months:**
  - Matched district-months correlate well: Pearson r = 0.94 on log1p counts. Annual ratios are 0.92–1.03 in normal years.
  - **2019 and 2021 are corrupted.** All 25 districts' 2019 and 2021 annual totals equal their 2015 totals exactly; the national figure is 23,010 in all three years. 2019 was a large year (WER 94,780) and is badly under-counted.
  - **Missing districts:** Anuradhapura, Monaragala and Nuwara Eliya are missing in some or all of 2022–25.
  - Population is constant over time.
  - **Use:** the WER weekly series as the case source. CHANGE is useful only for its covariates and as a cross-check, outside 2019 and 2021.
  - Worth telling the authors about the duplication.
- **What CHANGE could still add:** the finer MOH-division level (around 350 units, Admin3-like), on request to Liyanage or the National Dengue Control Unit.

### A2. Philippines, province / highly-urbanised city × week, 2016–2020

- **Source:** Cirrolytix / Project AEDES, scraped from DOH reports. Available on [HDX](https://data.humdata.org/dataset/philippine-dengue-cases-and-deaths) (CC BY), and the same table is in `denguedatahub::philippines_daily_data`.
- **Sample check:**
  - 126 units in 17 regions, weekly with 7-day spacing.
  - 2016–2020 are complete (51–53 weeks each); 2021 has only 2 weeks.
- **Admin level:** provinces are GADM Admin2. Highly urbanised cities are separate units and must be mapped to their parent province or to city polygons.
- **Quality warning:** the columns appear swapped in some rows. For example, Valenzuela 2020 shows 0 cases and 15–19 "killed". A sanity filter is needed (deaths ≤ cases; compare with the national weekly series).

### A3. Philippines, 12 cities × week, 2008–2022 (Project CCHAIN)

- **Source:** [HDX `project-cchain`](https://data.humdata.org/dataset/project-cchain) (CC BY 4.0), PIDSR-DOH city-weekly data.
- **Sample check:** `disease_pidsr_totals.csv` has 780 weeks for each of 12 cities, with explicit zeros.
- **Cities:** Dagupan, Palayan, Navotas, Mandaluyong, Muntinlupa, Legazpi, Iloilo, Mandaue, Tacloban, Zamboanga, Cagayan de Oro, Davao.
- **Admin level:** cities are Admin3 (city/municipality, `adm3_pcode`), smaller than one patch in some cases.
- **Extras:** barangay-level disaggregation exists (`disease_lgu_disaggregated_totals.csv`), plus matched covariates.

## 2. Asia: exists, needs a request or scraping

| Country | Unit / time | Status |
|---|---|---|
| Vietnam | 667 districts × month, 1998–2021 (Gibb et al. 2023, Nat Commun) | [Repo](https://github.com/rorygibb/dengue_vietnam_ms) publishes 4 provinces (62 districts) openly, sampled OK. The rest is on request. Monthly, not weekly. |
| Thailand | district (amphoe) × week, R.506 | DDC open-data portal `ddc11dengue` seems to have district and week fields, but it timed out from here and from the fetcher. The BUU mirror is restricted to GFID researchers. To try from another network. |
| Bangladesh | district × day (DGHS daily press releases, 2019–) | Open datasets are division-level only (8 units, Mendeley). District data needs PDF/HTML scraping. |
| Malaysia | locality / parliament seat | data.gov.my archive (KL 2014) and iDengue via outbreak.my `history.json` (third party). Not verified. |
| Indonesia | kabupaten | MoH-restricted; HDX has province × year only. |

## 3. Africa: nothing open at Admin2 × week found

Everything subnational is behind a request, in PDFs, or cumulative.

| Country | What exists | Resolution | Access |
|---|---|---|---|
| Burkina Faso | 70 health districts. Weekly telegram reporting upstream; monthly 2016–2025 used in papers. 2023 epidemic: ~144K cases. | district × week (upstream) / month (papers) | ENDOS-BF / SNIS (DHIS2) on request. Paper supplements are annual (2016–19) or cluster flags only (2020–25). **Most valuable African target.** |
| Réunion (FR) | SpF/ARS bulletins with commune maps and weekly curves; big 2018–2021 epidemic | 24 communes × week | PDF bulletins only; tables on request from SpF Océan Indien. Weekly feedback stopped July 2024. |
| Mali | 2023–24 outbreak, mostly Bamako, analysed by district | district × week (DHIS2) | Request to DGSHP; ResearchGate paper. |
| Sudan | 2019 Kassala outbreak by locality (HDX) | Admin2, **cumulative only** | Open, but no time axis. |
| São Tomé | 2022–24 outbreak, 7 districts | district × cumulative; weekly in preprint | Authors / MoH. |
| Senegal, Côte d'Ivoire | district tables in WHO AFRO sitreps (snapshots) | district × snapshot | PDFs. |

## 3b. Broadened criteria: monthly, Admin1 or Admin0 (added 2026-12-23)

**Admin0 caveat:** the African Admin0 alternatives to OpenDengue (Africa CDC weekly reports, ECDC monthly overview, WHO AFRO bulletins) re-aggregate the same national reports that OpenDengue's WHO rows come from. They can extend time coverage, but they are **not independent**. National ministry bulletins are the only Admin0 sources worth adding, and only for years OpenDengue lacks.

| Country | Unit / time | Years | Access | Status vs OpenDengue V1.4 |
|---|---|---|---|---|
| **Burkina Faso** | **13 health regions × week**: suspected, probable, deaths, weekly and cumulative; district map as image only | 2021–2023+ in each bulletin | Ministry of Health weekly "Situation épidémiologique" PDFs. S45 2023 checked: the table has 13 regions. The archive is on sante.gov.bf; copies are on burkina24.com. | New: OpenDengue has Admin0 only. **Best African Admin1 weekly lead.** Needs PDF scraping. |
| Cabo Verde | island / municipality × week (2023–25 epidemic, 26.9K suspected cases) | 2023–2025 | INSP dengue bulletins (`insp.gov.cv/boletim-da-dengue/` gave 404 from here); IFRC DREF reports | New (OpenDengue has Admin0). Small islands, few patches. |
| Réunion / Mayotte | island × week (Admin0/1); commune maps | 2022–2026 | SpF weekly regional bulletins (PDF) | OpenDengue has REU weekly 2006–21, so this extends 2022+. |
| Bangladesh | 8 divisions × day (2022–24) and × month (2020–25) | 2020–2025 | Mendeley `z5mvwrfgsz` (daily) and `cgwjshkx5k` (monthly), open | New Admin1 (OpenDengue has Admin0 monthly). Lab-confirmed hospital admissions. |
| Yemen | governorate × week (eIDEWS) | ~2013–2018 bulletins; annual reports 2013–16 | WHO EMRO PDFs, GHDx | New Admin1 (OpenDengue has Admin0 weekly). Conflict-affected coverage. |
| Sudan | state × week / cumulative | 2022–2025 | FMoH via WHO EMRO bulletins, news | New Admin1; patchy, mostly cumulative. |
| Kenya | county / sub-county (Garissa, Wajir) × week | 2026 | WHO AFRO Kenya weekly bulletins (PDF) | New; one outbreak, few units. |
| Malaysia | state × week (DHF) | archive (≈2010–15) | data.gov.my archive CSV (unreachable from here) | OpenDengue has Admin1 yearly/monthly to 2010. |
| China | province × month | 2005–2023 | Public Health Science Data Center (registration) | OpenDengue has Admin1 monthly to 2009. |
| Vietnam | district × month | 1998–2021 | 4 provinces open, rest on request | New Admin2 monthly. |

## 4. Recommended order

1. **Sri Lanka district-weekly**: open, complete, long, explicit zeros, Admin2. It would be the primary independent test.
2. **Philippines province-weekly 2016–20**, after cleaning, plus **CCHAIN** cities as a city-scale check.
3. **Vietnam** 62-district monthly subset now; request the full 667 districts.
4. **Burkina Faso 13 regions × week**, scraped from the ministry bulletins. This is the African test that needs no request.
5. **Bangladesh divisions** (monthly 2020–25, daily 2022–24), open Admin1.
6. **Africa via requests**: Burkina Faso districts (ENDOS-BF), Réunion (SpF), Mali, Cabo Verde (INSP).
7. **Thailand DDC**: retry from another network.

## 5. Collection status (2026-12-23)

The user approved all sources except China, where surveillance is dense enough that an environmental model adds little.

**Layout:**
- **Code:** `scripts/external_validation/`
  - `download_open_sources.py`: downloads; writes `data/external_validation/MANIFEST.csv` (URL, sha256, bytes, time).
  - `build_tidy.py`: raw → tidy.
  - `parse_bfa_bulletins.py`: Burkina Faso PDF tables.
- **Data:** `data/external_validation/raw/<source>/` (untouched) and `data/external_validation/tidy/<name>.csv`.
- **Tidy columns:** `source, iso3, adm_level, unit_name, unit_code, parent_name, t_res, period_start, period_end, cases, deaths, case_definition, qc_flag`. Rows are never dropped; filter on `qc_flag`.

| Tidy file | Units | Period | Rows | QC notes |
|---|---|---|---|---|
| `lka_wer_weekly.csv` | 25 districts (Kalmunai merged into Ampara) | 2006-12 to 2026-09, weekly | 25,724 | 2 weeks in 2009 have 5- or 8-day spans (flagged) |
| `lka_change_monthly.csv` | 25 districts | 2007–2025, monthly | 5,604 | 2019 and 2021 flagged `annual_total_duplicates_2015`; some district-years missing 2022–25 |
| `phl_province_weekly.csv` | 126 provinces / highly urbanised cities | 2016-01 to 2021-01, weekly | 32,701 | 19 weeks flagged `unreliable_week_cumulative_differencing` (see below) |
| `phl_cchain_city_weekly.csv` | 12 cities (Admin3) | 2008–2022, weekly | 9,360 | clean |
| `vnm_district_monthly.csv` | 62 districts in 4 provinces | 1998-05 to 2021-04, monthly | 17,112 | 676 rows before Gibb's `year_useable_from` |
| `bgd_division_daily.csv` | 8 divisions | 2022–2024, daily | 8,768 | annual totals match DGHS (2023: 321,209 vs 321,179 official) |
| `bgd_division_monthly.csv` | 8 divisions | 2020–2025, monthly | 576 | consistent with daily file (2023: 323,971) |
| `bfa_region_bulletins.csv` | 13 regions + total | weeks 21–24 of 2022, week 45 of 2023 (week + cumulative) | 70 | regions sum to total in all 5 bulletins |

**Philippines artefact:** in Sep–Nov 2016, 2017 and 2020, every other week has national totals about 10× below its neighbours (e.g. 1,309 / 138 / 1,269 / 148), with deaths > cases in most units. Swapping the columns does not fix it. It is probably an artefact of differencing cumulative reports. Drop those weeks, or score at monthly level.

**Not collected, and why:**
- **Burkina Faso weekly series:** only 5 bulletins are public. INSP's WordPress media library holds 4; the ministry site (`sante.gov.bf`) returns 500/404 for its bulletin PDFs. A full region × week (or district × week) series needs a request to the ministry's surveillance directorate (DPSP) or ENDOS-BF.
- **Réunion / Mayotte:** SpF bulletins follow `sites/default/files/YYYY-MM/bullreg_la_reunion_YYYYMMDD.pdf`, but dengue counts are mostly in chart images, and weekly dengue feedback stopped in July 2024. Request the series from SpF Océan Indien.
- **Cabo Verde:** the INSP dengue bulletin page returns 404. Request from INSP.
- **Yemen, Sudan, Kenya:** one-off PDF snapshots; each needs its own scraper. Not done yet.
- **Malaysia (data.gov.my archive) and Thailand (DDC open data):** both time out from this network and from the web fetcher.
- **China:** excluded by the user.

## Sample files (session scratch, not durable)

- `/tmp/claude-2015/s/800537336232/scratchpad/dl_ddh/` (Sri Lanka and Philippines `.rda` files)
- `/tmp/claude-2015/s/800537336232/scratchpad/dl_hdx/pidsr.csv` (CCHAIN)
- `/tmp/claude-2015/s/800537336232/scratchpad/dl_vn/vn.csv` (Vietnam)
- `/tmp/claude-2015/s/800537336232/scratchpad/dl_change/` (CHANGE Zenodo CSVs)
- `/tmp/claude-2015/s/800537336232/scratchpad/dl_bf2/s45.pdf` (Burkina Faso bulletin, week 45 of 2023)
