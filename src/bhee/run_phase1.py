"""Phase 1: the BH-EE baseline, leave-one-country-out, at each local-data budget.

Source model, two stages (default): each source country is fitted alone under a weak prior, then the country estimates of
all countries but the target are pooled by MCMC. "joint" is the single variational fit of all sources; checks.py shows
that it understates the spread between countries, so it is kept only to reproduce the first runs.

For every target country, horizon and model: (1) fit the hierarchy on the other countries' labels known before the
first issue date, (2) freeze the global parameters, (3) update only the target's country and district parameters (NUTS up to NUTS_ROWS local rows, else SVI) on its
last k months (k = 0: the transfer prior itself), (4) score the evaluation period.

Periods: V = 2019-01..2020-02 and A = 2020-03..2021-12 (model choice), B = 2022-2024 (test).
Budgets: months of local labels; "full" = every label since 2013. Model "endemic" uses no case inputs, so its k = 0 is
the strict zero-shot scenario; the other models at k = 0 are "parameter transfer" (recent cases are inputs).

Usage  PYTHONPATH=src python -m bhee.run_phase1 --horizon 1 --period B --models country_us --targets PERU --tag x
Output outputs/bhee/phase1_v4/<period>/scores_<tag>.csv, rows_<tag>.parquet, params_<tag>.csv
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bhee.covariates import attention, past, static, weather
from bhee.data import ROOT, PanelRows, build_design
from bhee.inference import (alone_prior, season_prior, fit_nuts, fit_source_country, fit_svi, pool_countries, sample_prior,
                            transfer_prior, wide_prior)
from bhee.model import SPECS as MODELS, arrays, draws_mu
from bhee.scoring import score_rows, summarise
from bhee.slopes import climate

PERIODS = {"V": ("2019-01-01", "2020-02-29"), "A": ("2020-03-01", "2021-12-31"), "B": ("2022-01-01", "2024-12-31")}
TARGETS = ("ARGENTINA", "BOLIVIA", "BRAZIL", "COLOMBIA", "MEXICO", "NICARAGUA", "PANAMA", "PARAGUAY", "PERU",
           "VENEZUELA")
NUTS_ROWS = 4000
MAX_RHAT = 1.05
KEEP = ["zone", "week", "admin1", "y", "truncated", "log_score", "pred", "median", "crps", "lo80", "hi80", "lo95", "hi95", "pit"]


def design(P: PanelRows, d: pd.DataFrame, spec, countries=None, units=None):
    """Design with the covariates that `spec` uses."""
    x = None
    if spec.weather:
        x = weather(P, d) if spec.weather_src == "month" else attention(spec.weather_src, d)
        if spec.weather_src2:
            f = past if spec.weather_src2.startswith("hist") else attention
            x = np.hstack([x, f(spec.weather_src2, d)])
    return build_design(d, countries, units, x=x, static=static(spec.static) if spec.static else None)


def save_draws(path: Path, pt: dict, spec, n_fit: int) -> None:
    """Country parameters and year spreads per draw; enough for draws_mu if the model has no district effects."""
    keep = [*spec.blocks(), *(f"ysd_{b}" for b in spec.year_blocks())]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, n_fit=n_fit, **{k: np.asarray(pt[k], np.float32) for k in keep})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--period", choices=PERIODS, default="B")
    ap.add_argument("--models", nargs="+", default=["country_us"], choices=MODELS)
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--budgets", nargs="+", default=["0", "1", "3", "6", "12", "21", "full"])
    ap.add_argument("--source", choices=("two_stage", "joint"), default="two_stage")
    ap.add_argument("--max_units", type=int, default=300, help="source districts per country")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--target_steps", type=int, default=1500)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nuts_rows", type=int, default=NUTS_ROWS, help="NUTS for the target step up to this many local rows, "
                    "SVI above; the variational fit is too narrow in the tails when local data are few")
    ap.add_argument("--save_draws", action="store_true", help="also write the parameter draws of every target fit to "
                    "<out>/<period>/draws_<tag>/<country>_<model>_<budget>.npz (bhee.decompose)")
    ap.add_argument("--missing", choices=("skip", "zero"), default="skip", help="missing weeks in the recent-cases terms: left "
                    "out, or counted as zero as in all runs before 2026-12-30")
    ap.add_argument("--weather", default="attc_raw", help="file that models with weather_src attc_raw read: attc_raw (00 UTC values), "
                    "attc_daily (bhee.era5_daily)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/bhee/phase1_v4")
    a = ap.parse_args()
    SPECS = {k: replace(s, weather_src=a.weather) if s.weather_src == "attc_raw" else s for k, s in MODELS.items()}
    out = a.out / a.period
    out.mkdir(parents=True, exist_ok=True)
    t0, t1 = map(pd.Timestamp, PERIODS[a.period])
    P = PanelRows(missing=a.missing)
    if a.missing == "skip" and any(SPECS[m].last_year for m in a.models):
        raise SystemExit("the last-year term still counts missing weeks as zero")
    scores, rows, params, stage1 = [], [], [], {}
    if a.source == "two_stage":
        src = P.source(a.horizon, None, a.max_units, a.seed, eval_start=t0)
        for name in (m for m in a.models if not SPECS[m].local):
            t = time.time()
            for c, g in src.groupby("country"):
                stage1[name, c], info = fit_source_country(design(P, g.reset_index(drop=True), SPECS[name]), SPECS[name], a.steps, a.seed)
                if abs(info["loss_change"]) > 0.005:
                    print(f"note: {name} {c} source fit still moving, loss change {info['loss_change']:.1e}", flush=True)
            print(f"[h={a.horizon} {a.period}] {name}: {len(src):,} source rows, {time.time() - t:.0f}s", flush=True)
    for target in [t.replace("_", " ") for t in a.targets]:
        data = {}
        for b in a.budgets:
            sup, ev = P.target(a.horizon, target, None if b == "full" else int(b), eval_start=t0, eval_end=t1)
            data[b] = (sup, ev)
        if min(len(ev) for _, ev in data.values()) < 100:
            print(f"{target}: fewer than 100 evaluation rows, skipped", flush=True)
            continue
        for name in a.models:
            spec, t = SPECS[name], time.time()
            if (spec.static not in ("", "env", "shuffled") or spec.weather and not spec.weather_src.startswith(("month", "att_raw", "attc_raw", "attc_daily", "dec_", "rp"))) and target == "BRAZIL":
                raise SystemExit("Brazil cannot be a target of the embedding models: the encoders and the PCA saw it")
            if spec.local:
                prior, info = alone_prior(spec), "target country alone"
            elif a.source == "two_stage":
                src_c = [c for (m, c) in stage1 if m == name and c != target]
                clim = (climate(src_c), climate([target])[0]) if spec.climate else None
                prior, q = pool_countries([stage1[name, c] for c in src_c], spec, a.seed, climate=clim)
                if spec.slopes == "fixed":
                    prior["we_sd"] = np.full_like(prior["we_sd"], 1e-3)
                elif spec.slopes == "local":
                    prior |= {k: v for k, v in wide_prior(spec).items() if k in ("we_mean", "we_sd")}
                if spec.season:
                    prior |= season_prior(spec)
                if spec.static_fixed:
                    prior["wz_sd"] = np.full_like(prior["wz_sd"], 1e-3)
                info = f"pooled, {q['divergences']} divergences, R-hat {q['max_rhat']:.3f}"
            else:
                post, i = fit_svi(design(P, P.source(a.horizon, target, a.max_units, a.seed, eval_start=t0), spec), spec,
                                  steps=a.steps, seed=a.seed)
                prior, info = transfer_prior(post, spec), f"joint, loss change {i['loss_change']:.1e}"
            print(f"[h={a.horizon} {a.period}] {target} {name}: {info}", flush=True)
            for b, (sup, ev) in data.items():
                units = np.sort(pd.concat([sup["zone"], ev["zone"]]).unique())
                dev = design(P, ev, spec, [target], units)
                fi = {}
                if len(sup):
                    dsup = design(P, sup, spec, [target], units)
                    nuts = len(sup) <= a.nuts_rows
                    fit, kw = (fit_nuts, {}) if nuts else (fit_svi, {"steps": a.target_steps, "n_draws": a.draws})
                    pt, fi = fit(dsup, spec, prior, seed=a.seed, **kw)
                    if nuts and fi["max_rhat"] > MAX_RHAT:          # a stuck chain: longer run from the variational fit
                        start, _ = fit_svi(dsup, spec, prior, seed=a.seed, steps=a.target_steps, n_draws=a.draws)
                        old, (pt, fi) = fi["max_rhat"], fit_nuts(dsup, spec, prior, 1500, 1000, seed=a.seed, start=start)
                        print(f"   refit {target} budget {b}: R-hat {old:.2f} -> {fi['max_rhat']:.3f}", flush=True)
                else:
                    pt = sample_prior(dev, spec, prior, a.draws, a.seed)
                if a.save_draws:
                    save_draws(out / f"draws_{a.tag}" / f"{target.replace(' ', '_')}_{name}_{b}.npz", pt, spec, len(sup))
                r = score_rows(ev, *draws_mu(pt, arrays(dev), spec), seed=a.seed)
                key = {"horizon": a.horizon, "period": a.period, "country": target, "model": name, "budget": b}
                scores.append({**key, "n_fit": len(sup), **summarise(r), **{f"fit_{k}": v for k, v in fi.items()}})
                rows.append(r[KEEP].assign(**key))
                for k in (*spec.blocks(), "tau", *(f"ysd_{b}" for b in spec.year_blocks())):
                    if k in pt:
                        v = np.asarray(pt[k]).reshape(len(pt[k]), -1)
                        params += [{**key, "param": f"{k}{i}", "mean": m, "sd": s}
                                   for i, (m, s) in enumerate(zip(v.mean(0), v.std(0)))]
            print("   " + "  ".join(f"{s['budget']}:{s['log_score']:.3f}" for s in scores[-len(data):])
                  + f"   ({time.time() - t:.0f}s)", flush=True)
        pd.DataFrame(scores).to_csv(out / f"scores_{a.tag}.csv", index=False)
        pd.DataFrame(params).to_csv(out / f"params_{a.tag}.csv", index=False)
        pd.concat(rows).to_parquet(out / f"rows_{a.tag}.parquet", index=False)


if __name__ == "__main__":
    main()
