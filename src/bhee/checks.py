"""Phase 1 checks on real data (period V supports, so nothing here looks at the test years).

    target   SVI against NUTS for the target step: same rows, same frozen prior; log scores on 2019-01..2020-02
    source   SVI against NUTS for the joint source model on a few districts per country: global means and spreads
    stable   total epidemic coefficient K. The local weights and the neighbour weights each sum to 1, so in incidence
             the weekly map has spectral radius K at most; K < 1 keeps recursive forecasts bounded. Reports, per country,
             the seasonal peak of K and the posterior probability that a new year's K exceeds 1.
Usage  PYTHONPATH=src python -m bhee.checks target --country PANAMA --horizon 1 --budget 12
"""
from __future__ import annotations

import argparse

import jax
import numpy as np
import pandas as pd

from bhee.data import ROOT, PanelRows, build_design
from bhee.inference import fit_nuts, fit_svi, transfer_prior
from bhee.model import SPECS, arrays, draws_mu
from bhee.run_phase1 import PERIODS
from bhee.scoring import score_rows, summarise

OUT = ROOT / "outputs/bhee/phase1/checks"


def summary(post: dict, names) -> pd.DataFrame:
    rows = []
    for k in names:
        if k in post:
            v = np.asarray(post[k]).reshape(len(post[k]), -1)
            rows += [{"param": f"{k}{i}", "mean": m, "sd": s} for i, (m, s) in enumerate(zip(v.mean(0), v.std(0)))]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("check", choices=("target", "source", "stable"))
    ap.add_argument("--country", default="PANAMA")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--budget", default="12")
    ap.add_argument("--model", default="country_us_y")
    ap.add_argument("--source_units", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--draws", type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c, spec, P = a.country.replace("_", " "), SPECS[a.model], PanelRows()
    t0, t1 = map(pd.Timestamp, PERIODS["V"])
    tag = f"{a.check}_{a.model}_h{a.horizon}"
    if a.check == "source":
        d = build_design(P.source(a.horizon, None, a.source_units, eval_start=t0))
        names = [f"{b}_{x}" for b in spec.blocks() for x in ("mean", "sd")] + ["tau_log_mean"] + \
                [f"ysd_{b}" for b in spec.year_blocks()]
        (s, si), (n, ni) = fit_svi(d, spec, steps=2500), fit_nuts(d, spec, warmup=a.warmup, draws=a.draws)
        r = summary(s, names).merge(summary(n, names), on="param", suffixes=("_svi", "_nuts"))
        print(len(d), si, ni)
    elif a.check == "target":
        prior = transfer_prior(fit_svi(build_design(P.source(a.horizon, c, 100, eval_start=t0)), spec, steps=2500)[0], spec)
        sup, ev = P.target(a.horizon, c, None if a.budget == "full" else int(a.budget), eval_start=t0, eval_end=t1)
        units = np.sort(pd.concat([sup["zone"], ev["zone"]]).unique())
        ds, de = build_design(sup, [c], units), build_design(ev, [c], units)
        names, res, par = [*spec.blocks(), "tau"], [], []
        for m, fit, kw in (("svi", fit_svi, {"steps": 1500, "n_draws": 600}),
                           ("nuts", fit_nuts, {"warmup": a.warmup, "draws": a.draws})):
            p, info = fit(ds, spec, prior, **kw)
            s = summarise(score_rows(ev, *draws_mu(p, arrays(de), spec)))
            res.append({"fit": m, "country": c, "budget": a.budget, "n_fit": len(sup),
                        **{k: s[k] for k in ("log_score", "crps", "cover50", "cover80", "cover95")}, **info})
            par.append(summary(p, names))
        print(pd.DataFrame(res).round(3).to_string())
        r = par[0].merge(par[1], on="param", suffixes=("_svi", "_nuts")).assign(country=c, budget=a.budget)
        pd.DataFrame(res).to_csv(OUT / f"{tag}_{c}_{a.budget}_scores.csv", index=False)
        tag += f"_{c}_{a.budget}"
    else:
        d = build_design(P.source(a.horizon, None, 100, eval_start=t0))
        p, _ = fit_svi(d, spec, steps=2500)
        w = 2 * np.pi * np.arange(52) / 52
        S = np.stack([np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)], 1)
        k = np.asarray(p["k"])[:, :, 0]
        lk = k[..., None] + (np.einsum("sck,wk->scw", np.asarray(p["g"]), S) if spec.epi_season else 0.0)
        dev = np.zeros(len(k))
        if "k" in spec.year_blocks():
            dev = np.asarray(p["ysd_k"]).reshape(-1) * np.asarray(jax.random.normal(jax.random.PRNGKey(0), (len(k),)))
        K = np.exp(lk + dev[:, None, None])
        r = pd.DataFrame({"country": d.countries, "K_mean_year": np.exp(lk).mean((0, 2)), "K_peak": np.exp(lk).max(2).mean(0),
                          "p_peak_above_1": (K.max(2) > 1).mean(0),
                          "p_year_product_above_1": (np.log(K).mean(2) > 0).mean(0)})
    r.to_csv(OUT / f"{tag}.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
