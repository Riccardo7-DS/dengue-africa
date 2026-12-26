"""Phase 1: the BH-EE baseline, leave-one-country-out, at each local-data budget.

For every target country, horizon and model: (1) fit the hierarchy on the other countries' labels known before the
first issue date, (2) freeze the global parameters, (3) update only the target's country and district parameters on its
last k months (k = 0: the transfer prior itself), (4) score the evaluation period.

Periods: V = 2019-01..2020-02 (model choice), B = 2022-2024 (test).
Budgets: months of local labels; "full" = every label since 2013. Model "endemic" uses no case inputs, so its k = 0 is
the strict zero-shot scenario; the other models at k = 0 are "parameter transfer" (recent cases are inputs).

Usage  PYTHONPATH=src python -m bhee.run_phase1 --horizon 1 --period B --models country_us --targets PERU --tag x
Output outputs/bhee/phase1/<period>/scores_<tag>.csv, rows_<tag>.parquet, params_<tag>.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bhee.data import ROOT, PanelRows, build_design
from bhee.inference import fit_nuts, fit_svi, sample_prior, transfer_prior
from bhee.model import SPECS, arrays, draws_mu
from bhee.scoring import score_rows, summarise

PERIODS = {"V": ("2019-01-01", "2020-02-29"), "B": ("2022-01-01", "2024-12-31")}
TARGETS = ("ARGENTINA", "BOLIVIA", "BRAZIL", "COLOMBIA", "MEXICO", "NICARAGUA", "PANAMA", "PARAGUAY", "PERU",
           "VENEZUELA")
KEEP = ["zone", "week", "admin1", "y", "truncated", "log_score", "pred", "crps", "lo80", "hi80", "lo95", "hi95", "pit"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--period", choices=PERIODS, default="B")
    ap.add_argument("--models", nargs="+", default=["country_us"], choices=SPECS)
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--budgets", nargs="+", default=["0", "1", "3", "6", "12", "21", "full"])
    ap.add_argument("--max_units", type=int, default=100, help="source districts per country")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--target_steps", type=int, default=1500)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nuts", action="store_true", help="NUTS for the target step (small countries)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/bhee/phase1")
    a = ap.parse_args()
    out = a.out / a.period
    out.mkdir(parents=True, exist_ok=True)
    t0, t1 = map(pd.Timestamp, PERIODS[a.period])
    P = PanelRows()
    scores, rows, params = [], [], []
    for target in [t.replace("_", " ") for t in a.targets]:
        src = build_design(P.source(a.horizon, target, a.max_units, a.seed, eval_start=t0))
        data = {}
        for b in a.budgets:
            sup, ev = P.target(a.horizon, target, None if b == "full" else int(b), eval_start=t0, eval_end=t1)
            data[b] = (sup, ev)
        if min(len(ev) for _, ev in data.values()) < 100:
            print(f"{target}: fewer than 100 evaluation rows, skipped", flush=True)
            continue
        for name in a.models:
            spec, t = SPECS[name], time.time()
            post, info = fit_svi(src, spec, steps=a.steps, seed=a.seed)
            prior = transfer_prior(post, spec)
            print(f"[h={a.horizon} {a.period}] {target} {name}: {len(src):,} source rows, "
                  f"{info['seconds']:.0f}s, loss change {info['loss_change']:.1e}", flush=True)
            for b, (sup, ev) in data.items():
                units = np.sort(pd.concat([sup["zone"], ev["zone"]]).unique())
                dev = build_design(ev, [target], units)
                fi = {}
                if len(sup):
                    dsup = build_design(sup, [target], units)
                    fit = fit_nuts if a.nuts else fit_svi
                    kw = {} if a.nuts else {"steps": a.target_steps, "n_draws": a.draws}
                    pt, fi = fit(dsup, spec, prior, seed=a.seed, **kw)
                else:
                    pt = sample_prior(dev, spec, prior, a.draws, a.seed)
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
