"""Phase D1: do districts that look unlike the source countries get worse forecasts?

Distance: bhee.transfer.distances (raw environment, 10 nearest districts of other countries). Forecasts: country_y and attc_raw without
local update (budget 0, where unfamiliarity should matter most) and with 12 months. Error per district over a period:
    level    |log((sum y + 1) / (sum predicted mean + 1))|
    rmsle    root mean squared error of log1p of the median forecast
    outside  share of weeks outside the 95% interval (by the randomised PIT)
Rank correlation between distance and error, given log population and log mean cases of the years before the period, inside
each country (30+ districts, else only reported between countries). Average over countries, horizons; 95% interval: provinces
resampled within countries. Rule fixed beforehand: D2 runs only if the interval of `level` or `outside` is above zero at
budget 0 on 2019-2021.

Usage  PYTHONPATH=src python -m bhee.ood  -> outputs/bhee/redo/explain/ood.csv, ood_countries.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee import redo
from bhee.data import PanelRows
from bhee.transfer import distances

OUT = redo.OUT / "explain"
ERRORS = ("level", "rmsle", "outside")
MIN_WEEKS, MIN_DISTRICTS = 8, 30


def district_errors(r: pd.DataFrame) -> pd.DataFrame:
    r = r.assign(se=(np.log1p(r["median"]) - np.log1p(r["y"])) ** 2, outside=(np.abs(r["pit"] - 0.5) > 0.475).astype(float))
    g = r.groupby("zone").agg(y=("y", "sum"), p=("pred", "sum"), se=("se", "mean"), outside=("outside", "mean"), n=("y", "size"))
    g = g[g["n"] >= MIN_WEEKS]
    return pd.DataFrame({"level": np.abs(np.log((g["y"] + 1) / (g["p"] + 1))), "rmsle": np.sqrt(g["se"]), "outside": g["outside"]})


def partial_rank(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> float:
    """Spearman correlation of x and y after removing the ranks of Z linearly."""
    rk = lambda v: pd.Series(v).rank().to_numpy(float)
    A = np.c_[np.ones(len(x)), *(rk(z) for z in Z.T)]
    e = [v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (rk(x), rk(y))]
    s = np.sqrt((e[0] ** 2).sum() * (e[1] ** 2).sum())
    return float((e[0] * e[1]).sum() / s) if s > 0 else 0.0


def main(n: int = 500) -> None:
    from bhee.run_phase1 import PERIODS
    P = PanelRows()
    z = P.panel.zones.set_index("zone")
    dist, rng, est, nat = distances(P.panel.zones), np.random.default_rng(0), [], []
    for p in PERIODS:
        old = P.rows(4)[P.rows(4)["week"] < PERIODS[p][0]].groupby("zone")["y"].mean()
        for h, m in ((h, m) for h in (1, 4, 12) for m in ("country_y", "attc_raw")):
            r = redo.rows(p, h, m)
            for (b, c), g in r.query("budget in ['0', '12']").groupby(["budget", "country"]):
                e = district_errors(g).assign(distance=dist, pop=np.log(z["population"]), old=np.log(old.reindex(z.index).fillna(old.min())),
                                              admin1=z["admin1"]).dropna()
                key = {"model": m, "period": p, "horizon": h, "budget": b, "country": c}
                nat.append({**key, "distance": e["distance"].mean(), **{k: e[k].mean() for k in ERRORS}, "districts": len(e)})
                if len(e) < MIN_DISTRICTS:
                    continue
                adm = [np.flatnonzero(e["admin1"].to_numpy() == a) for a in e["admin1"].unique()]
                for k in ERRORS:
                    f = lambda i: partial_rank(e["distance"].to_numpy()[i], e[k].to_numpy()[i], e[["pop", "old"]].to_numpy()[i])
                    v = [f(np.arange(len(e)))] + [f(np.concatenate([adm[j] for j in rng.integers(0, len(adm), len(adm))])) for _ in range(n)]
                    est.append({**key, "error": k, "districts": len(e), "draws": np.array(v)})
    d = pd.DataFrame(est)
    out = []
    for per, q in (("2019-2021", d[d["period"] != "B"]), ("2022-2024", d[d["period"] == "B"])):
        for (mod, b, k), g in q.groupby(["model", "budget", "error"]):
            c = {x: np.mean(np.stack(list(y["draws"])), 0) for x, y in g.groupby("country")}
            m = np.mean(list(c.values()), 0)
            out.append({"model": mod, "periods": per, "budget": b, "error": k, "r": m[0], "lo": np.quantile(m[1:], 0.025), "hi": np.quantile(m[1:], 0.975),
                        **{x: v[0] for x, v in c.items()}})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / "ood.csv", index=False)
    N = pd.DataFrame(nat)
    N.to_csv(OUT / "ood_countries.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string())
    for mod, q in N[N["budget"] == "0"].groupby("model"):
        m = q.groupby("country")[["distance", *ERRORS]].mean()
        print(mod, "\n", m.round(2).to_string(), "\n", m.corr(method="spearman").round(2).to_string())


if __name__ == "__main__":
    main()
