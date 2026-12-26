"""Phase 1 comparison on 2022-2024: BH-EE against T0, T1, V15 (raw and calibrated), EE2, EE2-P and EE3-P.

Every comparison is paired on identical district-weeks. V15 scores are the mean over its three seeds. "macro" gives
countries equal weight, "pooled" gives district-weeks equal weight. Intervals: paired bootstrap over Admin1 regions and,
separately, over 8-week blocks; the macro interval resamples blocks within each country (stratified), so it describes these
countries, not a population of countries.
Outbreak week: y above the district's 90th percentile of reported weeks 2013-2021 and >= 5 cases; alert: point forecast
(predictive mean) above the same threshold. The threshold uses past local counts even at budget 0: it defines the event,
and no model sees it.

Usage  PYTHONPATH=src python -m bhee.compare_phase1        -> outputs/bhee/phase1_v4/B/{metrics,differences,macro}.csv
       ... --main attc_raw --extra outputs/bhee/phase3/B --out outputs/bhee/phase3/B/compare_attc_raw   (Phase 3)
Only countries that the --main model covers enter its comparisons.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bhee.data import ROOT, PanelRows
from bhee.scoring import paired_bootstrap

B = ROOT / "outputs/bhee/phase1_v4/B"        # two-stage source fit, NUTS for small local budgets
KEY = ["horizon", "budget", "country"]
ROW = ["zone", "week"]


def thresholds(h: int) -> pd.Series:
    d = PanelRows().rows(h)
    d = d[(d["week"] >= "2013-01-01") & (d["week"] < "2022-01-01")]
    return d.groupby("zone")["y"].quantile(0.9)


def metrics(g: pd.DataFrame) -> pd.Series:
    y, p = g["y"].to_numpy(float), g["pred"].to_numpy(float)
    ev = (y > g["thr"].to_numpy()) & (y >= 5)
    al = (p > g["thr"].to_numpy()) & (p >= 5) & np.isfinite(g["thr"].to_numpy())
    ok = np.isfinite(g["thr"].to_numpy())
    tp = (ev & al).sum()
    return pd.Series({
        "n": len(g), "log_score": g["log_score"].mean(), "crps": g["crps"].mean(), "mae": np.abs(p - y).mean(), "mae_median": np.abs(g["median"] - y).mean(),
        "log_bias_median": np.log(max(g["median"].sum(), 1) / max(y.sum(), 1)),
        "rmse": np.sqrt(((p - y) ** 2).mean()), "rmsle": np.sqrt(((np.log1p(p) - np.log1p(y)) ** 2).mean()),
        "log_bias": np.log(p.sum() / max(y.sum(), 1)), "spearman": pd.Series(p).corr(pd.Series(y), method="spearman"),
        "pearson_log": np.corrcoef(np.log1p(p), np.log1p(y))[0, 1],
        "cover80": ((y >= g["lo80"]) & (y <= g["hi80"])).mean(), "cover95": ((y >= g["lo95"]) & (y <= g["hi95"])).mean(),
        "width80": (g["hi80"] - g["lo80"]).median(), "outbreak_precision": tp / max(al.sum(), 1),
        "outbreak_recall": tp / max(ev.sum(), 1), "false_alarm_rate": (al & ~ev).sum() / max((ok & ~ev).sum(), 1)})


def macro_interval(d: dict[str, pd.DataFrame], n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Equal-country mean difference, 8-week blocks resampled within each country."""
    rng, point, reps = np.random.default_rng(seed), [], []
    for g in d.values():
        _, ix = np.unique(g["block"], return_inverse=True)
        s, c = np.bincount(ix, g["diff"]), np.bincount(ix)
        k = rng.integers(0, len(s), (n, len(s)))
        point.append(g["diff"].mean())
        reps.append(s[k].sum(1) / c[k].sum(1))
    r = np.mean(reps, 0)
    return float(np.mean(point)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", default="country_y")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 4, 12])
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more folders with rows_h<h>_*.parquet")
    ap.add_argument("--out", type=Path, default=B)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    met, dif, mac = [], [], []
    for h in a.horizons:
        thr = thresholds(h)
        parts = [pd.read_parquet(ROOT / f"outputs/bhee/baselines_v2/rows_h{h}.parquet")]
        parts += [pd.read_parquet(f) for x in (B, *a.extra) for f in sorted(x.glob(f"rows_h{h}_*.parquet"))]
        cols = [*KEY, "model", *ROW, "admin1", "y", "log_score", "crps", "pred", "median", "lo80", "hi80", "lo95", "hi95"]
        d = pd.concat([p[[c for c in cols if c in p]] for p in parts], ignore_index=True)
        d["budget"] = d["budget"].astype(str)
        if d.duplicated([*KEY, "model", *ROW]).any():
            raise ValueError("a model has more than one row per district-week")
        d["thr"] = d["zone"].map(thr)
        for k, g in d.groupby([*KEY, "model"], sort=False):
            met.append({**dict(zip([*KEY, "model"], k)), **metrics(g)})
        # one V15 score per row: mean over seeds
        seed = d["model"].str.startswith("V15_s")
        v = d[seed].groupby([*KEY, *ROW], as_index=False).agg(log_score=("log_score", "mean"), crps=("crps", "mean"))
        rest = d.loc[~seed, [*KEY, "model", *ROW, "admin1", "log_score", "crps"]]
        for (hh, b), g in rest.groupby(["horizon", "budget"]):
            m = g[g["model"] == a.main]
            refs = {n: x for n, x in g.groupby("model") if n != a.main}
            refs["V15"] = v[v["budget"] == b]
            for name, r in refs.items():
                e = m.merge(r[["country", *ROW, "log_score", "crps"]], on=["country", *ROW], suffixes=("", "_ref"))
                if e.empty:
                    continue
                e["admin1"] = e["admin1"].fillna(-e["zone"])
                e["block"] = (e["week"] - pd.Timestamp("2022-01-03")).dt.days // 56
                for metric, sign in (("log_score", 1), ("crps", -1)):
                    e["diff"] = sign * (e[metric] - e[f"{metric}_ref"])        # positive: BH-EE better
                    per = dict(tuple(e.groupby("country")))
                    for c, x in per.items():
                        _, l1, u1 = paired_bootstrap(x["diff"], np.zeros(len(x)), x["admin1"])
                        p, l2, u2 = paired_bootstrap(x["diff"], np.zeros(len(x)), x["block"])
                        dif.append({"horizon": hh, "budget": b, "country": c, "reference": name, "metric": metric, "n": len(x),
                                    "diff": p, "lo_region": l1, "hi_region": u1, "lo_block": l2, "hi_block": u2})
                    p, lo, hi = macro_interval(per)
                    mac.append({"horizon": hh, "budget": b, "reference": name, "metric": metric, "countries": len(per),
                                "macro": p, "lo": lo, "hi": hi, "median": np.median([x["diff"].mean() for x in per.values()]),
                                "pooled": e["diff"].mean(), "wins": sum(x["diff"].mean() > 0 for x in per.values())})
    pd.DataFrame(met).to_csv(a.out / "metrics.csv", index=False)
    pd.DataFrame(dif).to_csv(a.out / "differences.csv", index=False)
    mac = pd.DataFrame(mac)
    mac.to_csv(a.out / "macro.csv", index=False)
    print(mac[mac["metric"] == "log_score"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
