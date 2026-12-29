"""Phase A follow-up: is it the season prior that makes transferred forecasts bad with little data?

Rules fixed on 2026-12-29 after the block swaps and before these fits were scored. Models: attc_raw; seas_own (everything
learned from the other countries except the season, whose prior is narrow around no season); seas_narrow (narrow around the
other countries' mean season). Rival local-only: bhee.confirm.BEST. Choice on 2019-2021, budgets 1-6 months together:
seas_own replaces attc_raw if the 95% interval of its gain excludes zero in log score AND its CRPS is not worse. 2022-2024
is a check of the sign only: it was already used for the swaps. seas_own = seas_narrow means the width did it, not the mean.

Usage  PYTHONPATH=src python -m bhee.season_test  -> outputs/bhee/explain/season_test.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee.confirm import BEST
from bhee.explain import GROUPS, OUT, WEIGHT

BUDGETS = ("0", "1", "3", "6", "12", "full")
MODELS = ("attc_raw", "seas_own", "seas_narrow", "alone_q", "alone")
PAIRS = (("seas_own", "attc_raw"), ("seas_narrow", "attc_raw"), ("seas_own", "seas_narrow"), ("seas_own", "best"), ("attc_raw", "best"))
METRICS = ("log_score", "crps", "ae", "out95")


def load() -> pd.DataFrame:
    """Sums per cell, model and 8-week block."""
    out = []
    for p in WEIGHT:
        for h in (1, 4, 12):
            for m in MODELS:
                r = pd.read_parquet(OUT / p / f"rows_h{h}_{m}.parquet").assign(budget=lambda d: d["budget"].astype(str))
                r["ae"], r["out95"], r["n"] = (r["median"] - r["y"]).abs(), (np.abs(r["pit"] - 0.5) > 0.475).astype(float), 1.0
                r["block"] = (r["week"] - pd.Timestamp("2019-01-07")).dt.days // 56
                out.append(r.groupby(["country", "budget", "block"])[[*METRICS, "n"]].sum().reset_index().assign(period=p, horizon=h, model=m))
    d = pd.concat(out, ignore_index=True)
    best = d[d["model"] == d["budget"].map(BEST)].assign(model="best")
    return pd.concat([d[~d["model"].isin(["alone_q", "alone"])], best], ignore_index=True)


def cells(d: pd.DataFrame, n: int = 1000) -> dict:
    """(period, country, horizon, budget, model) -> [1 + n, metrics]: log score, -log crps, -log ae, share outside 95%."""
    out = {}
    for (p, c), q in d.groupby(["period", "country"]):
        bl = np.sort(q["block"].unique())
        W = np.vstack([np.ones(len(bl)), *(np.bincount(k, minlength=len(bl)) for k in np.random.default_rng(0).integers(0, len(bl), (n, len(bl))))])
        for k, g in q.groupby(["horizon", "budget", "model"]):
            s = W @ g.set_index("block")[[*METRICS, "n"]].reindex(bl, fill_value=0).to_numpy(float)
            m = s[:, :4] / np.maximum(s[:, 4:], 1)
            m[:, 1:3] = -np.log(np.maximum(m[:, 1:3], 1e-6))
            out[(p, c, *k)] = m
    return out


def main() -> None:
    v, rows = cells(load()), []
    for a, b in PAIRS:
        for g, ps in GROUPS.items():
            for lab, bs in (("1-6 months", ("1", "3", "6")), *((x, (x,)) for x in BUDGETS)):
                for c in (None, *sorted({k[1] for k in v})):
                    k = [x[:4] for x in v if x[4] == a and x[0] in ps and x[3] in bs and (c is None or x[1] == c) and (*x[:4], b) in v]
                    if not k or c and lab != "1-6 months":
                        continue
                    w = np.array([WEIGHT[x[0]] for x in k])
                    m = np.tensordot(w / w.sum(), np.stack([v[(*x, a)] - v[(*x, b)] for x in k]), 1)
                    rows += [{"model": a, "rival": b, "periods": g, "budget": lab, "country": c or "all", "metric": met, "est": m[0, j],
                              "lo": np.quantile(m[1:, j], 0.025), "hi": np.quantile(m[1:, j], 0.975)} for j, met in enumerate(METRICS)]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "season_test.csv", index=False)
    t["s"] = [f"{x:+.3f} [{a:+.3f},{b:+.3f}]" for x, a, b in zip(t["est"], t["lo"], t["hi"])]
    with pd.option_context("display.width", 250):
        print(t[t["country"] == "all"].pivot(index=["model", "rival", "budget"], columns=["periods", "metric"], values="s").to_string())
        print(t[(t["country"] != "all") & (t["metric"] != "ae")].pivot(index=["model", "rival", "country"], columns=["periods", "metric"], values="est").round(3).to_string())


if __name__ == "__main__":
    main()
