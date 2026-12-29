"""Phase A: can it be known beforehand where learning from other countries helps?

Outcome per country, period, horizon and budget (1-12 months): gain of attc_raw over the best local-only width (bhee.confirm)
in log score, and in CRPS as log(CRPS local / CRPS global). Predictors, fixed on 2026-12-29 before they were related to
the gains; each uses only what is known at the first issue date:
    positive_only   the source reports positive weeks only (0 or 1)
    season          largest monthly mean of the national series over its average month, all years before the period
    yearly          coefficient of variation of the yearly national totals
    distance        mean environmental distance of the country's districts to the 10 nearest districts of other countries
                    (raw environment, not centred by country, equal weight per block)
    rows            log1p of the number of local rows (negative sign expected)
    evidence        mean log predictive density of the local rows under the prior from other countries minus that under
                    the generic prior, before any update; 0 without local rows
The season was seen to go with the gain before this was written, so it is a lead and not a test.
Evaluation: the gain of a cell is regressed on one predictor (plus horizon and budget means) with one country left out, all
its periods included. Reported: rank correlation over countries, error of the predicted country gain against the mean of the
other countries, and the gain of the policy "global if predicted > 0, else local" against always global. The p value
permutes the predictor between countries.

Usage  PYTHONPATH=src python -m bhee.transfer      (after run_phase1 --save_draws into outputs/bhee/explain)
Output outputs/bhee/explain/{transfer_cells,transfer_rule}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bhee.confirm import BEST, SHORT
from bhee.data import CACHE, ROOT, PanelRows

OUT = ROOT / "outputs/bhee/explain"
PREDICTORS = ("positive_only", "season", "yearly", "distance", "rows", "evidence")
CELL = ["country", "period", "horizon", "budget"]


def environment(zones: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(values, zone codes) of the raw environment, every column scaled over all districts, every block of equal weight."""
    e = pd.read_parquet(CACHE / "environment_raw.parquet").reindex(zones["zone"]).dropna()
    e = (e - e.mean()) / e.std()
    e = e.loc[:, e.notna().all()]
    block = e.columns.str.rsplit("_", n=1).str[0]
    return e.to_numpy() / np.sqrt(pd.Series(block).map(pd.Series(block).value_counts()).to_numpy()), e.index.to_numpy()


def distances(zones: pd.DataFrame, k: int = 10) -> pd.Series:
    """Per district: mean distance to its k nearest districts of other countries."""
    x, z = environment(zones)
    c = zones.set_index("zone")["country"].reindex(z).to_numpy(str)
    out = np.empty(len(z))
    for t in np.unique(c):
        out[c == t] = cKDTree(x[c != t]).query(x[c == t], k=k)[0].mean(1)
    return pd.Series(out, index=z, name="distance")


def national(d: pd.DataFrame, before: pd.Timestamp) -> dict:
    """d: rows of one country."""
    w = d[d["week"] < before].groupby("week")["y"].sum()
    m = w.groupby(w.index.month).mean()
    y = w.groupby(w.index.year).sum()
    return {"season": m.max() / m.mean(), "yearly": y.std() / y.mean()}


def leave_one_out(t: pd.DataFrame, x: str, y: str = "gain") -> pd.Series:
    """Predicted gain of every cell from the other countries' cells: slope on x after removing horizon-budget means."""
    out = pd.Series(np.nan, index=t.index)
    k = ["horizon", "budget"]
    for c in t["country"].unique():
        o, i = t[t["country"] != c], t["country"] == c
        mx, my = o[x].mean(), o.groupby(k)[y].mean()
        dx, dy = o[x] - o.groupby(k)[x].transform("mean"), o[y] - o.groupby(k)[y].transform("mean")
        slope = (dx * dy).sum() / max((dx ** 2).sum(), 1e-12)
        out[i] = pd.MultiIndex.from_frame(t.loc[i, k]).map(my).to_numpy(float) + slope * (t.loc[i, x] - mx)
    return out


def rule(t: pd.DataFrame, x: str, y: str = "gain", n: int = 300, seed: int = 0) -> dict:
    """Skill of one predictor over countries (equal weight)."""
    def skill(d):
        p = leave_one_out(d, x, y)
        g = d.assign(p=p).groupby("country")[["p", y]].mean()
        return p, np.sqrt(((g["p"] - g[y]) ** 2).mean())
    p, err = skill(t)
    mean = t.assign(one=0.0)
    e0 = np.sqrt(((leave_one_out(mean, "one", y).groupby(t["country"]).mean() - t.groupby("country")[y].mean()) ** 2).mean())
    g = t.groupby("country")[[x, y]].mean()
    r, cs = np.random.default_rng(seed), np.sort(t["country"].unique())
    v = t.set_index(CELL)[x]
    worse = []
    for _ in range(n):
        s = dict(zip(cs, r.permutation(cs)))
        q = v.reindex(pd.MultiIndex.from_frame(t[CELL].assign(country=t["country"].map(s)))).to_numpy()
        worse.append(skill(t.assign(**{x: np.where(np.isfinite(q), q, t[x].mean())}))[1])
    pol = np.where(p > 0, t[y], 0.0)
    m = lambda a: pd.Series(np.asarray(a), index=t.index).groupby(t["country"]).mean().mean()
    return {"predictor": x, "outcome": y, "spearman": g[x].corr(g[y], method="spearman"), "error": err, "error_mean_only": e0,
            "p": (1 + np.sum(np.array(worse) <= err)) / (n + 1), "always_global": m(t[y]), "policy": m(pol),
            "oracle": m(t.groupby("country")[y].transform("mean").gt(0) * t[y]), "local_chosen": float((p <= 0).mean())}


def evidence(P: PanelRows, h: int, c: str, b: str, sup: pd.DataFrame, g0: dict) -> float:
    from bhee.inference import alone_prior, sample_prior
    from bhee.model import SPECS, arrays, draws_mu
    from bhee.run_phase1 import design
    from bhee.scoring import nb_logpmf
    from scipy.special import logsumexp
    if not len(sup):
        return 0.0
    spec = SPECS["attc_raw"]
    D = design(P, sup, spec, [c], np.sort(sup["zone"].unique()))
    d = arrays(D)
    y, tr = sup["y"].to_numpy(float), sup["truncated"].to_numpy(float)
    f = lambda p: logsumexp(nb_logpmf(y, *(np.asarray(v, float) for v in draws_mu(p, d, spec)), tr), axis=0) - np.log(len(p["a"]))
    return float((f(g0) - f(sample_prior(D, spec, alone_prior(SPECS[BEST[b]]), 200))).mean())


def cells() -> pd.DataFrame:
    from bhee.run_phase1 import PERIODS, TARGETS
    P, out = PanelRows(), []
    z = P.panel.zones
    dist = distances(z).groupby(z.set_index("zone")["country"]).mean()
    for p, (s, e) in PERIODS.items():
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        for h in (1, 4, 12):
            R = pd.concat([pd.read_parquet(OUT / p / f"rows_h{h}_{m}.parquet", columns=["country", "budget", "model", "zone", "week", "log_score", "crps"])
                           for m in ("attc_raw", "alone_q", "alone")]).assign(budget=lambda d: d["budget"].astype(str))
            for c in (t for t in TARGETS if t != "BRAZIL"):
                nat = national(P.rows(h)[P.rows(h)["country"] == c], s)
                g0 = {k: v for k, v in np.load(OUT / p / f"draws_h{h}_attc_raw/{c}_attc_raw_0.npz").items() if k != "n_fit"}
                for b in SHORT:
                    r = R[(R["country"] == c) & (R["budget"] == b)]
                    m = {k: r[r["model"] == k].set_index(["zone", "week"]) for k in ("attc_raw", BEST[b])}
                    G, L = m["attc_raw"], m[BEST[b]].reindex(m["attc_raw"].index)
                    sup = P.target(h, c, int(b), eval_start=s, eval_end=e)[0]
                    trunc = c in P.cfg.truncated_countries or (c in P.cfg.truncated_from and s >= pd.Timestamp(P.cfg.truncated_from[c]))
                    out.append({"country": c, "period": p, "horizon": h, "budget": b, "n_fit": len(sup),
                                "gain": (G["log_score"] - L["log_score"]).mean(), "gain_crps": np.log(L["crps"].mean() / G["crps"].mean()),
                                "positive_only": float(trunc), **nat, "distance": dist[c], "rows": np.log1p(len(sup)),
                                "evidence": evidence(P, h, c, b, sup, g0)})
        print(p, flush=True)
    return pd.DataFrame(out)


def main() -> None:
    f = OUT / "transfer_cells.csv"
    if not f.exists():
        cells().to_csv(f, index=False)
    t = pd.read_csv(f, dtype={"budget": str})
    out = []
    for sel, d in (("all", t), ("30+ rows", t[t["n_fit"] >= 30])):
        for per, q in (("all", d), ("2019-2021", d[d["period"] != "B"]), ("2022-2024", d[d["period"] == "B"])):
            out += [{"cells": sel, "periods": per, **rule(q.reset_index(drop=True), x, y)} for x in PREDICTORS for y in ("gain", "gain_crps")]
    r = pd.DataFrame(out)
    r.to_csv(OUT / "transfer_rule.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
