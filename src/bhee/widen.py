"""Phase D2: wider forecasts for environmentally unfamiliar districts.

The global model (country_y, or attc_raw with weather) plus a district deviation u_i ~ N(0, s_i^2) of the endemic log level that the data never update: only the
uncertainty grows. d_i: distance to the source countries (bhee.transfer.distances), relative to its mean over the evaluated districts.
    ood       s_i = c d_i
    country   s_i = c rms(d of the country)          same widening for every district of a country
    uniform   s_i = c rms(d over the countries)      no distance at all
    shuffled  s_i = c d_j, j another district of the country
c in 0.25, 0.5, 1. Same normal draws in every arm.
Rule fixed on 2026-12-29 before scoring: with the c that gives ood its best log score on 2019-2021 (budgets 0-12 together),
the distance score is kept only if ood beats none AND uniform AND shuffled, each at that arm's own best c, with 95%
intervals above zero in log score, without a worse CRPS than none.

Usage  PYTHONPATH=src python -m bhee.widen --model country_y --period V --horizon 1      then    python -m bhee.widen --model country_y --summary
Output outputs/bhee/redo/explain/<period>/widen_<model>_h<h>.parquet, outputs/bhee/redo/explain/widen_<model>.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bhee import redo
from bhee.data import PanelRows
from bhee.decompose import OUT, S, thin
from bhee.explain import GROUPS, WEIGHT

BUDGETS, SCALES, ARMS = ("0", "1", "3", "6", "12"), (0.25, 0.5, 1.0), ("ood", "country", "uniform", "shuffled")
METRICS = ("log_score", "crps", "out95", "width80", "brier")
WITH_DISTRICT = {"country_y": "country_us_y", "attc_raw": "p4_unit"}   # the same model with a district effect


def spreads(d: np.ndarray, overall: float, seed: int = 0) -> dict[str, np.ndarray]:
    """d: relative distances of one country's districts; overall: rms over all evaluated countries, equal weight."""
    return {"ood": d, "country": np.full(len(d), np.sqrt(np.mean(d ** 2))), "uniform": np.full(len(d), overall),
            "shuffled": np.random.default_rng(seed).permutation(d)}


def run(model: str, period: str, h: int) -> None:
    from bhee.false_alarms import exceedance
    from bhee.model import SPECS, arrays, draws_mu
    from bhee.run_phase1 import PERIODS, TARGETS, design
    from bhee.scoring import score_rows
    from bhee.transfer import distances
    t0, t1 = map(pd.Timestamp, PERIODS[period])
    P, spec, out = PanelRows(), SPECS[WITH_DISTRICT[model]], []
    past = P.rows(h)
    thr = past[(past["week"] >= "2013-01-01") & (past["week"] < t0)].groupby("zone")["y"].quantile(0.9)
    names = [t for t in TARGETS if t != "BRAZIL"]
    zones = P.panel.zones.set_index("zone")["country"]
    dist = distances(P.panel.zones)
    dist = dist[zones.reindex(dist.index).isin(names).to_numpy()]
    by = dist.groupby(zones.reindex(dist.index).to_numpy())
    dist = dist / by.mean().mean()
    overall = float(np.sqrt((dist ** 2).groupby(zones.reindex(dist.index).to_numpy()).mean().mean()))
    for c in names:
        for b in BUDGETS:
            e = P.target(h, c, int(b), eval_start=t0, eval_end=t1)[1]
            units = np.sort(e["zone"].unique())
            dev = arrays(design(P, e, spec, [c], units))
            g = redo.draws(period, h, model, c, b)
            g.pop("n_fit")
            g = thin(g)
            d = dist.reindex(units)
            d = d.fillna(d.mean()).to_numpy()
            z = np.random.default_rng(1).normal(size=(S, len(units)))
            sp = spreads(d, overall)
            cut = e["zone"].map(thr).to_numpy(float)
            least = np.maximum(np.floor(np.nan_to_num(cut)) + 1, 5)
            block = ((e["week"] - pd.Timestamp("2019-01-07")).dt.days // 56).to_numpy()
            for arm, k in [("none", 0.0)] + [(a, k) for a in ARMS for k in SCALES]:
                u = z * (k * sp[arm] if arm != "none" else 0.0)
                r = score_rows(e, *draws_mu({**g, "u": u.astype(np.float32)}, dev, spec), seed=0)
                ev = r["y"].to_numpy(float) >= least
                q = pd.DataFrame({"log_score": r["log_score"], "crps": r["crps"], "out95": (np.abs(r["pit"] - 0.5) > 0.475).astype(float),
                                  "width80": np.log1p(r["hi80"] - r["lo80"]),
                                  "brier": np.where(np.isfinite(cut), (exceedance(r, least) - ev) ** 2, 0.0), "n": 1.0})
                out.append(q.groupby(block).sum().rename_axis("block").reset_index().assign(
                    period=period, horizon=h, country=c, budget=b, model=f"{arm}_{k:g}"))
        print(c, flush=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / period / f"widen_{model}_h{h}.parquet", index=False)


def summary(model: str, n: int = 1000) -> None:
    d = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob(f"*/widen_{model}_h*.parquet"))], ignore_index=True)
    v = {}
    for (p, c), q in d.groupby(["period", "country"]):
        bl = np.sort(q["block"].unique())
        W = np.vstack([np.ones(len(bl)), *(np.bincount(k, minlength=len(bl)) for k in np.random.default_rng(0).integers(0, len(bl), (n, len(bl))))])
        for k, g in q.groupby(["horizon", "budget", "model"]):
            s = W @ g.set_index("block")[[*METRICS, "n"]].reindex(bl, fill_value=0).to_numpy(float)
            m = s[:, :-1] / np.maximum(s[:, -1:], 1)
            m[:, 1] = -np.log(np.maximum(m[:, 1], 1e-6))
            v[(p, c, *k)] = m

    def mean(a, b, ps, bs=BUDGETS, c=None):
        k = [x[:4] for x in v if x[4] == a and x[0] in ps and x[3] in bs and c in (None, x[1])]
        w = np.array([WEIGHT[x[0]] for x in k])
        return np.tensordot(w / w.sum(), np.stack([v[(*x, a)] - v[(*x, b)] for x in k]), 1)
    dev = GROUPS["2019-2021"]
    best = {a: max((f"{a}_{k:g}" for k in SCALES), key=lambda m: mean(m, "none_0", dev)[0, 0]) for a in ARMS}
    print("chosen on 2019-2021:", best)
    rows = []
    for g, ps in GROUPS.items():
        pairs = [(f"{a}_{k:g}", "none_0") for a in ARMS for k in SCALES] + [(best["ood"], best[a]) for a in ARMS[1:]]
        for a, b in pairs:
            for lab, bs in (("0-12", BUDGETS), ("0", ("0",)), ("1-6", ("1", "3", "6")), ("12", ("12",))):
                m = mean(a, b, ps, bs)
                rows += [{"model": a, "rival": b, "periods": g, "budgets": lab, "metric": x, "est": m[0, j], "lo": np.quantile(m[1:, j], 0.025),
                          "hi": np.quantile(m[1:, j], 0.975)} for j, x in enumerate(METRICS)]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"widen_{model}.csv", index=False)
    t["s"] = [f"{x:+.4f} [{a:+.4f},{b:+.4f}]" for x, a, b in zip(t["est"], t["lo"], t["hi"])]
    with pd.option_context("display.width", 250):
        print(t[t["budgets"] == "0-12"].pivot(index=["model", "rival"], columns=["periods", "metric"], values="s").to_string())
        print(t[(t["metric"] == "log_score") & (t["budgets"] != "0-12")].pivot(index=["model", "rival"], columns=["periods", "budgets"], values="s").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=list(WITH_DISTRICT), required=True)
    ap.add_argument("--period", choices=list(WEIGHT))
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary(a.model) if a.summary else run(a.model, a.period, a.horizon)
