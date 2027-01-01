"""Phase C, statistical side: rolling base forecasts and scoring of neural corrections (training: bhee.residual_train).

Base: country_y, the hierarchical endemic-epidemic model without weather. A correction f multiplies its mean in every
posterior draw, mu_s exp(b + f(x)), and shifts its dispersion, log alpha_s + d.
    base    for every country and year Y = 2015-2021: the model fitted on that country's own labels known h weeks before
            1 January Y (300 districts at most), and M predictive draws (mu_s, log alpha_s) for the weeks of Y with
            recent cases known (the rows a fit may use). No forecast
            is made for a week that entered its fit, so the networks see real forecast errors.
    score   target country T, period p: the corrections trained without T on base forecasts for weeks known at the first
            issue date of p, applied to the locally updated base model (country_y of bhee.redo, any budget).
Rules fixed on 2026-12-29 before scoring. 2019-2021, nine countries, horizons 1, 4, 12, all budgets together, log score with
95% block intervals. An encoder arm (v15, ssl, resid) is useful if it beats none, season, scrambled and raw; the hybrid enters
Phase E only if it also beats attc_raw, the model with the same weather inside. raw: is the correction itself worth having?

Usage  PYTHONPATH=src python -m bhee.residual base --horizon 1
       PYTHONPATH=src python -m bhee.residual score --horizon 1     then    python -m bhee.residual summary
Output outputs/bhee/redo/residual/{base_h<h>.parquet, blocks_h<h>.parquet, gains.csv}
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bhee import redo

OUT = redo.OUT / "residual"
YEARS, M = range(2015, 2022), 16
BUDGETS = ("0", "1", "3", "6", "12", "full")
PERIODS = {"V": ("2019-01-01", "2020-02-29"), "A": ("2020-03-01", "2021-12-31")}
ARMS = ("none", "season", "scrambled", "raw", "v15", "v15_random", "ssl", "ssl_random", "resid")
KEEP = ["zone", "week", "origin", "country", "y", "truncated", "s1", "c1", "s2", "c2"]


def base(h: int, steps: int = 2500) -> None:
    from bhee.data import PanelRows
    from bhee.inference import fit_svi, wide_prior
    from bhee.model import SPECS, arrays, draws_mu
    from bhee.run_phase1 import design
    P, spec, out = PanelRows(), SPECS["country_y"], []
    for y in YEARS:
        t0 = pd.Timestamp(f"{y}-01-01")
        src = P.source(h, None, 300, 0, eval_start=t0)
        d = P.rows(h)
        new = d[(d["week"] >= t0) & (d["week"] < f"{y + 1}-01-01") & d["zone"].isin(src["zone"].unique())]
        new = P.fit_rows(P.with_recent(new.reset_index(drop=True)))
        for c, g in src.groupby("country"):
            ev = new[new["country"] == c].reset_index(drop=True)
            if len(g) < 100 or len(ev) < 20:
                continue
            if g["week"].max() > t0 - pd.Timedelta(weeks=h):
                raise ValueError("the fit saw labels that were not known at the first issue date")
            post, _ = fit_svi(design(P, g.reset_index(drop=True), spec), spec, wide_prior(spec), steps=steps, n_draws=M, seed=0)
            mu, la = (np.asarray(v, np.float32) for v in draws_mu(post, arrays(design(P, ev, spec)), spec, seed=y))
            out.append(pd.concat([ev[KEEP], pd.DataFrame(np.log(np.maximum(mu, 1e-10)).T, columns=[f"m{i}" for i in range(M)]),
                                  pd.DataFrame(la.T, columns=[f"a{i}" for i in range(M)])], axis=1))
        print(h, y, sum(map(len, out)), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / f"base_h{h}.parquet", index=False)


def score(h: int) -> None:
    from bhee.data import PanelRows
    from bhee.decompose import thin
    from bhee.model import SPECS, arrays, draws_mu
    from bhee.run_phase1 import TARGETS, design
    from bhee.scoring import score_rows
    P, spec, out = PanelRows(), SPECS["country_y"], []
    arms = [a for a in ARMS if (OUT / f"corrections_h{h}_{a}.parquet").exists()]
    print("arms:", *arms, flush=True)
    F = pd.concat([pd.read_parquet(OUT / f"corrections_h{h}_{a}.parquet") for a in arms], ignore_index=True)
    for p, (t0, t1) in PERIODS.items():
        for c in (t for t in TARGETS if t != "BRAZIL"):
            f = {a: g.set_index(["zone", "week"]) for a, g in F[(F["period"] == p) & (F["country"] == c)].groupby("arm")}
            for b in BUDGETS:
                e = P.target(h, c, None if b == "full" else int(b), eval_start=pd.Timestamp(t0), eval_end=pd.Timestamp(t1))[1]
                z = redo.draws(p, h, "country_y", c, b)
                z.pop("n_fit")
                mu, la = (np.asarray(v) for v in draws_mu(thin(z), arrays(design(P, e, spec, [c], np.sort(e["zone"].unique()))), spec))
                ix = pd.MultiIndex.from_frame(e[["zone", "week"]])
                block = ((e["week"] - pd.Timestamp("2019-01-07")).dt.days // 56).to_numpy()
                for a in ("base", *arms):
                    g = None if a == "base" else f[a].reindex(ix)
                    if g is not None and g["f"].isna().any():
                        raise ValueError(f"{a} {c}: corrections missing")
                    r = score_rows(e, *((mu, la) if g is None else (mu * np.exp(g["f"].to_numpy())[None], la + g["d"].to_numpy()[None])), seed=0)
                    q = pd.DataFrame({"log_score": r["log_score"], "crps": r["crps"], "ae": np.abs(r["median"] - r["y"]),
                                      "out95": (np.abs(r["pit"] - 0.5) > 0.475).astype(float), "n": 1.0})
                    out.append(q.groupby(block).sum().rename_axis("block").reset_index().assign(period=p, horizon=h, country=c, budget=b, model=a))
            print(h, p, c, flush=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / f"blocks_h{h}.parquet", index=False)


def reference() -> pd.DataFrame:
    """attc_raw on the same rows, from its saved forecasts."""
    out = []
    for p in PERIODS:
        for h in (1, 4, 12):
            r = redo.rows(p, h, "attc_raw")
            r["ae"], r["out95"], r["n"] = (r["median"] - r["y"]).abs(), (np.abs(r["pit"] - 0.5) > 0.475).astype(float), 1.0
            r["block"] = (r["week"] - pd.Timestamp("2019-01-07")).dt.days // 56
            out.append(r.groupby(["country", "budget", "block"])[["log_score", "crps", "ae", "out95", "n"]].sum().reset_index().assign(period=p, horizon=h, model="attc_raw"))
    return pd.concat(out, ignore_index=True)


def summary() -> None:
    from bhee.explain import WEIGHT
    from bhee.season_test import cells
    d = pd.concat([pd.read_parquet(OUT / f"blocks_h{h}.parquet") for h in (1, 4, 12)] + [reference()], ignore_index=True)
    v, rows = cells(d), []
    pairs = [("none", "base"), *((a, "none") for a in ARMS[1:]), ("raw", "season"), ("raw", "scrambled"),
             *((a, b) for a in ("v15", "ssl", "resid") for b in ("season", "scrambled", "raw")), ("v15", "v15_random"), ("ssl", "ssl_random"),
             ("resid", "ssl"), *((a, "attc_raw") for a in ("base", "none", "raw", "v15", "ssl", "resid"))]
    have = {x[4] for x in v}
    for a, b in (x for x in pairs if set(x) <= have):
        for j, by in ((None, "all"), (3, "budget"), (2, "horizon"), (1, "country"), (0, "period")):
            for u in ["all"] if j is None else sorted({x[j] for x in v}, key=str):
                k = [x[:4] for x in v if x[4] == a and (j is None or x[j] == u)]
                w = np.array([WEIGHT[x[0]] for x in k])
                m = np.tensordot(w / w.sum(), np.stack([v[(*x, a)] - v[(*x, b)] for x in k]), 1)
                rows += [{"model": a, "rival": b, "by": by, "value": u, "metric": n, "est": m[0, i], "lo": np.quantile(m[1:, i], 0.025),
                          "hi": np.quantile(m[1:, i], 0.975)} for i, n in enumerate(("log_score", "crps", "ae", "out95"))]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "gains.csv", index=False)
    t["s"] = [f"{x:+.3f} [{a:+.3f},{b:+.3f}]" for x, a, b in zip(t["est"], t["lo"], t["hi"])]
    t["o"] = pd.factorize(t["model"] + ":" + t["rival"])[0]
    with pd.option_context("display.width", 250):
        q = t[t["by"] == "all"]
        print(q.pivot(index=["o", "model", "rival"], columns="metric", values="s").to_string())
        q = t[(t["metric"] == "log_score") & t["by"].isin(["budget", "horizon", "period"])]
        print(q.pivot(index=["o", "model", "rival"], columns=["by", "value"], values="est").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("base", "score", "summary"))
    ap.add_argument("--horizon", type=int)
    a = ap.parse_args()
    {"base": lambda: base(a.horizon), "score": lambda: score(a.horizon), "summary": summary}[a.step]()
