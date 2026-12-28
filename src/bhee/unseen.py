"""Forecasts for districts without any case history, in a country that reports elsewhere (follow-up Phase 6).

Whole provinces (admin1) are hidden in 5 groups. A hidden district contributes nothing: no labels to the fit, no recent
cases of its own, and it is no neighbour of any other district. The model is attc_raw with one change that puts observed
and hidden districts in the same position: the epidemic input is only the incidence of the 10 nearest observed districts
OUTSIDE the district's own province (own cases are never an input). It is fitted on the observed districts of the target
country alone, full history before the evaluation period, under the weak prior of a single-country fit.

    flat       no district effects
    none       independent district effects: a hidden district gets a new draw from their spread
    geo, env, shuffled, geo_env   the hidden effect is predicted from the observed ones by a Gaussian process
               (bhee.similarity; shuffled = environment of another district, the control). Kernel parameters come from the
               observed districts only, and every posterior draw of the observed effects is carried through.
none and the kernels share one fit and the same random numbers, so they differ only in the prior of the hidden effect.

Usage  PYTHONPATH=src python -m bhee.unseen --horizon 4 --period V --target PERU
Output outputs/bhee/unseen/<period>/rows_h<h>_<target>.parquet;   --summary: gains.csv over everything finished
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from bhee.data import CACHE, MIN_DONOR_POP, ROOT, PanelRows

OUT = ROOT / "outputs/bhee/unseen"
FOLDS, K = 5, 10
TARGETS = ("ARGENTINA", "COLOMBIA", "MEXICO", "NICARAGUA", "PARAGUAY", "PERU", "VENEZUELA")


def folds(admin: np.ndarray, seed: int = 0) -> np.ndarray:
    names = np.unique(admin)
    g = pd.Series(np.arange(len(names)) % FOLDS, index=np.random.default_rng(seed).permutation(names))
    return g.reindex(admin).to_numpy()


def outside_weights(xy: np.ndarray, admin: np.ndarray, donor: np.ndarray, k: int = K) -> np.ndarray:
    """[n, n] inverse-distance weights of the k nearest donors that lie outside a district's own province."""
    d = cdist(xy, xy)
    d[:, ~donor] = np.inf
    d[admin[:, None] == admin[None]] = np.inf
    W = np.zeros(d.shape)
    for i, r in enumerate(d):
        j = np.argsort(r, kind="stable")[:k]
        j = j[np.isfinite(r[j])]
        W[i, j] = 1 / np.maximum(r[j], 1e-3)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def hidden_effects(u: np.ndarray, X: list[np.ndarray], X_new: list[np.ndarray], z: np.ndarray, seed: int = 0) -> np.ndarray:
    """u [draws, observed districts] -> effects of the new districts, one per draw. z [draws, new]: standard normals."""
    from bhee.similarity import cov, fit
    m, se = u.mean(0), u.std(0)
    scale = m.std()
    th = fit(X, m / scale, se / scale, seed=seed)
    nug = np.exp(2 * th[-1])
    v0 = nug + np.exp(2 * th[:-1:2]).sum()
    if not X:
        return scale * np.sqrt(v0) * z
    c = cho_factor(cov(th, [cdist(x, x) for x in X]) + nug * np.eye(u.shape[1]), lower=True)
    k = cov(th, [cdist(a, b) for a, b in zip(X_new, X)])
    v = v0 - np.einsum("ij,ji->i", k, cho_solve(c, k.T))
    return u @ cho_solve(c, k.T) + scale * np.sqrt(np.maximum(v, 1e-6)) * z


def features(zones: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    lat, lon = np.deg2rad(zones["lat"].to_numpy(float)), np.deg2rad(zones["lon"].to_numpy(float))
    geo = 63.71 * np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    get = lambda f: pd.read_parquet(CACHE / f).reindex(zones["zone"]).fillna(0.0).to_numpy()
    env = get("static_env.parquet")
    return {"none": [], "geo": [geo], "env": [env], "shuffled": [get("static_shuffled.parquet")], "geo_env": [geo, env]}


def run(h: int, period: str, target: str, max_units: int = 300, steps: int = 1500, draws: int = 200, seed: int = 0,
        only: list[int] | None = None) -> pd.DataFrame:
    from bhee.inference import fit_svi, wide_prior
    from bhee.model import SPECS, arrays, draws_mu
    from bhee.run_phase1 import PERIODS, design
    from bhee.scoring import score_rows
    P = PanelRows()
    t0, t1 = map(pd.Timestamp, PERIODS[period])
    sup, ev = P.target(h, target, None, eval_start=t0, eval_end=t1)
    pz, pan = P.panel.zones, P.panel
    ci = np.flatnonzero(pz["country"].to_numpy(str) == target)                      # rows of the country in the panel
    z = pz.iloc[ci].reset_index(drop=True)
    adm = z["admin1"].astype(object).where(z["admin1"].notna(), "z" + z["zone"].astype(str)).astype(str).to_numpy()
    fold, pop = folds(adm, seed), z["population"].to_numpy(float)
    xy = np.c_[z["lon"] * np.cos(np.deg2rad(z["lat"])), z["lat"]]
    inc = pan._window_sum(np.nan_to_num(pan.cases[ci]) / pop[:, None] * 1e5) / 4.0
    local = pd.Series(np.arange(len(ci)), index=z["zone"].to_numpy())
    F, out = features(z), []

    def inputs(d, W):
        s = np.log1p((W @ inc)[local.loc[d["zone"]].to_numpy(), np.searchsorted(pan.weeks, d["origin"].to_numpy())])
        return d.assign(nbr_log=s, own_log=np.log1p(np.expm1(s) * d["population"].to_numpy(float) / 1e5))

    for f in range(FOLDS) if only is None else only:
        t = time.time()
        W = outside_weights(xy, adm, (fold != f) & (pop >= MIN_DONOR_POP))
        zf = pd.Series(fold, index=z["zone"].to_numpy())
        a, b = sup[sup["zone"].map(zf) != f], ev[ev["zone"].map(zf) == f].reset_index(drop=True)
        if b.empty:
            continue
        keep = np.sort(a["zone"].unique())
        if len(keep) > max_units:
            keep = np.sort(np.random.default_rng(seed + f).choice(keep, max_units, replace=False))
        a = inputs(a[a["zone"].isin(keep)].reset_index(drop=True), W)
        b = inputs(b, W)
        new = np.sort(b["zone"].unique())
        units = np.r_[keep, new]
        i, j = local.loc[keep].to_numpy(), local.loc[new].to_numpy()
        for name, spec in (("flat", SPECS["attc_raw"]), ("unit", SPECS["p4_unit"])):
            prior = wide_prior(spec)
            post, info = fit_svi(design(P, a, spec, [target], keep), spec, prior, steps=steps, n_draws=draws, seed=seed)
            if abs(info["loss_change"]) > 0.005:
                print(f"note: fold {f} {name} still moving, {info['loss_change']:.1e}", flush=True)
            db = arrays(design(P, b, spec, [target], units))
            if name == "flat":
                variants = {"flat": post}
            else:
                u, e = np.asarray(post["u"]), np.random.default_rng(seed + 50 + f).normal(size=(draws, len(new)))
                variants = {k: {**post, "u": np.hstack([u, hidden_effects(u, [x[i] for x in X], [x[j] for x in X], e, seed)]).astype(np.float32)}
                            for k, X in F.items()}
            for k, p in variants.items():
                r = score_rows(b, *draws_mu(p, db, spec, seed=seed), seed=seed)
                out.append(r.assign(model=k, fold=f, horizon=h, period=period, province=local.loc[r["zone"]].map(lambda q: adm[q]).to_numpy()))
        s = pd.concat(out).query("fold == @f").groupby("model")["log_score"].mean()
        print(f"h={h} {period} {target} fold {f}: {len(keep)} observed, {len(new)} hidden, {time.time() - t:.0f}s  "
              + "  ".join(f"{k} {v:.3f}" for k, v in s.items()), flush=True)
    return pd.concat(out, ignore_index=True)


def summary(pairs: list[tuple[str, str]], n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Gain in log score: mean per country, horizon and period, equal weight over countries and horizons, periods by their
    length. Two intervals: provinces resampled within countries, and 8-week blocks; the same draw serves all horizons."""
    d = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("[VA]/rows_h*.parquet"))], ignore_index=True)
    key, wt, rows = ["period", "country", "horizon"], {"V": 14.0, "A": 22.0}, []
    w = d.pivot_table(index=[*key, "province", "zone", "week"], columns="model", values="log_score").reset_index()
    w["block"] = (w["week"] - pd.Timestamp("2019-01-07")).dt.days // 56
    for a, b in pairs:
        w["g"] = w[a] - w[b]
        cells = {"point": w.groupby(key)["g"].mean()}
        for how in ("province", "block"):
            rng, draws, cell = np.random.default_rng(seed), {}, {}
            for k, g in w.groupby(key):
                ids = np.unique(w.loc[(w["country"] == k[1]) & ((how == "province") | (w["period"] == k[0])), how])
                q = (k[1], "" if how == "province" else k[0])
                if q not in draws:
                    draws[q] = rng.integers(0, len(ids), (n, len(ids)))
                s = g.groupby(how)["g"].agg(["sum", "size"]).reindex(ids, fill_value=0).to_numpy(float)[draws[q]].sum(1)
                cell[k] = s[:, 0] / np.maximum(s[:, 1], 1)
            cells[how] = pd.DataFrame(cell).T.rename_axis(key)
        for by in (None, "period", "horizon", "country"):
            for v in ["all"] if by is None else sorted(w[by].unique()):
                m = lambda x: x if by is None else x[x.index.get_level_values(by) == v]
                p = m(cells["point"])
                ww = p.index.get_level_values("period").map(wt).to_numpy(float)
                r = {"variant": a, "rival": b, "by": by or "all", "value": v, "gain": np.average(p, weights=ww)}
                for how in ("province", "block"):
                    x = np.average(m(cells[how]).to_numpy(), axis=0, weights=ww)
                    r |= {f"lo_{how}": np.quantile(x, 0.025), f"hi_{how}": np.quantile(x, 0.975)}
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--period", choices=("V", "A"))
    ap.add_argument("--target", choices=TARGETS)
    ap.add_argument("--folds", type=int, nargs="+")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        r = summary([("none", "flat"), ("geo", "flat"), ("env", "flat"), ("geo_env", "flat"), ("geo", "none"), ("env", "none"),
                     ("geo_env", "none"), ("shuffled", "none"), ("env", "shuffled"), ("geo_env", "shuffled"), ("geo_env", "geo")])
        r.to_csv(OUT / "gains.csv", index=False)
        print(r.round(3).to_string())
        return
    r = run(a.horizon, a.period, a.target, only=a.folds)
    (OUT / a.period).mkdir(parents=True, exist_ok=True)
    if a.folds is None:
        r.to_parquet(OUT / a.period / f"rows_h{a.horizon}_{a.target}.parquet", index=False)


if __name__ == "__main__":
    main()
