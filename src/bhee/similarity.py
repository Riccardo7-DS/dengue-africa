"""Does similarity between districts tell anything about an unseen district? (follow-up Phase 6, check before any forecast)

Outcome: the district level of the endemic-only model on data up to 2018 (bhee.district_effects), minus its country's mean
and divided by its country's sd, with the uncertainty of each estimate. Gaussian process over all districts:
    level_i = f_i + independent part + estimation error,  cov(f) = s^2 Matern-3/2 (distance / l)
Distances: geo (100 km), env (8 raw environment components), shuffled (environment of another district of the country,
the control), geo_env (sum of both kernels). none: independent districts. Kernel parameters: marginal likelihood on the
training districts only. The mean and sd of a held-out country are taken as known, for all kernels alike: only the
pattern between its districts is tested.
Splits
    blocks   whole provinces (admin1) held out in 5 groups; training = the rest of the country plus all other countries
    own      the same held-out provinces, but training on the target country alone
    country  the whole country held out: only other countries can inform it
Scores per held-out district: log density (gain against none) and r between prediction and level.

Usage  PYTHONPATH=src python -m bhee.similarity [--extra name=file.parquet ...]   -> outputs/bhee/followup/similarity.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from bhee.data import CACHE, ROOT

SPLITS = ("blocks", "own", "country")


def matern(d: np.ndarray, length: float) -> np.ndarray:
    x = np.sqrt(3) * d / length
    return (1 + x) * np.exp(-x)


def cov(theta: np.ndarray, D: list[np.ndarray]) -> np.ndarray:
    """theta: log sd and log length per kernel (the log nugget sd comes last and is added by the caller)."""
    return sum((np.exp(2 * theta[2 * j]) * matern(d, np.exp(theta[2 * j + 1])) for j, d in enumerate(D)), np.zeros_like(D[0]) if D else 0.0)


def nll(theta: np.ndarray, D: list[np.ndarray], y: np.ndarray, se: np.ndarray) -> float:
    n = np.exp(2 * theta[-1]) + se ** 2
    # weak priors keep a useless kernel from drifting: sd and nugget around 0.6, length around the median distance
    pen = 0.5 * ((theta[-1] + 0.5) ** 2 + sum((theta[2 * j] + 0.5) ** 2 + (theta[2 * j + 1] - np.log(np.median(d))) ** 2 for j, d in enumerate(D)))
    if not D:
        return 0.5 * (np.log(n) + y ** 2 / n).sum() + pen
    K = cov(theta, D) + np.diag(n)
    try:
        c = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    return 0.5 * y @ cho_solve(c, y) + np.log(np.diag(c[0])).sum() + pen


def fit(X: list[np.ndarray], y: np.ndarray, se: np.ndarray, n_max: int = 700, seed: int = 0) -> np.ndarray:
    i = np.random.default_rng(seed).permutation(len(y))[:n_max]
    D = [cdist(x[i], x[i]) for x in X]
    start = np.array([v for d in D for v in (-0.7, np.log(np.median(d)))] + [-0.3])
    return minimize(nll, start, args=(D, y[i], se[i]), method="L-BFGS-B", options={"maxiter": 60}).x


def predict(theta: np.ndarray, X: list[np.ndarray], y: np.ndarray, se: np.ndarray, X_new: list[np.ndarray]
            ) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of the level of new districts, independent part included, estimation error not."""
    v0 = np.exp(2 * theta[-1]) + np.exp(2 * theta[:-1:2]).sum()
    if not X:
        return np.zeros(len(X_new)), np.full(len(X_new), v0)
    c = cho_factor(cov(theta, [cdist(x, x) for x in X]) + np.diag(np.exp(2 * theta[-1]) + se ** 2), lower=True)
    k = cov(theta, [cdist(a, b) for a, b in zip(X_new, X)])
    return k @ cho_solve(c, y), v0 - np.einsum("ij,ji->i", k, cho_solve(c, k.T))


def evaluate(d: pd.DataFrame, feats: dict[str, list[np.ndarray]], targets: list[str], splits=SPLITS, seed: int = 0) -> pd.DataFrame:
    """d: country, admin1, level, sd. feats: kernel name -> coordinates of its kernels, rows as in d."""
    country, r, out = d["country"].to_numpy(str), np.random.default_rng(seed), []
    for t in targets:
        own = country == t
        adm = d["admin1"].fillna("?").to_numpy(str)
        names = np.unique(adm[own])
        group = pd.Series(np.arange(len(names)) % 5, index=r.permutation(names))
        fold = np.where(own, group.reindex(adm).to_numpy(), -1)
        for split in splits:
            for f in ([None] if split == "country" else range(5)):
                te = own if f is None else own & (fold == f)
                tr = (own if split == "own" else np.ones(len(d), bool)) & ~te
                if te.sum() == 0 or tr.sum() < 10:
                    continue
                # standardise with training districts; a country held out as a whole uses its own mean and sd
                y, se = np.empty(len(d)), np.empty(len(d))
                for c in np.unique(country):
                    i = country == c
                    ref = i & tr if (i & tr).sum() >= 5 else i
                    m, s = d["level"][ref].mean(), d["level"][ref].std(ddof=0)
                    y[i], se[i] = (d["level"][i] - m) / s, d["sd"][i] / s
                for name, X in feats.items():
                    th = fit([x[tr] for x in X], y[tr], se[tr], seed=seed)
                    if X:
                        m, v = predict(th, [x[tr] for x in X], y[tr], se[tr], [x[te] for x in X])
                    else:
                        m, v = np.zeros(te.sum()), np.full(te.sum(), np.exp(2 * th[-1]))
                    v = v + se[te] ** 2
                    out.append(pd.DataFrame({"zone": d["zone"][te], "country": t, "admin1": adm[te], "split": split, "kernel": name,
                                             "y": y[te], "m": m, "lpd": -0.5 * (np.log(2 * np.pi * v) + (y[te] - m) ** 2 / v)}))
    return pd.concat(out, ignore_index=True)


def table(o: pd.DataFrame, rival: str, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Gain in log density against `rival`, equal weight per country, provinces resampled within countries."""
    rng, rows = np.random.default_rng(seed), []
    b = o[o["kernel"] == rival].set_index(["split", "zone"])["lpd"]
    o = o.assign(gain=o["lpd"].to_numpy() - b.reindex(pd.MultiIndex.from_frame(o[["split", "zone"]])).to_numpy())
    for (s, k), g in o.groupby(["split", "kernel"], sort=False):
        if k == rival:
            continue
        draws, cs, rs = [], {}, {}
        for c, x in g.groupby("country"):
            a = x.groupby("admin1")["gain"].agg(["sum", "size"]).to_numpy(float)
            i = rng.integers(0, len(a), (n, len(a)))
            draws.append(a[i, 0].sum(1) / a[i, 1].sum(1))
            cs[c], rs[c] = x["gain"].mean(), np.corrcoef(x["m"], x["y"])[0, 1]
        q = np.mean(draws, axis=0)
        rows.append({"split": s, "kernel": k, "rival": rival, "gain": np.mean(list(cs.values())), "lo": np.quantile(q, 0.025), "hi": np.quantile(q, 0.975),
                     "r": np.nanmean(list(rs.values())), "won": sum(v > 0 for v in cs.values()), **{f"gain_{c}": v for c, v in cs.items()}, **{f"r_{c}": v for c, v in rs.items()}})
    return pd.DataFrame(rows)


def main() -> None:
    from bhee.data import PanelRows
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extra", nargs="*", default=[], help="more descriptions of the districts, name=file.parquet in cache_v2 (alone and with geo)")
    ap.add_argument("--name", default="similarity")
    a = ap.parse_args()
    d = pd.read_csv(ROOT / "outputs/bhee/phase2/district_effects.csv").rename(columns={"incidence": "level", "incidence_sd": "sd"})
    z = PanelRows().panel.zones.set_index("zone").reindex(d["zone"])
    lat, lon = np.deg2rad(z["lat"].to_numpy(float)), np.deg2rad(z["lon"].to_numpy(float))
    geo = 63.71 * np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])     # 100 km, chord
    get = lambda f: pd.read_parquet(CACHE / f).reindex(d["zone"]).fillna(0.0).to_numpy()
    env = get("static_env.parquet")
    feats = {"none": [], "geo": [geo], "env": [env], "shuffled": [get("static_shuffled.parquet")], "geo_env": [geo, env]}
    for e in a.extra:
        k, f = e.split("=")
        feats[k], feats[f"geo_{k}"] = [get(f)], [geo, get(f)]
    ok = np.isfinite(geo).all(1) & np.isfinite(d["level"])
    d, feats = d[ok].reset_index(drop=True), {k: [x[ok] for x in v] for k, v in feats.items()}
    n = d["country"].value_counts()
    print(n.to_string(), flush=True)
    o = evaluate(d, feats, [c for c in n.index if c != "BRAZIL" and n[c] >= 15])
    o.to_parquet(ROOT / f"outputs/bhee/followup/{a.name}.parquet", index=False)
    r = pd.concat([table(o, r) for r in ("none", "shuffled", *(["env", "geo_env"] if a.extra else []))], ignore_index=True)
    r.to_csv(ROOT / f"outputs/bhee/followup/{a.name}.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
