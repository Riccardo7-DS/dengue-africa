"""Phase 2 diagnostics of district representations (embeddings, raw covariates, random encoder).

For each block [districts x channels] and each question of the plan:
    dimension    participation ratio and number of principal components for 95 % of the variance
    country      balanced accuracy of a linear classifier of the country, Admin1 regions held out (chance = 1/countries)
    shift        per country: AUC of a classifier "this country vs the others" (Admin1 held out), and the share of its
                 districts farther from the other countries than 95 % of those are from each other
    relation     out-of-sample R2 for district outcomes (bhee.district_effects):
                   within   outcome and block centred by country, Admin1 regions held out
                   abroad   country left out entirely; R2 against the mean of the training countries, and
                            Spearman correlation within the left-out country
Scaling, PCA and ridge penalties are fitted on the training districts of every split. Countries weigh equally.
"Added value" is a pair of runs: raw, and raw + embedding.

Usage  PYTHONPATH=src python -m bhee.analyse_embeddings --embeddings trained=DIR random=DIR   (no argument: raw only)
Output outputs/bhee/phase2/{dimension,shift,relation}_<tag>.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from bhee.data import ROOT

CLIM_END = "2018-12-31"
ERA5 = ["t2m_mean", "t2m_min", "t2m_max", "rh_mean", "tp_sum", "swvl1_mean"]
OUTCOMES = ("incidence", "epidemic", "s1", "c1")


def climatology(x: np.ndarray, weeks: np.ndarray, end: str = CLIM_END) -> np.ndarray:
    """[units, weeks, C] -> [units, 3C]: mean and annual harmonics over the weeks up to `end` (missing weeks skipped)."""
    w = pd.DatetimeIndex(weeks)
    keep = w <= pd.Timestamp(end)
    ph = 2 * np.pi * w[keep].dayofyear.to_numpy() / 365.25
    F = np.column_stack([np.ones(keep.sum()), np.sin(ph), np.cos(ph)])
    x = x[:, keep]
    ok = np.isfinite(x).all(2)
    out = np.full((x.shape[0], 3 * x.shape[2]), np.nan)
    for i in np.flatnonzero(ok.sum(1) >= 104):
        out[i] = np.linalg.lstsq(F[ok[i]], x[i, ok[i]], rcond=None)[0].ravel()
    return out


def raw_era5(zones: np.ndarray) -> np.ndarray:
    d = pd.read_parquet(ROOT / "outputs/adapt/era5_units/era5_unit_week.parquet", columns=["zone", "week", *ERA5],
                        filters=[("week", ">=", pd.Timestamp("2012-01-01")), ("week", "<=", pd.Timestamp(CLIM_END)),
                                 ("zone", "in", [int(z) for z in zones])])
    d["tp_sum"] = np.log1p(d["tp_sum"])
    weeks = np.sort(d["week"].unique())
    x = np.full((len(zones), len(weeks), len(ERA5)), np.nan)
    x[pd.Index(zones).get_indexer(d["zone"]), pd.Index(weeks).get_indexer(d["week"])] = d[ERA5].to_numpy()
    return climatology(x, weeks)


def load_blocks(folder: Path, zones: np.ndarray, pooling: str) -> dict[str, np.ndarray]:
    """Blocks of one extraction folder, rows in the order of `zones` (NaN where a district is absent)."""
    out = {}
    for f in sorted(Path(folder).glob("*.npz")):
        z = np.load(f)
        x = z[pooling].astype(np.float64)
        x = climatology(x, z["week"]) if x.ndim == 3 else x
        i = pd.Index(z["zone"]).get_indexer(zones)
        out[f.stem] = np.where(i[:, None] >= 0, x[i], np.nan)
    return out


class Reduce:
    """Standardise, then principal components; fitted on training rows. Constant channels are dropped."""

    def __init__(self, x: np.ndarray, k: int | None):
        self.keep = x.std(0) > 1e-9
        self.sc = StandardScaler().fit(x[:, self.keep])
        n = min(k or 10 ** 9, self.keep.sum(), len(x) - 1)
        self.pca = PCA(n, svd_solver="full").fit(self.sc.transform(x[:, self.keep])) if k else None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = self.sc.transform(x[:, self.keep])
        return self.pca.transform(z) if self.pca else z


def equal_weights(c: np.ndarray) -> np.ndarray:
    n = pd.Series(c).map(pd.Series(c).value_counts()).to_numpy(float)
    return len(c) / (len(np.unique(c)) * n)


def centre(v: np.ndarray, c: np.ndarray) -> np.ndarray:
    d = pd.DataFrame(v)
    return (d - d.groupby(c).transform("mean")).to_numpy()


def features(parts: list[np.ndarray], tr: np.ndarray, te: np.ndarray, k: int | None):
    """Each part is reduced separately, so that a wide embedding cannot crowd out a few raw covariates."""
    red = [Reduce(p[tr], k) for p in parts]
    return np.hstack([r(p[tr]) for r, p in zip(red, parts)]), np.hstack([r(p[te]) for r, p in zip(red, parts)])


def ridge(xtr, ytr, w, xte):
    return RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(xtr, ytr, sample_weight=w).predict(xte)


def dimension(x: np.ndarray, c: np.ndarray) -> dict:
    """Of the pooled districts, countries weighted equally."""
    x = x[:, x.std(0) > 1e-9]
    w = equal_weights(c) / len(c)
    z = x - w @ x
    z = z / np.sqrt(w @ z ** 2)
    ev = np.linalg.svd(z * np.sqrt(w)[:, None], compute_uv=False) ** 2
    s = np.cumsum(ev) / ev.sum()
    return {"channels": x.shape[1], "participation_ratio": ev.sum() ** 2 / (ev ** 2).sum(),
            "pc95": int(np.searchsorted(s, 0.95) + 1)}


def country_accuracy(x, c, g, k, folds=5) -> float:
    pred = np.empty(len(c), object)
    for tr, te in GroupKFold(folds).split(x, groups=g):
        a, b = features([x], tr, te, k)
        pred[te] = LogisticRegression(max_iter=300, class_weight="balanced", C=0.1).fit(a, c[tr]).predict(b)
    return float(balanced_accuracy_score(c, pred.astype(str)))


def shift(x, c, g, k) -> pd.DataFrame:
    rows = []
    for t in np.unique(c):
        is_t = c == t
        p = np.full(len(c), np.nan)
        if len(np.unique(g[is_t])) >= 2:
            for tr, te in GroupKFold(min(5, len(np.unique(g[is_t])))).split(x, groups=g):
                if 0 < is_t[tr].sum() < len(tr):
                    a, b = features([x], tr, te, k)
                    p[te] = LogisticRegression(max_iter=300, class_weight="balanced", C=0.1).fit(
                        a, is_t[tr]).decision_function(b)
        ok = np.isfinite(p)
        auc = roc_auc_score(is_t[ok], p[ok]) if ok.any() and 0 < is_t[ok].sum() < ok.sum() else np.nan
        a, b = features([x], np.flatnonzero(~is_t), np.flatnonzero(is_t), k)
        # reference: distance of source districts to the districts of OTHER source countries
        cs = c[~is_t]
        ref = np.concatenate([NearestNeighbors(n_neighbors=5).fit(a[cs != s]).kneighbors(a[cs == s])[0].mean(1)
                              for s in np.unique(cs)])
        dist = NearestNeighbors(n_neighbors=5).fit(a).kneighbors(b)[0].mean(1)
        rows.append({"country": t, "n": int(is_t.sum()), "auc": auc, "median_distance_ratio": np.median(dist) / np.median(ref),
                     "far_share": float((dist > np.quantile(ref, 0.95)).mean())})
    return pd.DataFrame(rows)


def relation(parts, y, c, g, k) -> list[dict]:
    ok = np.isfinite(y) & np.all([np.isfinite(p).all(1) for p in parts], axis=0)
    n = pd.Series(c[ok]).map(pd.Series(c[ok]).value_counts()).to_numpy()
    ok[np.flatnonzero(ok)[n < 5]] = False
    parts, y, c, g = [p[ok] for p in parts], y[ok], c[ok], g[ok]
    out, w = [], equal_weights(c)
    # within countries
    yc = centre(y[:, None], c)[:, 0]
    pc = [centre(p, c) for p in parts]
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(yc, groups=g):
        a, b = features(pc, tr, te, k)
        pred[te] = ridge(a, yc[tr], w[tr], b)
    out.append({"scope": "within", "country": "ALL", "n": len(y),
                "r2": 1 - (w * (yc - pred) ** 2).sum() / (w * yc ** 2).sum(), "spearman": spearmanr(yc, pred)[0]})
    # country left out
    for t in np.unique(c):
        te, tr = np.flatnonzero(c == t), np.flatnonzero(c != t)
        a, b = features(parts, tr, te, k)
        f, m = ridge(a, y[tr], w[tr], b), np.average(y[tr], weights=w[tr])
        out.append({"scope": "abroad", "country": t, "n": len(te),
                    "r2": 1 - ((y[te] - f) ** 2).sum() / ((y[te] - m) ** 2).sum(),
                    "rmse": np.sqrt(((y[te] - f) ** 2).mean()), "rmse_mean": np.sqrt(((y[te] - m) ** 2).mean()),
                    "spearman": spearmanr(y[te], f)[0]})
    return out


def analyse(blocks: dict[str, np.ndarray], eff: pd.DataFrame, pairs: list[tuple[str, ...]], k: int):
    c, g = eff["country"].to_numpy(str), eff["admin1"].fillna(-eff["zone"]).to_numpy()
    dims, shifts, rel = [], [], []
    for name, x in blocks.items():
        ok = np.isfinite(x).all(1)
        dims.append({"block": name, "districts": int(ok.sum()), **dimension(x[ok], c[ok]),
                     "country_accuracy": country_accuracy(x[ok], c[ok], g[ok], k), "chance": 1 / len(np.unique(c[ok]))})
        shifts.append(shift(x[ok], c[ok], g[ok], k).assign(block=name))
        print(dims[-1], flush=True)
    # every comparison on the districts all blocks have
    common = np.all([np.isfinite(x).all(1) for x in blocks.values()], axis=0)
    for combo in [(b,) for b in blocks] + pairs:
        for o in OUTCOMES:
            for r in relation([blocks[b][common] for b in combo], eff[o].to_numpy(float)[common], c[common], g[common], k):
                rel.append({"block": " + ".join(combo), "outcome": o, **r})
    return pd.DataFrame(dims), pd.concat(shifts), pd.DataFrame(rel)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embeddings", nargs="*", default=[], help="name=folder of bhee.extract_embeddings")
    ap.add_argument("--pooling", choices=("mean", "pop"), default="mean")
    ap.add_argument("--components", type=int, default=16)
    ap.add_argument("--tag", default="raw")
    a = ap.parse_args()
    out = ROOT / "outputs/bhee/phase2"
    eff = pd.read_csv(out / "district_effects.csv")
    zones = eff["zone"].to_numpy()
    blocks, pairs, raw = {"raw_era5": raw_era5(zones)}, [], ["raw_era5"]
    for spec in a.embeddings:
        name, folder = spec.split("=", 1)
        for b, x in load_blocks(Path(folder), zones, a.pooling).items():
            if b.startswith("raw_"):                 # model inputs: the same in every extraction
                if b not in blocks:
                    blocks[b] = x
                    raw.append(b)
            else:
                blocks[f"{name}:{b}"] = x
    if len(raw) > 1:
        pairs = [tuple(raw)] + [(*raw, b) for b in blocks if b not in raw]
    dims, sh, rel = analyse(blocks, eff, pairs, a.components)
    for n, d in (("dimension", dims), ("shift", sh), ("relation", rel)):
        d.to_csv(out / f"{n}_{a.tag}.csv", index=False)
    print(sh.round(3).to_string(index=False))
    s = rel.groupby(["block", "outcome", "scope"])[["r2", "spearman"]].median().round(3)
    print(s.unstack("scope").to_string())


if __name__ == "__main__":
    main()
