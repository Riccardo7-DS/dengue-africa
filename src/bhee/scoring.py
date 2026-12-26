"""Posterior-predictive scores. The predictive distribution mixes NB2 over posterior draws (zero-truncated on
positive-only rows), so parameter uncertainty and overdispersion both count."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special


def nb_logpmf(y, mu, log_alpha, trunc):
    la = np.clip(log_alpha, -8, 4)
    a, mu = np.exp(la), np.maximum(mu, 1e-10)
    r, l1 = 1 / a, np.log1p(a * mu)
    ll = special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) - r * l1 + y * (la + np.log(mu) - l1)
    return ll - trunc * np.log(-np.expm1(np.minimum(-r * l1, -1e-12)))


def sample_y(mu, log_alpha, trunc, rng, cap=1e9):
    """One draw per element; truncated rows are drawn from NB | Y > 0."""
    r = np.exp(-np.clip(log_alpha, -8, 4))
    mu = np.clip(mu, 1e-10, cap)
    r = np.broadcast_to(r, mu.shape)
    y = rng.poisson(np.clip(rng.gamma(r) * mu / r, 0, cap)).astype(float)
    t = np.broadcast_to(trunc > 0, mu.shape) & (y == 0)
    if t.any():
        y[t] = _positive_nb(mu[t], r[t], rng)
    return y


def _positive_nb(m, r, rng, rejections: int = 4, steps: int = 40):
    """NB draws given Y > 0: a few rejection rounds, then inversion by the pmf recursion, then the quantile function
    for what is left in the far tail (the quantile function alone costs minutes on large countries)."""
    out = np.zeros(len(m))
    left = np.arange(len(m))
    for _ in range(rejections):
        y = rng.poisson(np.clip(rng.gamma(r[left]) * m[left] / r[left], 0, 1e9))
        out[left] = y
        left = left[y == 0]
        if not len(left):
            return out
    rr, q = r[left], m[left] / (r[left] + m[left])
    lp0 = rr * np.log1p(-q)
    u = rng.random(len(left)) * -np.expm1(lp0)                # uniform on (0, P(Y > 0))
    pk, k = np.exp(lp0) * rr * q, 1                            # P(Y = 1)
    u0, act = u.copy(), np.arange(len(left))
    for k in range(1, steps + 1):
        hit = u[act] <= pk[act]
        out[left[act[hit]]] = k
        act = act[~hit]
        if not len(act):
            return out
        u[act] -= pk[act]
        pk[act] *= (k + rr[act]) / (k + 1) * q[act]
    from scipy.stats import nbinom
    v = nbinom.ppf(np.clip(np.exp(lp0[act]) + u0[act], 0, 1 - 1e-12), rr[act], 1 - q[act])
    out[left[act]] = np.where(np.isfinite(v), np.maximum(v, 1), 1)
    return out


def crps_ensemble(y, s):
    """CRPS of an ensemble s [S, n] (fair estimator)."""
    S = s.shape[0]
    x = np.sort(s, axis=0)
    w = 2 * np.arange(1, S + 1) - S - 1
    return np.abs(s - y).mean(0) - (w[:, None] * x).sum(0) / (S * (S - 1))


def score_rows(ev: pd.DataFrame, mu, log_alpha, seed: int = 0, chunk: int = 20000) -> pd.DataFrame:
    """Row scores: log predictive density, mean, median, CRPS, 50/80/95% interval bounds and randomised PIT."""
    rng = np.random.default_rng(seed)
    y, tr = ev["y"].to_numpy(float), ev["truncated"].to_numpy(float)
    mu, log_alpha = np.asarray(mu, float), np.asarray(log_alpha, float)
    out = []
    for i in range(0, len(y), chunk):
        s = slice(i, i + chunk)
        m, la, yy, tt = mu[:, s], log_alpha[:, s], y[s], tr[s]
        lp = special.logsumexp(nb_logpmf(yy, m, la, tt), axis=0) - np.log(len(m))
        ys = sample_y(m, la, tt, rng)
        r = np.exp(-np.clip(la, -8, 4))
        p0 = np.exp(-r * np.log1p(np.maximum(m, 1e-10) / r))
        cond = np.where(tt > 0, m / np.maximum(1 - p0, 1e-12), m)
        q = np.quantile(ys, [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975], axis=0)
        lo, hi = (ys < yy).mean(0), (ys <= yy).mean(0)
        out.append(pd.DataFrame({"log_score": lp, "pred": np.maximum(cond, 1e-10).mean(0),
                                 "median": q[3], "crps": crps_ensemble(yy, ys),
                                 "lo95": q[0], "lo80": q[1], "lo50": q[2], "hi50": q[4], "hi80": q[5], "hi95": q[6],
                                 "pit": lo + rng.random(len(yy)) * (hi - lo)}))
    r = pd.concat(out, ignore_index=True)
    return pd.concat([ev[["zone", "week", "country", "admin1", "y", "population", "truncated"]]
                      .reset_index(drop=True), r], axis=1)


def summarise(r: pd.DataFrame) -> dict:
    y, p = r["y"].to_numpy(float), r["pred"].to_numpy(float)
    out = {"n": len(r), "n_units": r["zone"].nunique(), "log_score": r["log_score"].mean(), "crps": r["crps"].mean(),
           "mae": np.abs(r["median"] - y).mean(), "rmse": np.sqrt(np.mean((p - y) ** 2)),
           "rmsle": np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)), "bias": np.mean(p - y),
           "pearson": np.corrcoef(p, y)[0, 1], "spearman": pd.Series(p).corr(pd.Series(y), method="spearman")}
    for k in (50, 80, 95):
        out[f"cover{k}"] = ((y >= r[f"lo{k}"]) & (y <= r[f"hi{k}"])).mean()
        out[f"width{k}"] = (r[f"hi{k}"] - r[f"lo{k}"]).mean()
        out[f"pit_cover{k}"] = (np.abs(r["pit"] - 0.5) <= k / 200).mean()
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, cluster: np.ndarray, n: int = 1000, seed: int = 0
                     ) -> tuple[float, float, float]:
    """Mean of a - b with a 95% interval from resampling clusters (Admin1 regions or 8-week blocks)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    _, ix = np.unique(cluster, return_inverse=True)
    s, c = np.bincount(ix, d), np.bincount(ix)
    k = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    v = s[k].sum(1) / c[k].sum(1)
    return float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
