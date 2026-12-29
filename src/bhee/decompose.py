"""Phase A: which part of the model carries the gain from learning from other countries?

Two forecasts of the same district-weeks: G, attc_raw (prior learned from the other countries, updated locally) and L, the
same model fitted on the target country alone (width per budget as bhee.confirm.BEST). Their parameters are swapped block
by block, everything else fixed:
    level        a, spread of its yearly deviations
    season       beta (endemic) and g (epidemic) harmonics
    persistence  k (total epidemic coefficient) with its yearly spread, wn (own against neighbour)
    weather      we
    dispersion   log_alpha with its yearly spread; the only block that leaves the mean of every draw unchanged
All 32 combinations are scored; a block's contribution is its Shapley value, the average gain from switching it from L to G
over all orders. The contributions add up to the gain of G over L with independent blocks. Blocks of different fits are
paired at random, which also breaks the dependence between blocks of one fit, so every combination, G and L included, is
scored with its blocks permuted independently, and the cost of that (joint minus permuted) is reported for G and L.
Mean against shape: GL = means of G with dispersion of L, LG the reverse; both are among the 32.

Scores per row: log score, CRPS, |median - y|. Rows are aggregated to horizon x budget x country x 8-week block, separately
for all weeks and for extreme weeks (y above the district's 90th percentile of the weeks before the period, and >= 5).

Usage  PYTHONPATH=src python -m bhee.decompose --period B --horizon 1     (reads outputs/bhee/explain, run_phase1 --save_draws)
Output outputs/bhee/explain/<period>/blocks_h<h>.parquet
"""
from __future__ import annotations

import argparse
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from bhee.confirm import BEST, BUDGETS
from bhee.data import ROOT, PanelRows
from bhee.model import SPECS, arrays, draws_mu
from bhee.run_phase1 import PERIODS, TARGETS, design
from bhee.scoring import score_rows

OUT = ROOT / "outputs/bhee/explain"
PARTS = {"level": ("a", "ysd_a"), "season": ("beta", "g"), "persistence": ("k", "ysd_k", "wn"), "weather": ("we",),
         "dispersion": ("log_alpha", "ysd_log_alpha")}
NAMES = list(PARTS)
S = 200                                             # draws per combination
METRICS = ["log_score", "crps", "ae"]


def thin(p: dict, seed: int = 0) -> dict:
    """S joint draws."""
    n = len(p["a"])
    i = np.random.default_rng(seed).choice(n, S, replace=n < S)
    return {k: v[i] for k, v in p.items()}


def permuted(p: dict, seed: int) -> dict:
    """Each part permuted on its own: the parts keep their distribution, not their dependence."""
    r, out = np.random.default_rng(seed), {}
    for part in PARTS.values():
        i = r.permutation(S)
        out |= {k: p[k][i] for k in part}
    return out


def combine(g: dict, l: dict, from_g: tuple[str, ...]) -> dict:
    return {k: (g if n in from_g else l)[k] for n, part in PARTS.items() for k in part}


def subsets() -> list[tuple[str, ...]]:
    return [c for r in range(len(NAMES) + 1) for c in combinations(NAMES, r)]


def shapley(v: dict[tuple[str, ...], np.ndarray]) -> dict[str, np.ndarray]:
    """v: score of every subset of parts taken from G (keys as in subsets())."""
    n, out = len(NAMES), {}
    for j in NAMES:
        out[j] = sum(factorial(len(c)) * factorial(n - len(c) - 1) / factorial(n)
                     * (v[tuple(x for x in NAMES if x in c or x == j)] - v[c]) for c in v if j not in c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--period", choices=PERIODS, required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--targets", nargs="+", default=[t for t in TARGETS if t != "BRAZIL"])
    a = ap.parse_args()
    t0, t1 = map(pd.Timestamp, PERIODS[a.period])
    P, h, spec, D = PanelRows(), a.horizon, SPECS["attc_raw"], OUT / a.period
    past = P.rows(h)
    thr = past[(past["week"] >= "2013-01-01") & (past["week"] < t0)].groupby("zone")["y"].quantile(0.9)
    load = lambda c, m, b: dict(np.load(D / f"draws_h{h}_{m}" / f"{c}_{m}_{b}.npz"))
    out = []
    for c in a.targets:
        ev = P.target(h, c, None, eval_start=t0, eval_end=t1)[1]
        cut = ev["zone"].map(thr).to_numpy(float)
        y = ev["y"].to_numpy(float)
        ext = np.where(np.isfinite(cut), (y > cut) & (y >= 5), False)
        block = ((ev["week"] - pd.Timestamp("2019-01-07")).dt.days // 56).to_numpy()
        for b in BUDGETS:
            # inputs differ between budgets: a short record hides the older counts of the history terms
            e = P.target(h, c, None if b == "full" else int(b), eval_start=t0, eval_end=t1)[1]
            dev = arrays(design(P, e, spec, [c], np.sort(e["zone"].unique())))
            g, l = load(c, "attc_raw", b), load(c, BEST[b], b)
            key = {"horizon": h, "period": a.period, "country": c, "budget": b, "n_fit_g": int(g.pop("n_fit")), "n_fit_l": int(l.pop("n_fit"))}
            if key["n_fit_g"] != key["n_fit_l"]:
                raise ValueError(f"{key}: the two models saw different local rows")
            g, l = thin(g), thin(l)
            gp, lp = permuted(g, 1), permuted(l, 2)
            runs = {("joint", "G"): g, ("joint", "L"): l, **{("swap", "+".join(s)): combine(gp, lp, s) for s in subsets()}}
            for (kind, name), p in runs.items():
                r = score_rows(e, *draws_mu(p, dev, spec), seed=0)
                q = pd.DataFrame({"log_score": r["log_score"], "crps": r["crps"], "ae": np.abs(r["median"] - r["y"]), "n": 1.0})
                for sel, m in (("all", np.ones(len(e), bool)), ("extreme", ext)):
                    t = q[m].groupby(block[m]).sum().rename_axis("block").reset_index()
                    out.append(t.assign(**key, kind=kind, parts=name, weeks=sel))
        print(c, flush=True)
    pd.concat(out, ignore_index=True).to_parquet(D / f"blocks_h{h}.parquet", index=False)


if __name__ == "__main__":
    main()
