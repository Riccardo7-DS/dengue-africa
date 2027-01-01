"""Phase B: does V15 give a better prior for the district-level endemic intercept?

Arms (all attc_raw plus a district intercept u_i): p4_unit N(0, tau^2); p4_env, p4_shuffled, p4_gtrained, p4_grandom0-4
N(w'z_i, tau^2) with z = 8 components of the raw environment, of another district's environment, of the trained V15 and of
five untrained copies. none: attc_raw. Budgets 0, 1, 3, 6 months, 1 and 4 weeks ahead, 2019-2021, nine countries.
Rule fixed on 2026-12-29 before scoring: V15 passes only if the 95% intervals of its log score gain exclude zero against
none, p4_env AND the mean of the untrained copies (over all budgets). Only then the design is extended to season and
persistence and confirmed on 2022-2024.

Usage  PYTHONPATH=src python -m bhee.priors_test  -> outputs/bhee/redo/priors/gains.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee import redo
from bhee.explain import WEIGHT
from bhee.season_test import cells

RANDOM = tuple(f"p4_grandom{i}" for i in range(5))
MODELS = ("attc_raw", "p4_unit", "p4_env", "p4_shuffled", "p4_gtrained", *RANDOM)
BUDGETS = ("0", "1", "3", "6")
PAIRS = (("p4_gtrained", "attc_raw"), ("p4_gtrained", "p4_env"), ("p4_gtrained", "random"), ("p4_gtrained", "p4_unit"), ("p4_gtrained", "p4_shuffled"),
         ("p4_env", "p4_unit"), ("p4_env", "p4_shuffled"), ("random", "p4_unit"), ("p4_unit", "attc_raw"))


def load() -> pd.DataFrame:
    """Arms of V15 are left out until all their fits exist."""
    f = redo.fits()
    f = f[f["period"].isin(["V", "A"]) & f["horizon"].isin([1, 4]) & f["budget"].isin(BUDGETS)]
    n = f.groupby("model").size().reindex(MODELS, fill_value=0)
    print("fits per arm (144 = complete):", n.to_dict())
    out = []
    for p in ("V", "A"):
        for h in (1, 4):
            for m in n.index[n == 144]:
                r = redo.rows(p, h, m)
                r = r[r["budget"].isin(BUDGETS)]
                r["ae"], r["out95"], r["n"] = (r["median"] - r["y"]).abs(), (np.abs(r["pit"] - 0.5) > 0.475).astype(float), 1.0
                r["block"] = (r["week"] - pd.Timestamp("2019-01-07")).dt.days // 56
                out.append(r.groupby(["country", "budget", "block"])[["log_score", "crps", "ae", "out95", "n"]].sum().reset_index().assign(period=p, horizon=h, model=m))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    v, rows = cells(load()), []
    have = {x[4] for x in v}
    for k in {x[:4] for x in v} if set(RANDOM) <= have else ():
        v[(*k, "random")] = np.mean([v[(*k, m)] for m in RANDOM], 0)
    have |= {x[4] for x in v}
    for a, b in (x for x in PAIRS if set(x) <= have):
        for by, vals in (("all", [None]), ("budget", ["0", "1", "3", "6"]), ("horizon", [1, 4]), ("country", sorted({x[1] for x in v}))):
            for u in vals:
                j = {"budget": 3, "horizon": 2, "country": 1}.get(by)
                k = [x[:4] for x in v if x[4] == a and (u is None or x[j] == u)]
                w = np.array([WEIGHT[x[0]] for x in k])
                m = np.tensordot(w / w.sum(), np.stack([v[(*x, a)] - v[(*x, b)] for x in k]), 1)
                rows += [{"model": a, "rival": b, "by": by, "value": u or "all", "metric": n, "est": m[0, i], "lo": np.quantile(m[1:, i], 0.025),
                          "hi": np.quantile(m[1:, i], 0.975)} for i, n in enumerate(("log_score", "crps", "ae", "out95"))]
    t = pd.DataFrame(rows)
    (redo.OUT / "priors").mkdir(parents=True, exist_ok=True)
    t.to_csv(redo.OUT / "priors/gains.csv", index=False)
    t["s"] = [f"{x:+.3f} [{a:+.3f},{b:+.3f}]" for x, a, b in zip(t["est"], t["lo"], t["hi"])]
    with pd.option_context("display.width", 250):
        q = t[t["metric"].isin(["log_score", "crps"]) & (t["by"] != "country")]
        print(q.pivot(index=["model", "rival"], columns=["metric", "by", "value"], values="s").T.to_string())


if __name__ == "__main__":
    main()
