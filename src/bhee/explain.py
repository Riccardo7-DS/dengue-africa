"""Phase A tables from the block swaps of bhee.decompose: contributions, mean against dispersion, extreme weeks.

Cells (country x horizon x budget) get equal weight, periods as in compare_variants; 95% intervals from 8-week blocks within
country, one draw of blocks for all cells of a country and period. Positive = global better: log score difference; crps and
ae as differences of log means (cells differ in scale), so 0.05 is about 5% lower error.
`rows30`: only cells with 30+ local rows. Usage: PYTHONPATH=src python -m bhee.explain -> outputs/bhee/redo/explain/{parts,parts_country}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee.confirm import SHORT
from bhee.decompose import METRICS, OUT, names, shapley, subsets

GROUPS = {"2019-2021": ("V", "A"), "2022-2024": ("B",)}
WEIGHT = {"V": 14.0, "A": 22.0, "B": 36.0}


def cell_values(d: pd.DataFrame, n: int = 1000, seed: int = 0) -> dict:
    """(period, country, horizon, budget) -> {(kind, parts): [1 + n, metrics]} of mean scores, resampled by block."""
    out = {}
    for (p, c), q in d.groupby(["period", "country"]):
        bl = np.sort(q["block"].unique())
        W = np.vstack([np.ones(len(bl)), *(np.bincount(k, minlength=len(bl)) for k in np.random.default_rng(seed).integers(0, len(bl), (n, len(bl))))])
        for (h, b), g in q.groupby(["horizon", "budget"]):
            v = {}
            for k, r in g.groupby(["kind", "parts"]):
                x = r.set_index("block")[[*METRICS, "n"]].reindex(bl, fill_value=0).to_numpy(float)
                s = W @ x
                m = s[:, :3] / np.maximum(s[:, 3:], 1)
                v[k] = np.c_[m[:, 0], -np.log(np.maximum(m[:, 1:], 1e-6))]
            out[p, c, h, b] = v
    return out


def effects(v: dict, of: list[str]) -> dict[str, np.ndarray]:
    sw = {s: v["swap", "+".join(s)] for s in subsets(of)}
    full, none, mean = tuple(of), (), tuple(x for x in of if x != "dispersion")
    return {"gain (joint draws)": v["joint", "G"] - v["joint", "L"], "gain (swapped draws)": sw[full] - sw[none],
            **shapley(sw, of),
            "mean only": sw[mean] - sw[none], "dispersion only": sw[("dispersion",)] - sw[none],
            "swap cost G": v["joint", "G"] - sw[full], "swap cost L": v["joint", "L"] - sw[none]}


def table(cells: dict, keep, of: list[str]) -> pd.DataFrame:
    k = [c for c in cells if keep(c)]
    w = np.array([WEIGHT[c[0]] for c in k])
    e = [effects(cells[c], of) for c in k]
    rows = []
    for name in e[0]:
        m = np.tensordot(w / w.sum(), np.stack([x[name] for x in e]), 1)
        for j, met in enumerate(METRICS):
            rows.append({"part": name, "metric": met, "est": m[0, j], "lo": np.quantile(m[1:, j], 0.025), "hi": np.quantile(m[1:, j], 0.975), "cells": len(k)})
    return pd.DataFrame(rows)


def main() -> None:
    d = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*/blocks_h*.parquet"))], ignore_index=True)
    out, by = [], []
    for pair, sel in ((p, s) for p in d["pair"].unique() for s in ("all", "extreme")):
        q, of = d[(d["weeks"] == sel) & (d["pair"] == pair)], names(pair)
        cells = cell_values(q)
        n_fit = q.groupby(["period", "country", "horizon", "budget"])["n_fit_g"].first()
        for g, ps in GROUPS.items():
            for lab, f in (("1-12 months", lambda c: c[3] in SHORT), ("rows30", lambda c: c[3] in SHORT and n_fit[c] >= 30),
                           ("full", lambda c: c[3] == "full")):
                out.append(table(cells, lambda c: c[0] in ps and f(c), of).assign(pair=pair, periods=g, cells_used=lab, weeks=sel))
            if sel == "all":
                by += [table(cells, lambda c: c[0] in ps and c[3] in SHORT and c[1] == k, of).assign(pair=pair, periods=g, country=k)
                       for k in q["country"].unique()]
    out, by = pd.concat(out), pd.concat(by)
    out.to_csv(OUT / "parts.csv", index=False)
    by.to_csv(OUT / "parts_country.csv", index=False)
    s = out.assign(s=[f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(out["est"], out["lo"], out["hi"])])
    with pd.option_context("display.width", 250):
        for (z, w, u), g in s.groupby(["pair", "weeks", "cells_used"], sort=False):
            print(z, w, u, "\n", g.pivot(index="part", columns=["periods", "metric"], values="s").reindex(g["part"].unique()).to_string(), "\n")
        print(by[by["metric"] != "ae"].pivot(index="part", columns=["pair", "metric", "periods", "country"], values="est").reindex(by["part"].unique()).round(2).T.to_string())


if __name__ == "__main__":
    main()
