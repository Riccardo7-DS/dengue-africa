"""Selection rule of the follow-up experiments, on the development period 2019-2021 (periods V and A of run_phase1).

Gain = difference in mean log score between two models on identical district-weeks, first within each cell (horizon,
budget, country), then averaged with equal weight over the cells and the two periods weighted by their length. 95%
interval: 8-week blocks resampled within each country; one draw of blocks serves all horizons and budgets of the country,
because they share the same outbreaks. A variant advances only if its interval excludes zero against the reference AND
against its own control. 2022-2024 and 2025 are not read here.

Usage  PYTHONPATH=src python -m bhee.compare_variants --pairs dec_clim_anom:attc_raw dec_clim_anom:dec_clim ...
Output outputs/bhee/followup/<name>.csv: pair, by (all, horizon, budget, period, country), gain, lo, hi, cells won
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bhee.data import ROOT

CELL = ["period", "country", "horizon", "budget"]
FOLDERS = [ROOT / f"outputs/bhee/{d}" for d in ("phase1_v4", "phase3", "phase4", "followup")]
WEIGHT = {"V": 14.0, "A": 22.0}                                      # months


def load(models: set[str], periods: list[str]) -> pd.DataFrame:
    out = []
    for p in periods:
        for d in FOLDERS:
            for f in sorted((d / p).glob("rows_h*.parquet")):
                if f.stem.split("_", 2)[2] in models:
                    out.append(pd.read_parquet(f, columns=[*CELL, "model", "zone", "week", "log_score"]))
    d = pd.concat(out, ignore_index=True)
    if d.duplicated([*CELL, "model", "zone", "week"]).any():
        raise ValueError("a model has more than one row per district-week")
    return d


def unconverged(models: set[str], periods: list[str], limit: float = 1.05) -> pd.DataFrame:
    """Cells whose local NUTS fit kept R-hat > limit after its refit."""
    out = []
    for p in periods:
        for d in FOLDERS:
            for f in sorted((d / p).glob("scores_h*.csv")):
                if f.stem.split("_", 2)[2] in models:
                    x = pd.read_csv(f)
                    if "fit_max_rhat" in x:
                        out.append(x.loc[x["fit_max_rhat"] > limit, [*CELL, "model"]])
    d = pd.concat(out, ignore_index=True)
    return d.assign(budget=d["budget"].astype(str))


def cell_sums(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Per cell and 8-week block: summed difference a - b and row count, over district-weeks both models have."""
    k = [*CELL, "zone", "week"]
    m = d[d["model"] == a].merge(d[d["model"] == b], on=k, suffixes=("", "_b"), validate="one_to_one")
    m["diff"] = m["log_score"] - m["log_score_b"]
    m["block"] = (m["week"] - pd.Timestamp("2019-01-07")).dt.days // 56
    return m.groupby([*CELL, "block"])["diff"].agg(["sum", "size"]).reset_index()


def gains(s: pd.DataFrame, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Gain of every cell in the data (column 0) and in n block resamples."""
    rng, out, draws = np.random.default_rng(seed), {}, {}
    for key, g in s.groupby(CELL):
        blocks = np.sort(s.loc[(s["period"] == key[0]) & (s["country"] == key[1]), "block"].unique())
        if key[:2] not in draws:
            draws[key[:2]] = rng.integers(0, len(blocks), (n, len(blocks)))
        g = g.set_index("block").reindex(blocks, fill_value=0)
        x, c = g["sum"].to_numpy(float), g["size"].to_numpy(float)
        k = draws[key[:2]]
        out[key] = np.r_[x.sum() / c.sum(), x[k].sum(1) / np.maximum(c[k].sum(1), 1)]
    return pd.DataFrame(out).T.rename_axis(CELL)


def summary(g: pd.DataFrame, by: str | None) -> pd.DataFrame:
    rows = []
    for v, x in ([("all", g)] if by is None else g.groupby(level=by)):
        w = x.index.get_level_values("period").map(WEIGHT).to_numpy(float)
        m = (x.to_numpy() * w[:, None]).sum(0) / w.sum()
        rows.append({"by": by or "all", "value": v, "gain": m[0], "lo": np.quantile(m[1:], 0.025), "hi": np.quantile(m[1:], 0.975),
                     "cells": len(x), "won": int((x[0] > 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", nargs="+", required=True, help="variant:rival")
    ap.add_argument("--periods", nargs="+", default=["V", "A"], choices=list(WEIGHT))
    ap.add_argument("--budgets", nargs="+")
    ap.add_argument("--name", default="gains")
    ap.add_argument("--converged", action="store_true", help="drop a cell from a pair if either model's fit did not converge")
    ap.add_argument("--folders", nargs="+", help="read these folders of outputs/bhee instead, e.g. followup_low")
    a = ap.parse_args()
    if a.folders:
        FOLDERS[:] = [ROOT / f"outputs/bhee/{d}" for d in a.folders]
    pairs = [p.split(":") for p in a.pairs]
    d = load({m for p in pairs for m in p}, a.periods)
    d["budget"] = d["budget"].astype(str)
    if a.budgets:
        d = d[d["budget"].isin(a.budgets)]
    out, bad = [], unconverged({m for p in pairs for m in p}, a.periods)
    print(f"{len(bad)} fits not converged" + (", dropped" if a.converged else ", kept"))
    for x, y in pairs:
        c = cell_sums(d, x, y)
        if a.converged:
            k = pd.MultiIndex.from_frame(bad.loc[bad["model"].isin([x, y]), CELL])
            c = c[~pd.MultiIndex.from_frame(c[CELL]).isin(k)]
        g = gains(c)
        out.append(pd.concat([summary(g, by) for by in (None, "period", "horizon", "budget", "country")]).assign(variant=x, rival=y))
    r = pd.concat(out, ignore_index=True)
    r.to_csv(ROOT / f"outputs/bhee/followup/{a.name}.csv", index=False)
    r["s"] = [f"{g:+.3f} [{l:+.3f},{h:+.3f}] {w}/{c}" for g, l, h, w, c in zip(r["gain"], r["lo"], r["hi"], r["won"], r["cells"])]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
        for by, g in r.groupby("by", sort=False):
            print(g.pivot(index=["variant", "rival"], columns="value", values="s").to_string(), "\n")


if __name__ == "__main__":
    main()
