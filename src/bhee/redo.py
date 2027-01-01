"""Phases A to D again on the corrected inputs (Riccardo, 2027-01-01). Shared choices and access to the fits.

Since this commit the corrected inputs are the defaults everywhere: weeks without a report are unknown (PanelRows), weather is
the true daily ERA5 (attc_daily, bhee.era5_daily), and so are the climate part of the environment, the scrambled control and
the self-supervised encoder. The first versions of those cached files are kept in cache_v2/first_inputs; the first results stay
in outputs/bhee/{explain,priors,residual}, their code is commit f8e8580. 2025 is not read anywhere.

Fixed on 2027-01-01 before any of these analyses was run on the new inputs:
    - every question, rule, horizon, budget, metric and interval of Phases A to D stays as written in its module.
    - local-only rivals: the prior widths chosen on 2019-2021 in bhee.refit (RIVAL), with and without weather.
    - Phase A and D are given for two pairs: without weather (country_y against dry), the main one, because weather no longer
      adds a consistent gain; and with weather (attc_raw against alone), the one of the first version.
    - a conclusion of the first version is called unchanged only if sign and interval (excludes zero or not) agree on 2019-2021.
      2022-2024 has been used before, so there it is a check of the sign and no confirmation.
    - arms that need V15 wait for its retraining (Brazil labels only, corrected ERA5) and are scored with the same rules.
Fits: outputs/bhee/refit, refit_width (other prior widths), refit_seed1 (repeats of fits with R-hat above 1.05; the one that
mixed better is used).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from bhee.data import ROOT

OUT = ROOT / "outputs/bhee/redo"
FOLDERS = [ROOT / f"outputs/bhee/{n}" for n in ("refit", "refit_width", "refit_seed1")]
ALONE = {**dict.fromkeys(("1", "3", "6", "12"), "alone_half"), "full": "alone"}
DRY = {**dict.fromkeys(("1", "3", "6", "12"), "dry_half"), "full": "dry"}
PAIRS = {"dry": ("country_y", DRY), "weather": ("attc_raw", ALONE)}
KEY = ["period", "horizon", "model", "country", "budget"]


def choose(d: pd.DataFrame) -> pd.DataFrame:
    """One fit per cell: the lowest R-hat (none for budget 0 and variational fits, which were run once)."""
    return d.sort_values("fit_max_rhat", na_position="last", kind="stable").drop_duplicates(KEY)


@lru_cache
def fits() -> pd.DataFrame:
    out = []
    for f in (x for d in FOLDERS for x in sorted(d.glob("[VAB]/scores_*.csv"))):
        tag = f.stem.removeprefix("scores_")
        if f.with_name(f"done_{tag}").exists():
            out.append(pd.read_csv(f).assign(path=str(f.parent), tag=tag))
    d = pd.concat(out, ignore_index=True)
    return choose(d.assign(budget=d["budget"].astype(str))[[*KEY, "n_fit", "fit_max_rhat", "path", "tag"]])


def select(p: str, h: int, m: str) -> pd.DataFrame:
    d = fits()
    d = d[(d["period"] == p) & (d["horizon"] == h) & (d["model"] == m)]
    if d.empty:
        raise FileNotFoundError(f"no finished fits of {m}, {p}, h={h}")
    return d


@lru_cache(maxsize=4)
def _file(path: str, tag: str) -> pd.DataFrame:
    return pd.read_parquet(Path(path) / f"rows_{tag}.parquet").assign(budget=lambda d: d["budget"].astype(str))


def rows(p: str, h: int, m: str) -> pd.DataFrame:
    """Scored forecasts of one model, every cell from its chosen fit."""
    out = []
    for (path, tag), g in select(p, h, m).groupby(["path", "tag"]):
        r = _file(path, tag)
        r = r[r["model"] == m]
        out.append(r[pd.MultiIndex.from_frame(r[["country", "budget"]]).isin(list(zip(g["country"], g["budget"])))])
    return pd.concat(out, ignore_index=True)


def draws(p: str, h: int, m: str, c: str, b: str) -> dict:
    d = select(p, h, m)
    q = d[(d["country"] == c) & (d["budget"] == b)].iloc[0]
    return dict(np.load(Path(q["path"]) / f"draws_{q['tag']}" / f"{c.replace(' ', '_')}_{m}_{b}.npz"))
