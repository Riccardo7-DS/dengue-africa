"""Few, readable weather inputs and country climate (follow-up Phase 4: country-specific environmental relationships).

Three variables (mean temperature, log1p precipitation, soil moisture) averaged over the 9 weeks before the issue date.
    few         minus the country's 2013-2018 mean, one slope per variable
    few_split   the same split in two: change over time within the district (minus its own 2013-2018 mean) and difference
                between districts of a country (district mean minus country mean), each with its own three slopes
Scales come from Brazil 2013-2018, like every other input; unused columns up to 8 are zero.
noise.npz is the control for "any extra input helps": attc_daily of a random other district of the country, shifted
circularly by a random number of weeks. Distribution and persistence are kept; place, season and year are all wrong.

climate(countries): mean temperature and precipitation of each country, for the prior mean of its intercept. Only weather
enters, so it is known for a country without surveillance.

Usage  PYTHONPATH=src python -m bhee.slopes   -> outputs/bhee/cache_v2/{few,few_split,noise}.npz, climate.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee.attention import CACHE, K, RAW, T, raw_windows

VARS = ("t2m_mean", "tp_sum", "swvl1_mean")


def inputs(x: np.ndarray, country: np.ndarray, weeks: np.ndarray) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """x [zones, weeks, vars] -> the two inputs and the country means."""
    fit = (weeks >= np.datetime64("2013-01-01")) & (weeks <= np.datetime64("2018-12-31"))
    level = np.full((len(x), x.shape[2]), np.nan)
    ok = np.isfinite(x[:, fit]).any(1).all(1)
    level[ok] = np.nanmean(x[ok][:, fit], axis=1, dtype=np.float64)
    means = pd.DataFrame(level).groupby(country).mean()
    c = means.reindex(country).to_numpy()
    br = country == "BRAZIL"
    scale = lambda a: a / np.nanstd(a[br][:, fit].reshape(-1, a.shape[2]), axis=0, dtype=np.float64)
    within = scale(x - level[:, None])
    between = np.broadcast_to((level - c)[:, None], x.shape)
    out = {"few": scale(x - c[:, None]), "few_split": np.concatenate([within, scale(between)], axis=2)}
    pad = lambda a: np.concatenate([np.clip(a, -4, 4), np.zeros((*a.shape[:2], K - a.shape[2]))], axis=2).astype(np.float32)
    return {k: pad(v) for k, v in out.items()}, means


def scramble(x: np.ndarray, country: np.ndarray, first: int, seed: int = 0) -> np.ndarray:
    """x [zones, weeks, 8]: every district gets the series of another district of its country, shifted in time."""
    r, out = np.random.default_rng(seed), np.full_like(x, np.nan)
    n = x.shape[1] - first
    have = np.isfinite(x[:, first:]).all((1, 2))
    for c in np.unique(country):
        i = r.permutation(np.flatnonzero(have & (country == c)))
        for a, b in zip(i, np.roll(i, 1)):
            out[a, first:] = np.roll(x[b, first:], int(r.integers(n)), axis=0)
    return out


def climate(countries: list[str]) -> np.ndarray:
    """[countries, 2]: mean temperature and precipitation, standardised over all Latin American countries of the panel."""
    d = pd.read_csv(CACHE / "climate.csv", index_col=0)[["t2m_mean", "tp_sum"]]
    return ((d - d.mean()) / d.std(ddof=0)).loc[list(countries)].to_numpy()


def main() -> None:
    z = np.load(CACHE / "attc_daily.npz")
    zones, weeks = z["zone"], z["week"].astype("datetime64[D]")
    country = pd.read_parquet(CACHE / "zones.parquet").set_index("zone")["country"].reindex(zones).to_numpy(str)
    w = raw_windows(zones, weeks)
    x = w.reshape(*w.shape[:2], T, len(RAW)).mean(2)[..., [RAW.index(v) for v in VARS]]
    out, means = inputs(x, country, weeks)
    for k, v in out.items():
        v[~np.isfinite(v).all(2)] = np.nan
        np.savez(CACHE / f"{k}.npz", x=v, zone=zones, week=z["week"])
        print(k, v.shape, f"finite {np.isfinite(v[:, T:]).mean():.4f}", flush=True)
    v = scramble(z["x"], country, T)
    np.savez(CACHE / "noise.npz", x=v, zone=zones, week=z["week"])
    print("noise", v.shape, f"finite {np.isfinite(v[:, T:]).mean():.4f}", flush=True)
    means.columns = VARS
    means.to_csv(CACHE / "climate.csv")
    print(means.round(2).to_string())


if __name__ == "__main__":
    main()
