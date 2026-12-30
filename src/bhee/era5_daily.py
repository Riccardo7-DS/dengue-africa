"""Weekly district ERA5-Land from true daily statistics, and the weather input of the main models built from it.

The first table (scripts/adapt/era5_unit_weeks.py) had one value per day, 00 UTC, for temperature, humidity and soil
moisture. Here they come from scripts/download_era5_daily_stats.py (24 hourly values of the UTC day). Rain is taken from the
first table: its 00 UTC value is the previous day's total and was already moved back one day.
Weeks run Monday to Sunday; districts, cells and population weights are those of the first table.
    t2m_mean, rh_mean, swvl1_mean   mean of the 7 daily means
    t2m_min, t2m_max                lowest daily minimum, highest daily maximum
weather then repeats bhee.attention's attc_raw (9 weeks, 6 variables, country means removed, 8 components with the scaling and
PCA of Brazil 2013-2018) and writes attc_daily.npz. attc_raw.npz stays as it is.

Usage  PYTHONPATH=src python -m bhee.era5_daily units [--years 2012-2024]     resumable per field and year
       PYTHONPATH=src python -m bhee.era5_daily weather                       table, comparison with the first one, attc_daily
       python -m bhee.run_phase1 ... --weather attc_daily
Output outputs/bhee/era5_daily/{<field>_<year>.npz, unit_week.parquet}, outputs/bhee/cache_v2/attc_daily.npz
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from bhee.attention import CACHE, ROOT, T, raw_windows, reduce

SRC = ROOT / "data/ERA5/Latin_america_daily_stats"
OLD = ROOT / "outputs/adapt/era5_units/era5_unit_week.parquet"
OUT = ROOT / "outputs/bhee/era5_daily"
FIELDS = {"t2m_mean": np.nanmean, "t2m_min": np.nanmin, "t2m_max": np.nanmax, "rh_mean": np.nanmean, "swvl1_mean": np.nanmean}


def nearest(axis: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Index of the nearest value of an ascending axis."""
    i = np.clip(np.searchsorted(axis, x), 1, len(axis) - 1)
    return i - ((x - axis[i - 1]) < (axis[i] - x))


def unit_means(field: np.ndarray, unit: np.ndarray, cell: np.ndarray, pop: np.ndarray, n_units: int) -> np.ndarray:
    """[days, units] population-weighted mean of field [days, cells] over each unit's label cells with a finite value."""
    W = sparse.csr_matrix((pop, (unit, cell)), shape=(n_units, field.shape[1]))
    ok = np.isfinite(field)
    num, den = W @ np.where(ok, field, 0.0).T.astype(float), W @ ok.T.astype(float)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan).T


def units(years: range) -> None:
    import xarray as xr
    sys.path.insert(0, str(ROOT / "scripts" / "adapt"))
    from era5_unit_weeks import Era5UnitConfig, LabelGrid
    g = LabelGrid(Era5UnitConfig())
    OUT.mkdir(parents=True, exist_ok=True)
    for y in years:
        for f in FIELDS:
            src, out = SRC / f / f"era5land_{f}_{y}.nc", OUT / f"{f}_{y}.npz"
            if out.exists() or not src.exists():
                continue
            with xr.open_dataset(src) as ds:
                ds = ds.sortby("latitude")
                yi, xi = nearest(ds.latitude.values, g.lat), nearest(ds.longitude.values, g.lon)
                used, cell = np.unique(yi * ds.longitude.size + xi, return_inverse=True)
                days = pd.DatetimeIndex(ds.valid_time.values).normalize()
                if len(days) != 365 + pd.Timestamp(y, 1, 1).is_leap_year:
                    raise ValueError(f"{src.name}: {len(days)} days")
                v = ds[next(iter(ds.data_vars))].values.reshape(len(days), -1)[:, used]
            x = unit_means(v, g.unit_idx, cell, g.pop.astype(float), len(g.units)) - (273.15 if f.startswith("t2m") else 0.0)
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, x=x.astype(np.float32), day=days.values.astype("datetime64[D]"), zone=g.units)
            tmp.replace(out)
            print(f, y, x.shape, f"finite {np.isfinite(x).mean():.4f}, {np.nanmin(x):.2f} to {np.nanmax(x):.2f}", flush=True)


def weekly(years: range) -> pd.DataFrame:
    """One row per district and complete week, rain from the first table."""
    out = None
    for f, how in FIELDS.items():
        z = [np.load(OUT / f"{f}_{y}.npz") for y in years]
        day, x = np.concatenate([a["day"] for a in z]), np.concatenate([a["x"] for a in z])
        if not (np.diff(day).astype(int) == 1).all():
            raise ValueError("days are missing")
        first = (7 - pd.Timestamp(day[0]).weekday()) % 7                   # from the first Monday, whole weeks only
        n = (len(day) - first) // 7
        a = x[first:first + 7 * n].reshape(n, 7, -1)
        ok = np.isfinite(a).all((0, 1))
        w = np.full((n, a.shape[2]), np.nan, np.float32)
        w[:, ok] = how(a[:, :, ok], axis=1)
        zone = z[0]["zone"]
        t = pd.DataFrame({"zone": np.tile(zone, n), "week": np.repeat(day[first:first + 7 * n:7].astype("datetime64[ns]"), len(zone)), f: w.ravel()})
        out = t if out is None else out.assign(**{f: t[f]})
    rain = pd.read_parquet(OLD, columns=["zone", "week", "tp_sum"])
    return out.dropna().merge(rain, on=["zone", "week"], how="left", validate="1:1")


def weather(years: range) -> None:
    d = weekly(years)
    d.to_parquet(OUT / "unit_week.parquet", index=False)
    lab = pd.read_parquet(CACHE / "zones.parquet").set_index("zone")["country"]
    m = d.merge(pd.read_parquet(OLD), on=["zone", "week"], suffixes=("", "_old"))
    m["country"] = m["zone"].map(lab)
    print(f"{len(d):,} district-weeks, {d['zone'].nunique()} districts, {d['week'].min().date()} to {d['week'].max().date()}, no rain in {d['tp_sum'].isna().sum()}")
    print("new minus old: mean difference, correlation of district-weeks within countries")
    for f in FIELDS:
        a, b = (m[c] - m.groupby("country")[c].transform("mean") for c in (f, f + "_old"))
        print(f"   {f:11s} {(m[f] - m[f + '_old']).mean():+.3f}   r = {a.corr(b):.3f}")
    z = np.load(CACHE / "attc_raw.npz")
    zones, weeks = z["zone"], z["week"].astype("datetime64[D]")
    x = reduce(raw_windows(zones, weeks, OUT / "unit_week.parquet"), lab.reindex(zones).to_numpy(str), weeks, False)
    lost = np.isfinite(z["x"]).all(2) & ~np.isfinite(x).all(2)
    print(f"weeks {weeks[0]} to {weeks[-1]}, finite {np.isfinite(x[:, T:]).mean():.4f}, old {np.isfinite(z['x'][:, T:]).mean():.4f}, "
          f"lost {lost.sum()} district-weeks, latest {weeks[lost.any(0)].max() if lost.any() else None}")
    np.savez(CACHE / "attc_daily.npz", x=x.astype(np.float32), zone=zones, week=weeks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("units", "weather"))
    ap.add_argument("--years", default="2012-2024")
    a = ap.parse_args()
    y = range(int(a.years[:4]), int(a.years[-4:]) + 1)
    {"units": units, "weather": weather}[a.step](y)
