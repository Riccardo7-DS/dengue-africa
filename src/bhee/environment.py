"""Raw environmental description of every district, read straight from the source maps (Phase 4).

The Phase 3 values (raw_static, raw_lc, raw_viirs of bhee.extract_embeddings) went through V15's 4.27-degree tiles. Until
2026-12-27 the layers of a tile at the edge of a map were stretched, so those values are wrong in northern Mexico
(30.3 N and beyond) and, for land cover, near Recife. Here every map is matched to the label grid by coordinates.

Blocks, all from data up to 2018:
    climate    mean and annual cycle of 6 weekly ERA5 variables, 2012-2018 (outputs/adapt/era5_units)
    terrain    elevation, slope, log travel time to a city, log population density
    land       shares of the IGBP land classes 1-16 in 2018, water left out
    lights     log mean VIIRS night-time radiance, 2018
The surveillance-capacity map is left out on purpose: it describes reporting, not the environment.
Reduced to 8 components with bhee.covariates.reduce_blocks (centred by country, equal weight per block, PCA on Brazil).

Usage  PYTHONPATH=src python -m bhee.environment -> outputs/bhee/cache_v2/{environment_raw,static_env,static_shuffled}.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee.data import CACHE, ROOT, PanelRows

CELL = 1 / 24
FAO = ROOT / "data/FAO"
VIIRS = [ROOT / f"data/modis/VIIRS_nightlight{s}" for s in ("", "_north", "_west")]
LAND = ROOT / "data/land_cover_latam_ext/MCD12Q1_latin_america_2018.nc"


def cells() -> pd.DataFrame:
    """Label-grid cells that belong to a district: lat, lon, zone, pop, w (relative cell area)."""
    z = np.load(ROOT / "outputs/adapt/era5_units/label_cells.npz")
    return pd.DataFrame({"lat": z["lat"], "lon": z["lon"], "zone": z["code"], "pop": z["pop"],
                         "w": np.cos(np.deg2rad(z["lat"]))})


def sample(path, lat: np.ndarray, lon: np.ndarray, step: float | None = None) -> np.ndarray:
    """Band 1 at the given points (NaN outside the map or without data). step: first average to cells of that size."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as r:
        b, n = r.bounds, r.shape
        if step:
            n = (round((b.top - b.bottom) / step), round((b.right - b.left) / step))
        a = r.read(1, out_shape=n, resampling=Resampling.average if step else Resampling.nearest, masked=True)
    a = np.ma.filled(a.astype(np.float32), np.nan)
    i = np.floor((b.top - lat) / (b.top - b.bottom) * n[0]).astype(int)
    j = np.floor((lon - b.left) / (b.right - b.left) * n[1]).astype(int)
    ok = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1])
    return np.where(ok, a[np.clip(i, 0, n[0] - 1), np.clip(j, 0, n[1] - 1)], np.nan)


def district_mean(v: np.ndarray, zone: np.ndarray, w: np.ndarray) -> pd.Series:
    ok = np.isfinite(v)
    g = pd.DataFrame({"zone": zone[ok], "vw": v[ok] * w[ok], "w": w[ok]}).groupby("zone").sum()
    return g["vw"] / g["w"]


def land_shares(c: pd.DataFrame) -> pd.DataFrame:
    """Share of each land class among the land pixels of a district; pixels are matched to the label cell they fall in."""
    import xarray as xr
    ds = xr.open_dataset(LAND)
    a, lat, lon = ds["LC_Type1"].squeeze().values, ds["lat"].values, ds["lon"].values
    ref = c["lat"].iloc[0], c["lon"].iloc[0]                            # the label grid is regular: index by whole cells
    row, col = (np.rint((c[k].to_numpy() - r) / CELL).astype(int) for k, r in zip(("lat", "lon"), ref))
    grid = np.full((np.ptp(row) + 1, np.ptp(col) + 1), -1, np.int64)
    zones, zi = np.unique(c["zone"], return_inverse=True)
    grid[row - row.min(), col - col.min()] = zi
    pi, pj = np.rint((lat - ref[0]) / CELL).astype(int) - row.min(), np.rint((lon - ref[1]) / CELL).astype(int) - col.min()
    ii, jj = np.flatnonzero((pi >= 0) & (pi < grid.shape[0])), np.flatnonzero((pj >= 0) & (pj < grid.shape[1]))
    z = grid[np.ix_(pi[ii], pj[jj])]
    k = np.nan_to_num(a[np.ix_(ii, jj)], nan=0).astype(int)
    ok = (z >= 0) & (k >= 1) & (k <= 16)
    n = np.bincount(z[ok] * 17 + k[ok], minlength=len(zones) * 17).reshape(-1, 17)[:, 1:].astype(float)
    n[n.sum(1) == 0] = np.nan
    return pd.DataFrame(n / n.sum(1, keepdims=True), index=pd.Index(zones, name="zone"), columns=[f"lc{i}" for i in range(1, 17)])


def lights(c: pd.DataFrame) -> pd.Series:
    lat, lon = c["lat"].to_numpy(), c["lon"].to_numpy()
    total, n = np.zeros(len(c)), np.zeros(len(c))
    for m in range(1, 13):
        v = np.full(len(c), np.nan)
        for d in VIIRS:                                                 # the first map with data counts, as in V15
            x = sample(d / f"VNP46A3_2018{m:02d}01.tif", lat, lon, CELL)
            v = np.where(np.isfinite(v), v, x)
        ok = np.isfinite(v)
        total[ok] += v[ok]
        n[ok] += 1
    mean = np.divide(total, n, out=np.full(len(c), np.nan), where=n > 0)
    return np.log1p(district_mean(mean, c["zone"].to_numpy(), c["w"].to_numpy()).clip(lower=0))


def build() -> None:
    from bhee.analyse_embeddings import raw_era5
    from bhee.covariates import N_STATIC, reduce_blocks
    zt = PanelRows().panel.zones
    zones, country = zt["zone"].to_numpy(), zt["country"].to_numpy(str)
    c = cells()
    m = lambda v: district_mean(np.asarray(v, float), c["zone"].to_numpy(), c["w"].to_numpy())
    t = {n: m(sample(FAO / f, c["lat"].to_numpy(), c["lon"].to_numpy())) for n, f in
         (("elevation", "elevation.tif"), ("slope", "slope_mean.tif"), ("travel", "travel_time_log1p.tif"))}
    g = c.groupby("zone")
    t["density"] = np.log1p(g["pop"].sum() / (g["w"].sum() * (CELL * 111.2) ** 2))
    clim = pd.DataFrame(raw_era5(zones), index=zones)
    blocks = {"climate": clim, "terrain": pd.DataFrame(t).reindex(zones), "land": land_shares(c).reindex(zones),
              "lights": lights(c).reindex(zones).to_frame("lights")}
    pd.concat({k: v.rename(columns=str) for k, v in blocks.items()}, axis=1).pipe(
        lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).rename_axis("zone").to_parquet(CACHE / "environment_raw.parquet")
    for k, v in blocks.items():
        print(k, v.shape, "districts with a missing value", int(v.isna().any(axis=1).sum()), flush=True)
    z = reduce_blocks([v.to_numpy(float) for v in blocks.values()], country, "BRAZIL")
    cols = [f"z{i}" for i in range(N_STATIC)]
    pd.DataFrame(z, index=pd.Index(zones, name="zone"), columns=cols).to_parquet(CACHE / "static_env.parquet")
    # control: the same descriptions, given to the wrong districts of the same country
    rng, s = np.random.default_rng(0), z.copy()
    for k in np.unique(country):
        i = np.flatnonzero(country == k)
        s[i] = z[rng.permutation(i)]
    pd.DataFrame(s, index=pd.Index(zones, name="zone"), columns=cols).to_parquet(CACHE / "static_shuffled.parquet")


if __name__ == "__main__":
    build()
