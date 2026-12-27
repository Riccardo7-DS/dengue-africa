"""Raw ERA5 split into long-term level, expected season and anomaly (follow-up Phase 2).

Per district and variable, weekly values of 2000-2025 (precipitation in log1p). For a week in calendar year Y the
expectation is a harmonic regression (3 harmonics) on that district's weeks before 1 January of Y, so nothing at or after
the issue date enters it:
    raw = level (regression mean) + season (harmonics) + anomaly (rest), exactly.
A warming trend since 2000 is therefore part of the anomaly. Each part is laid out like attc_raw (the 9 weeks before the
issue date, 6 variables) and reduced the same way: centred by country, scaling and PCA fitted on Brazil 2013-2018, 8
components. The level has only 6 channels; it is padded with zeros.
    dec_level, dec_seas, dec_anom   the parts;   dec_clim   level + season: the weather one expects
    dec_anomold                     control: the district's anomalies 261 weeks (5 years) earlier
    dec_rawold                      control for attc_raw itself: expected weather of the right weeks plus those old
                                    anomalies in one input, so capacity and variance match and only the true weather is gone
Usage  PYTHONPATH=src python -m bhee.anomalies   -> outputs/bhee/cache_v2/dec_*.npz
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhee.attention import CACHE, EMB, K, RAW, ROOT, T, reduce

FIRST, SHIFT, HARMONICS = 2000, 261, 3


def harmonics(weeks: np.ndarray) -> np.ndarray:
    """[weeks, 1 + 2 HARMONICS]: intercept and annual harmonics at the middle of each week."""
    t = (weeks.astype("datetime64[D]").astype(float) + 3) / 365.2425 * 2 * np.pi
    return np.column_stack([np.ones(len(t))] + [f(k * t) for k in range(1, HARMONICS + 1) for f in (np.sin, np.cos)])


def split(a: np.ndarray, weeks: np.ndarray, first_year: int) -> dict[str, np.ndarray]:
    """a [zones, weeks, vars] without gaps -> level, season and anomaly of every week from `first_year` on (else NaN)."""
    X, year = harmonics(weeks), weeks.astype("datetime64[Y]").astype(int) + 1970
    out = {k: np.full(a.shape, np.nan, np.float32) for k in ("level", "seas", "anom")}
    for y in range(first_year, year.max() + 1):
        # a week belongs to the past only when all its days do
        past, now = weeks + np.timedelta64(6, "D") < np.datetime64(f"{y}-01-01"), year == y
        B = np.einsum("pw,zwv->pzv", np.linalg.pinv(X[past]), a[:, past])
        out["level"][:, now] = B[0][:, None]
        out["seas"][:, now] = np.einsum("wp,pzv->zwv", X[now][:, 1:], B[1:])
    out["anom"] = (a - out["level"] - out["seas"]).astype(np.float32)
    return out


def windows(a: np.ndarray, at: np.ndarray) -> np.ndarray:
    """[zones, len(at), T * vars]: the weeks at-T .. at-1."""
    return np.concatenate([a[:, at - T + j] for j in range(T)], axis=2)


def main() -> None:
    z = np.load(CACHE / "attc_raw.npz")
    zones, issue = z["zone"], z["week"].astype("datetime64[D]")
    country = pd.read_parquet(CACHE / "zones.parquet").set_index("zone")["country"].reindex(zones).to_numpy(str)
    d = pd.read_parquet(ROOT / "outputs/adapt/era5_units/era5_unit_week.parquet", columns=["zone", "week", *RAW])
    d = d[d["week"].dt.year >= FIRST]
    d["tp_sum"] = np.log1p(d["tp_sum"])
    weeks = pd.date_range(d["week"].min(), issue[-1], freq="7D").to_numpy().astype("datetime64[D]")
    zi, wi = pd.Index(zones).get_indexer(d["zone"]), pd.DatetimeIndex(weeks).get_indexer(d["week"])
    ok = (zi >= 0) & (wi >= 0)
    a = np.full((len(zones), len(weeks), len(RAW)), np.nan)
    a[zi[ok], wi[ok]] = d.loc[ok, list(RAW)].to_numpy()
    have = np.isfinite(a).all((1, 2))
    print(f"{have.sum()} of {len(zones)} districts have complete ERA5; the others stay missing", flush=True)
    p = split(a[have], weeks, 2006)
    at = pd.DatetimeIndex(weeks).get_indexer(issue)
    share = {k: v[:, at[at >= 0]].reshape(-1, len(RAW)).var(0) for k, v in p.items()}
    print(pd.DataFrame(share, index=RAW).pipe(lambda s: s.div(s.sum(1), axis=0)).round(3).to_string(), flush=True)

    def save(name, x):
        full = np.full((len(zones), *x.shape[1:]), np.nan, np.float32)
        full[have] = x
        r = reduce(full, country, issue, False)
        r = np.concatenate([r, np.zeros((*r.shape[:2], K - r.shape[2]), r.dtype)], axis=2)
        r[~have] = np.nan
        np.savez(CACHE / f"dec_{name}.npz", x=r.astype(np.float32), zone=zones, week=z["week"])
        print(name, r.shape, f"finite {np.isfinite(r).mean():.4f}", flush=True)

    save("level", p["level"][:, at - 1])
    save("seas", windows(p["seas"], at))
    save("clim", windows(p["level"] + p["seas"], at))
    save("anom", windows(p["anom"], at))
    save("anomold", windows(p["anom"], at - SHIFT))
    save("rawold", windows(p["level"] + p["seas"], at) + windows(p["anom"], at - SHIFT))


if __name__ == "__main__":
    main()
