"""Environmental covariates of the narrow Phase 3.

weather(panel, d)   raw ERA5 per district-week: EE3's 8 terms (t2m, rh, log1p tp, swvl1 of the two calendar months before
                    the origin month), minus the country's 2013-2018 mean, in units of the average within-country sd.
                    The means use weather only, never labels, so they are available for a country without surveillance.
                    The country intercept keeps the level: reporting and climate are not separable between countries.
attention(name, d)  8 components of the 9 weeks before the issue date, after V15's temporal attention (trained,
                    random) or of the raw weekly ERA5 (raw); see bhee.attention.
static(kind)        8 components per district for the incidence level, from inputs up to 2018:
                      raw      ERA5 climatology, static stack, land cover, night lights as V15 received them
                      trained  the matching S1 encoder outputs;   random  the same encoders before training
                    Centred by country. Block scaling and PCA are fitted on Brazil alone: it is the only country the S1
                    encoders were trained on, and it is always a source country, because it is excluded as a target here.
Usage  PYTHONPATH=src python -m bhee.covariates        -> outputs/bhee/cache_v2/static_{raw,trained,random}.parquet
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from bhee.data import CACHE, ROOT, PanelRows

VARS = ("era5_t2m", "era5_rh", "era5_tp", "era5_swvl1")
WEATHER = [f"{v}_l{lag}" for v in VARS for lag in (1, 2)]
N_STATIC = 8
KINDS = ("raw", "trained", "random")
MODALITIES = ("era5", "static_all", "lc", "viirs")
RAW = ("raw_era5", "raw_static", "raw_lc", "raw_viirs")
EMBEDDINGS = ROOT / "outputs/bhee/embeddings"


def weather_constants(env: pd.DataFrame, zones: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """(country means, common scale) of the monthly ERA5 of all districts, 2013-2018."""
    e = env[(env["month"] >= pd.Period("2013-01", "M")) & (env["month"] <= pd.Period("2018-12", "M"))]
    e = e.assign(country=e["zone"].map(zones.set_index("zone")["country"]), era5_tp=np.log1p(e["era5_tp"]))
    g = e.dropna(subset=["country"]).groupby("country")[list(VARS)]
    return g.mean(), np.sqrt(g.var().mean())


def weather(P: PanelRows, d: pd.DataFrame) -> np.ndarray:
    if not hasattr(P, "_weather"):
        P._weather = weather_constants(P.panel.env, P.panel.zones)
    mean, scale = P._weather
    out = np.empty((len(d), len(WEATHER)))
    for j, c in enumerate(WEATHER):
        v = c[:-3]
        x = np.log1p(d[c].to_numpy(float)) if v == "era5_tp" else d[c].to_numpy(float)
        out[:, j] = (x - d["country"].map(mean[v]).to_numpy(float)) / scale[v]
    if not np.isfinite(out).all():
        raise ValueError("missing ERA5 terms")
    return np.clip(out, -4, 4)


@lru_cache
def _attention(kind: str):
    f = np.load(CACHE / f"{kind}.npz")
    return f["x"], pd.Index(f["zone"]), pd.DatetimeIndex(f["week"])


def attention(kind: str, d: pd.DataFrame) -> np.ndarray:
    """Components of the 9 weeks up to the issue date (bhee.attention); 0, the mean, where ERA5 has no land cell."""
    x, zone, week = _attention(kind)
    i, j = zone.get_indexer(d["zone"]), week.get_indexer(d["origin"])
    if (j < 0).any():
        raise ValueError("issue dates outside the extracted weeks")
    out = np.where((i >= 0)[:, None], x[i, j], np.nan)
    if np.isnan(out).any(1).mean() > 0.05:
        raise ValueError(f"{np.isnan(out).any(1).mean():.0%} of the rows have no ERA5 features")
    return np.nan_to_num(out)


def past(kind: str, d: pd.DataFrame) -> np.ndarray:
    """[rows, 8]: the district's own past level relative to its country (data.past_levels), known at the issue date, as a
    covariate with a learned weight and not as a random effect. hist: alone; hist_env / hist_shuffled: plus the first 7
    environment components (true / of another district) times the share of evidence that is NOT the district's own, so
    the environment speaks where there is little case history. Factor 2: slopes have prior sd 0.3."""
    out = np.zeros((len(d), 8))
    out[:, 0] = 2 * np.clip(d["past_level"].to_numpy(float), -3, 3)
    if kind != "hist":
        z = static({"hist_env": "env", "hist_shuffled": "shuffled"}[kind]).reindex(d["zone"]).fillna(0.0).to_numpy()
        out[:, 1:] = z[:, :7] * (1 - d["past_weight"].to_numpy(float))[:, None]
    return out


def reduce_blocks(blocks: list[np.ndarray], country: np.ndarray, basis: str, k: int = N_STATIC) -> np.ndarray:
    """Blocks [districts, channels] -> k components, centred by country. Scaling and PCA see `basis` only. Every block
    has the same total variance, so 384 channels do not outweigh 5. Districts with a missing block get 0 (the mean)."""
    ok = np.all([np.isfinite(b).all(1) for b in blocks], axis=0)
    fit = ok & (country == basis)
    parts = []
    for b in blocks:
        z = pd.DataFrame(np.where(ok[:, None], b, np.nan))
        z = (z - z.groupby(country).transform("mean")).to_numpy()
        sd = z[fit].std(0)
        z = z[:, sd > 1e-6 * max(sd.max(), 1e-12)] / sd[sd > 1e-6 * max(sd.max(), 1e-12)]
        parts.append(z / np.sqrt(z.shape[1]))
    x = np.hstack(parts)
    V = np.linalg.svd(x[fit], full_matrices=False)[2][:k]
    z = x @ V.T
    return np.where(ok[:, None], np.clip(z / z[fit].std(0), -4, 4), 0.0)


def build_static(P: PanelRows, pooling: str = "mean") -> None:
    from bhee.analyse_embeddings import load_blocks, raw_era5
    z = P.panel.zones
    zones, country = z["zone"].to_numpy(), z["country"].to_numpy(str)
    done = {}
    for kind in ("trained", "random"):
        b = load_blocks(EMBEDDINGS / f"s1_br_199950_{kind}", zones, pooling)
        done[kind] = [b[m] for m in MODALITIES]
        if kind == "trained":
            done["raw"] = [raw_era5(zones), *(b[m] for m in RAW[1:])]
    for kind, blocks in done.items():
        out = pd.DataFrame(reduce_blocks(blocks, country, "BRAZIL"), index=pd.Index(zones, name="zone"),
                           columns=[f"z{i}" for i in range(N_STATIC)])
        out.to_parquet(CACHE / f"static_{kind}.parquet")
        have = (out != 0).any(axis=1).to_numpy()
        print(kind, pd.Series(have).groupby(country).agg(["sum", "size"]).T.to_string(), flush=True)


@lru_cache
def static(kind: str) -> pd.DataFrame:
    return pd.read_parquet(CACHE / f"static_{kind}.parquet")


if __name__ == "__main__":
    build_static(PanelRows())
