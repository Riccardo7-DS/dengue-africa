"""District pooling of gridded feature maps (NumPy only).

A V15 tile holds feature maps on different grids (ERA5 43 x 43 cells of 0.1 deg, night lights 32 x 32, land cover and
static 102 x 102) and with different row orders: the ERA5 cache is stored south-up, the rasters north-up. Every map is
therefore matched to the label grid by coordinates, never by array index.
"""
from __future__ import annotations

import numpy as np


def tile_axis(start: float, stop: float, n: int, descending: bool = False) -> np.ndarray:
    """Centres of n equal cells spanning [start, stop]."""
    c = start + (np.arange(n) + 0.5) * (stop - start) / n
    return c[::-1] if descending else c


def nearest(axis: np.ndarray, x: np.ndarray, max_gap: float | None = None) -> np.ndarray:
    """Index of the nearest cell centre for each x; -1 where farther than max_gap (default 1 cell)."""
    axis = np.asarray(axis, float)
    if max_gap is None:
        max_gap = 1.0001 * abs(axis[1] - axis[0]) if len(axis) > 1 else np.inf
    order = np.argsort(axis)
    s = axis[order]
    j = np.clip(np.searchsorted(s, x), 1, max(len(s) - 1, 1)) if len(s) > 1 else np.zeros(len(x), int)
    if len(s) > 1:
        j = np.where(np.abs(x - s[j - 1]) <= np.abs(x - s[j]), j - 1, j)
    out = order[j]
    return np.where(np.abs(axis[out] - x) <= max_gap, out, -1)


class TilePooler:
    """Weighted district sums of the feature maps of one tile. `zone` is the label grid [H, W] (-1 outside), `lat`,
    `lon` its cell centres; `weights` maps a pooling name ("mean": cell area, "pop": population) to an [H, W] array."""

    def __init__(self, zone: np.ndarray, lat: np.ndarray, lon: np.ndarray, weights: dict[str, np.ndarray]):
        r, c = np.nonzero(zone >= 0)
        self.zones, self.zi = np.unique(zone[r, c], return_inverse=True)
        self.lat, self.lon = np.asarray(lat, float)[r], np.asarray(lon, float)[c]
        self.w = {k: np.nan_to_num(np.asarray(v, float)[r, c]).clip(min=0) for k, v in weights.items()}

    def cell_weights(self, lat: np.ndarray, lon: np.ndarray, valid: np.ndarray | None = None) -> dict:
        """{pooling: (W [zones, cells], total [zones])} for a feature grid with these axes."""
        i, j = nearest(lat, self.lat), nearest(lon, self.lon)
        ok = (i >= 0) & (j >= 0)
        cell = np.where(ok, i * len(lon) + j, 0)
        if valid is not None:
            ok &= valid.reshape(-1)[cell]
        out = {}
        for k, w in self.w.items():
            W = np.zeros((len(self.zones), len(lat) * len(lon)))
            np.add.at(W, (self.zi[ok], cell[ok]), w[ok])
            out[k] = (W, W.sum(1))
        return out


class DistrictAccumulator:
    """Adds up weighted sums over the tiles a district falls in, then divides by the summed weight."""

    def __init__(self, n_zones: int, shape: tuple[int, ...]):
        self.sum = np.zeros((n_zones, *shape), np.float64)
        self.w = np.zeros((n_zones, *shape[:-1]), np.float64)

    def add(self, zones: np.ndarray, s: np.ndarray, w: np.ndarray, at=()) -> None:
        self.sum[(zones, *at)] += s
        self.w[(zones, *at)] += w

    def result(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.w[..., None] > 0, self.sum / self.w[..., None], np.nan).astype(np.float32)
