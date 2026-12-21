"""
seasonal_encoding.py

Cyclical encodings of time and geography appended as additional channels
to the ERA5 medium-resolution temporal branch.

Seasonal channels (2):
    sin(2π · doy / days_in_year)
    cos(2π · doy / days_in_year)

Geographic channels (4, constant across T for a given patch):
    sin(lat · π / 90),  cos(lat · π / 90)   — hemisphere and latitude band
    sin(lon · π / 180), cos(lon · π / 180)  — longitudinal position

All six channels are broadcast to the full spatial grid [H, W] and appended
to the 18 ERA5 climate channels, giving a 24-channel ERA5 input (med_in_ch=24).

Geographic encoding rationale: the model can learn that the *meaning* of a
seasonal phase (e.g. "peak of austral summer") depends on where the patch is
located, rather than memorising a single global season → risk mapping.

Public API
----------
append_seasonal_encoding(x_med, timestamps, lat=None, lon=None)
    Numpy version. Returns [T, C+2, H, W] (lat/lon=None) or [T, C+6, H, W].

append_seasonal_encoding_tensor(x_med, timestamps, lat=None, lon=None)
    Torch version. Used inside DengueDataset.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
import torch


def _sin_cos(timestamp) -> tuple[float, float]:
    """Return (sin, cos) of day-of-year fraction for a single timestamp."""
    ts = pd.Timestamp(timestamp)
    doy = ts.day_of_year
    days_in_year = 366 if ts.is_leap_year else 365
    angle = 2.0 * math.pi * doy / days_in_year
    return math.sin(angle), math.cos(angle)


def _geo_encode(lat: float, lon: float) -> tuple[float, float, float, float]:
    """Return 4 sinusoidal values encoding patch-centre geographic position.

    lat ∈ [-90,  90]: sin/cos of (lat · π/90)  — captures hemisphere + latitude band
    lon ∈ [-180, 180]: sin/cos of (lon · π/180) — captures longitudinal position

    Values are smooth and bounded in [-1, 1].  The encoding gives the model
    context to learn that the same seasonal phase has different ecological
    meaning depending on where the patch is located.
    """
    sin_lat = math.sin(math.radians(lat))          # sin(lat · π/180) ∈ [-1,1]
    cos_lat = math.cos(math.radians(lat))          # cos(lat · π/180) ∈ [ 0,1] for |lat|<90
    sin_lon = math.sin(math.radians(lon))
    cos_lon = math.cos(math.radians(lon))
    return sin_lat, cos_lat, sin_lon, cos_lon


def append_seasonal_encoding(
    x_med: np.ndarray,
    timestamps: Sequence,
    lat: float | None = None,
    lon: float | None = None,
) -> np.ndarray:
    """Append seasonal (+ optional geographic) channels to a numpy ERA5 array.

    Parameters
    ----------
    x_med      : float32 ndarray, shape [T, C, H, W]
    timestamps : sequence of T timestamps (any format pd.Timestamp accepts)
    lat, lon   : patch-centre coordinates (degrees). When provided, appends
                 4 additional geographic channels → output is [T, C+6, H, W].
                 When None, only seasonal channels are appended → [T, C+2, H, W].

    Returns
    -------
    float32 ndarray, shape [T, C+2, H, W] or [T, C+6, H, W]
    """
    T, C, H, W = x_med.shape
    if len(timestamps) != T:
        raise ValueError(f"len(timestamps)={len(timestamps)} != T={T}")

    n_extra = 6 if (lat is not None and lon is not None) else 2
    encoding = np.empty((T, n_extra, H, W), dtype=np.float32)
    geo = _geo_encode(lat, lon) if (lat is not None and lon is not None) else None

    for i, ts in enumerate(timestamps):
        s, c = _sin_cos(ts)
        encoding[i, 0] = s
        encoding[i, 1] = c
        if geo is not None:
            encoding[i, 2] = geo[0]  # sin_lat
            encoding[i, 3] = geo[1]  # cos_lat
            encoding[i, 4] = geo[2]  # sin_lon
            encoding[i, 5] = geo[3]  # cos_lon

    return np.concatenate([x_med, encoding], axis=1)


def append_seasonal_encoding_tensor(
    x_med: torch.Tensor,
    timestamps: Sequence,
    lat: float | None = None,
    lon: float | None = None,
) -> torch.Tensor:
    """Append seasonal (+ optional geographic) channels to a torch ERA5 tensor.

    Parameters
    ----------
    x_med      : float32 tensor, shape [T, C, H, W]
    timestamps : sequence of T timestamps
    lat, lon   : patch-centre coordinates (degrees). When provided appends
                 4 geographic channels in addition to 2 seasonal ones.

    Returns
    -------
    float32 tensor, shape [T, C+2, H, W] or [T, C+6, H, W]
    """
    T, C, H, W = x_med.shape
    if len(timestamps) != T:
        raise ValueError(f"len(timestamps)={len(timestamps)} != T={T}")

    n_extra = 6 if (lat is not None and lon is not None) else 2
    encoding = torch.empty(T, n_extra, H, W, dtype=torch.float32)
    geo = _geo_encode(lat, lon) if (lat is not None and lon is not None) else None

    for i, ts in enumerate(timestamps):
        s, c = _sin_cos(ts)
        encoding[i, 0] = s
        encoding[i, 1] = c
        if geo is not None:
            encoding[i, 2] = geo[0]  # sin_lat
            encoding[i, 3] = geo[1]  # cos_lat
            encoding[i, 4] = geo[2]  # sin_lon
            encoding[i, 5] = geo[3]  # cos_lon

    return torch.cat([x_med, encoding], dim=1)


def weekly_timestamps_for_window(t_end, n_weeks: int) -> list[pd.Timestamp]:
    """Return n_weeks approximate timestamps ending at t_end, stepping back 7 days each.

    Used when the individual week timestamps are not stored alongside the tensor
    (e.g. after loading from zarr).  The approximation is consistent with how
    ERA5Dataset selects weeks via query_previous_n_days.
    """
    t_end = pd.Timestamp(t_end)
    return [t_end - pd.Timedelta(days=(n_weeks - 1 - i) * 7) for i in range(n_weeks)]
