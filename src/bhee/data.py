"""Design arrays for the BH-EE models, built from the Phase 2 endemic-epidemic panel (scripts/adapt).

The panel, label rules, neighbour weights and history terms are those of scripts/adapt/phase2_ee_baseline.py and
phase4_scarcity.py, so BH-EE is scored on the same unit-weeks as EE2, EE2-P and EE3. Nothing there is changed, with one
correction made here at run time (correct_neighbours): the GPWv4 district sums hold a few near-zero populations (0.001
people on Fernando de Noronha), and one case there gives a rate of 1e8 per 100,000 that spreads to ten neighbours.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "adapt"))

CACHE = ROOT / "outputs/bhee/cache_v2"     # panel rows per horizon; delete after any change to labels or weights
SEASON = ("s1", "c1", "s2", "c2")
EVAL_START = pd.Timestamp("2022-01-01")      # Test B
EVAL_END = pd.Timestamp("2024-12-31")


MIN_DONOR_POP = 1000.0      # about the smallest municipality of the region; below it the population sum is wrong


def neighbour_matrix(self):
    """IDW weights of the k nearest same-country districts, as E4, but only districts with a credible population give
    their rate to others. Rows without small neighbours are identical to E4's."""
    from scipy import sparse
    from scipy.spatial import cKDTree
    rows, cols, vals = [], [], []
    for _, c in self.zones.groupby("country"):
        xy = np.c_[c["lon"].values * np.cos(np.deg2rad(c["lat"].values)), c["lat"].values]
        idx, donor = c.index.values, np.flatnonzero(c["population"].values >= MIN_DONOR_POP)
        k = min(self.cfg.k_neighbours + 1, len(donor))
        dist, nn = cKDTree(xy[donor]).query(xy, k=k)
        nn = donor[nn]
        for i in range(len(c)):
            other = np.flatnonzero(nn[i] != i)[:self.cfg.k_neighbours]
            w = 1.0 / np.maximum(dist[i, other], 1e-3)
            rows.append(np.full(len(other), idx[i])); cols.append(idx[nn[i, other]]); vals.append(w / w.sum())
    n = len(self.zones)
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def correct_neighbours() -> None:
    """Applies neighbour_matrix to panels built afterwards in this process; the scripts stay as they are."""
    from phase2_ee_baseline import ForecastPanelV4
    ForecastPanelV4._neighbour_matrix = neighbour_matrix


@dataclass
class Design:
    """Arrays of one set of unit-weeks. `country` and `unit` index `countries` and `units`."""

    y: np.ndarray
    trunc: np.ndarray            # 1 where the source reports positive weeks only
    log_pop: np.ndarray
    own: np.ndarray              # mean reported cases over the 4 weeks to the origin
    nbr: np.ndarray              # neighbour incidence (IDW) x population
    ly: np.ndarray               # cases in the same week one year earlier
    season: np.ndarray           # [n, 4]
    country: np.ndarray
    unit: np.ndarray
    countries: list[str]
    units: np.ndarray            # zone codes
    unit_country: np.ndarray     # country index per unit
    week: np.ndarray
    x: np.ndarray | None = None  # [n, 8] weather (bhee.covariates.weather)
    z: np.ndarray | None = None  # [units, 8] static representation (bhee.covariates.static)

    def __len__(self) -> int:
        return len(self.y)


def build_design(d: pd.DataFrame, countries: list[str] | None = None, units: np.ndarray | None = None,
                 x: np.ndarray | None = None, static: pd.DataFrame | None = None) -> Design:
    """`units` fixes the unit index (e.g. evaluation rows of units absent from the support)."""
    countries = sorted(d["country"].unique()) if countries is None else countries
    units = np.sort(d["zone"].unique()) if units is None else np.asarray(units)
    uc = d.drop_duplicates("zone").set_index("zone")["country"].reindex(units)
    if uc.isna().any() and len(countries) > 1:
        raise ValueError("units without rows need a single-country design")
    pop = d["population"].to_numpy(float)
    ci, ui = pd.Index(countries), pd.Index(units)
    out = Design(
        y=d["y"].to_numpy(float), trunc=d["truncated"].to_numpy(float), log_pop=np.log(pop),
        own=np.expm1(d["own_log"].to_numpy(float)), nbr=np.expm1(d["nbr_log"].to_numpy(float)) * pop / 1e5,
        ly=np.expm1(d["ly_log"].to_numpy(float)), season=d[list(SEASON)].to_numpy(float),
        country=ci.get_indexer(d["country"]), unit=ui.get_indexer(d["zone"]), countries=list(countries), units=units,
        unit_country=np.where(uc.isna(), 0, ci.get_indexer(uc.fillna(countries[0]))), week=d["week"].to_numpy(), x=x,
        z=None if static is None else static.reindex(units).fillna(0.0).to_numpy())
    if (out.country < 0).any() or (out.unit < 0).any():
        raise ValueError("rows outside the country or unit index")
    return out


class PanelRows:
    """Unit-week rows with case-history terms, for source countries and for a target with k months of surveillance.

    `support(k)` hides every target count reported before the last k months, as phase4_scarcity's "short" family:
    the hidden counts enter neither the fit nor the history terms. During evaluation the reported counts up to each
    origin are available (scenario "zero-shot parameter transfer" for k = 0)."""

    def __init__(self, own_carry_weeks: int = 8):
        from phase4_scarcity import HistoryTerms, ScarcityConfig
        from phase2_ee_baseline import ForecastPanelV4
        correct_neighbours()
        self.cfg = ScarcityConfig(own_carry_weeks=own_carry_weeks)
        self.panel = ForecastPanelV4(self.cfg)
        self.history = HistoryTerms(self.panel)
        self._rows: dict[int, pd.DataFrame] = {}

    def rows(self, h: int) -> pd.DataFrame:
        if h not in self._rows:
            cache = CACHE / f"rows_h{h}.parquet"
            if not cache.exists():
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                self.panel.rows(h).to_parquet(tmp, index=False)
                tmp.replace(cache)
            self._rows[h] = pd.read_parquet(cache)
        return self._rows[h]

    @staticmethod
    def fit_end(h: int, eval_start: pd.Timestamp = EVAL_START) -> pd.Timestamp:
        """Last target week whose label is known at the first issue date."""
        return eval_start - pd.Timedelta(weeks=h)

    def source(self, h: int, exclude: str | None, max_units: int = 300, seed: int = 0,
               start: str = "2013-01-01", eval_start: pd.Timestamp = EVAL_START) -> pd.DataFrame:
        """All countries but `exclude`, labels known before the first issue date; at most `max_units` whole units
        per country, so that Brazil's 5,500 districts neither dominate nor slow the shared fit."""
        d = self.rows(h)
        d = d[(d["country"] != exclude) & (d["week"] >= start) & (d["week"] <= self.fit_end(h, eval_start))]
        rng, keep = np.random.default_rng(seed), []
        for _, g in d.groupby("country", sort=True):
            z = np.sort(g["zone"].unique())
            keep.append(z if len(z) <= max_units else rng.choice(z, max_units, replace=False))
        return d[d["zone"].isin(np.concatenate(keep))].reset_index(drop=True)

    def target(self, h: int, country: str, months: int | None, start: str = "2013-01-01",
               eval_start: pd.Timestamp = EVAL_START, eval_end: pd.Timestamp = EVAL_END
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(support rows, evaluation rows) of one country. months: None = full history, 0 = no local labels."""
        d = self.rows(h)
        d = d[d["country"] == country].reset_index(drop=True)
        end = self.fit_end(h, eval_start)
        if months is not None:
            first = end - pd.DateOffset(months=months)
            hidden = np.broadcast_to(self.panel.weeks <= np.datetime64(first), self.panel.cases.shape)
            d = self.history.apply(d, hidden, 0)
            sup = d[(d["week"] > first) & (d["week"] <= end)]
        else:
            sup = d[(d["week"] >= start) & (d["week"] <= end)]
        ev = d[(d["week"] >= eval_start) & (d["week"] <= eval_end)]
        return sup.reset_index(drop=True), ev.reset_index(drop=True)
