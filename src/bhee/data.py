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


LEVEL_WEEKS = 26.0          # weight of the country's level in past_levels, in weeks of reports


def past_levels(cases: np.ndarray, pop: np.ndarray, country: np.ndarray, positive_only: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """(level, weight) [districts, weeks]: log ratio of a district's reported cases up to and including each week to those
    expected at its country's rate in the same weeks, shrunk towards 0 (the country) by LEVEL_WEEKS average weeks; weight
    0..1 is the share of evidence that is the district's own. cases: NaN = not reported. positive_only [districts, weeks]:
    a missing report counts as zero in every week in which the country reports at all."""
    seen = np.isfinite(cases)
    y = np.nan_to_num(cases)
    level, weight = np.zeros(cases.shape), np.zeros(cases.shape)
    for c in np.unique(country):
        i = country == c
        s, p = seen[i], pop[i][:, None]
        rep = np.where(positive_only[i], s.any(0)[None], s)
        cum_y, cum_p = np.cumsum(y[i].sum(0)), np.cumsum((rep * p).sum(0))
        rate = np.divide(y[i].sum(0), (rep * p).sum(0), out=np.zeros(cases.shape[1]), where=rep.any(0))
        E = np.cumsum(rep * p * rate, axis=1)
        m = LEVEL_WEEKS * p * np.divide(cum_y, cum_p, out=np.zeros(len(cum_y)), where=cum_p > 0) + 0.5
        level[i] = np.log((np.cumsum(y[i], axis=1) + m) / (E + m))
        weight[i] = E / (E + m)
    return level, weight


def recent_reported(cases: np.ndarray, pop: np.ndarray, W, window_sum, carry: int, carry_max: int = 52) -> dict[str, np.ndarray]:
    """Recent-cases terms [districts, weeks] in which a missing week is missing, not zero (Riccardo, 2026-12-30).

    own: mean over the REPORTED weeks among the 4 up to each week, else the last report at most `carry` weeks back.
    nbr: neighbour incidence per 100,000, averaged over the reported neighbour-weeks of the same 4 weeks with the distance
    weights W. Where both are missing, own is the last report at most `carry_max` weeks back.
    own_ok, nbr_ok: False where nothing was reported; the model then gives the term's weight to the other one. Rows with
    neither say nothing about how cases follow recent cases, and PanelRows keeps them out of every fit.
    cases: NaN = not reported, or hidden because the target's surveillance starts later."""
    seen = np.isfinite(cases).astype(float)
    n = window_sum(seen)
    with np.errstate(invalid="ignore", divide="ignore"):
        own = window_sum(cases) / n                                    # window_sum counts NaN as 0; n counts the reports
        last = lambda k: pd.DataFrame(cases.T).ffill(limit=k).to_numpy().T if k else np.full(cases.shape, np.nan)
        own = np.where(n > 0, own, last(carry))
        nbr = (W @ window_sum(cases / pop[:, None] * 1e5)) / (W @ n)
        own = np.where(np.isfinite(own) | np.isfinite(nbr), own, last(carry_max))
    own_ok, nbr_ok = np.isfinite(own), np.isfinite(nbr)
    return {"own": np.where(own_ok, own, 0.0), "nbr": np.where(nbr_ok, nbr, 0.0), "own_ok": own_ok, "nbr_ok": nbr_ok}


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
    own_ok: np.ndarray | None = None   # 0 where own is unknown; None = always known (missing weeks counted as zero)
    nbr_ok: np.ndarray | None = None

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
        z=None if static is None else static.reindex(units).fillna(0.0).to_numpy(),
        **{k: d[k].to_numpy(float) for k in ("own_ok", "nbr_ok") if k in d})
    if (out.country < 0).any() or (out.unit < 0).any():
        raise ValueError("rows outside the country or unit index")
    return out


class PanelRows:
    """Unit-week rows with case-history terms, for source countries and for a target with k months of surveillance.

    `support(k)` hides every target count reported before the last k months, as phase4_scarcity's "short" family:
    the hidden counts enter neither the fit nor the history terms. During evaluation the reported counts up to each
    origin are available (scenario "zero-shot parameter transfer" for k = 0).

    missing: "zero" counts missing and hidden weeks as zero cases in the recent-cases terms, as all runs before 2026-12-30;
    "skip" leaves them out (recent_reported). The rows and their counts y are the same in both."""

    def __init__(self, own_carry_weeks: int = 8, missing: str = "zero"):
        if missing not in ("zero", "skip"):
            raise ValueError(missing)
        self.missing, self._recent = missing, None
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

    def with_recent(self, d: pd.DataFrame, hidden: np.ndarray | None = None) -> pd.DataFrame:
        """Replaces the own and neighbour terms if missing weeks are not to count as zero."""
        if self.missing == "zero":
            return d
        P, r = self.panel, self._recent if hidden is None else None
        if r is None:
            r = recent_reported(P.cases if hidden is None else np.where(hidden, np.nan, P.cases),
                                P.zones["population"].to_numpy(float), P.W, P._window_sum, self.cfg.own_carry_weeks)
            if hidden is None:
                self._recent = r
        at = d["zi"].to_numpy(), np.searchsorted(P.weeks, d["origin"].to_numpy())
        return d.assign(own_log=np.log1p(r["own"][at]), nbr_log=np.log1p(r["nbr"][at]), own_ok=r["own_ok"][at], nbr_ok=r["nbr_ok"][at])

    def fit_rows(self, d: pd.DataFrame) -> pd.DataFrame:
        """Rows a model may be fitted to: with missing="skip", those with recent cases of the district or its neighbours."""
        return d if self.missing == "zero" else d[d["own_ok"] | d["nbr_ok"]]

    def with_past(self, d: pd.DataFrame, hidden: np.ndarray | None = None) -> pd.DataFrame:
        """Adds past_level and past_weight at each row's origin; hidden counts [districts, weeks] are not used."""
        P, z = self.panel, self.panel.zones
        if not hasattr(self, "_positive_only"):
            t = np.repeat(z["country"].isin(P.cfg.truncated_countries).to_numpy()[:, None], len(P.weeks), 1)
            for c, start in P.cfg.truncated_from.items():
                t |= (z["country"].to_numpy() == c)[:, None] & (P.weeks >= np.datetime64(start))[None]
            self._positive_only, self._past = t, None
        if hidden is None and self._past is not None:
            level, weight = self._past
        else:
            cases = P.cases if hidden is None else np.where(hidden, np.nan, P.cases)
            level, weight = past_levels(cases, z["population"].to_numpy(float), z["country"].to_numpy(str), self._positive_only)
            if hidden is None:
                self._past = level, weight
        o = np.searchsorted(P.weeks, d["origin"].to_numpy())
        zi = d["zi"].to_numpy()
        return d.assign(past_level=level[zi, o], past_weight=weight[zi, o])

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
        d = self.fit_rows(self.with_recent(d[d["zone"].isin(np.concatenate(keep))].reset_index(drop=True)))
        return self.with_past(d.reset_index(drop=True))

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
            d = self.with_past(self.with_recent(self.history.apply(d, hidden, 0), hidden), hidden)
            sup = d[(d["week"] > first) & (d["week"] <= end)]
        else:
            d = self.with_past(self.with_recent(d))
            sup = d[(d["week"] >= start) & (d["week"] <= end)]
        sup = self.fit_rows(sup)
        ev = d[(d["week"] >= eval_start) & (d["week"] <= eval_end)]
        return sup.reset_index(drop=True), ev.reset_index(drop=True)
