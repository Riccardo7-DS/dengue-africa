"""Phase 4 scarcity grid (scripts/adapt/phase4_scarcity.py): history terms, masks and the H4 slope summary."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "adapt"))
from phase2_ee_baseline import ENV_VARS, EEV4Config, ForecastPanelV4  # noqa: E402
from phase2_ee_baseline import BoundedAlphaNegBin  # noqa: E402
from phase4_scarcity import (HistoryTerms, Intermittent, PriorNegBin, PriorSdSelection, ScarcityConfig,  # noqa: E402
                             ScarcitySummary,
                             ScenarioContext, ShortHistory, SpatialIncomplete, build_scenarios)


def _panel(own_carry_weeks=8, n_z=6, n_w=140, seed=0):
    """A synthetic ForecastPanelV4 (two countries, gaps in the counts) built without the case cube."""
    rng = np.random.default_rng(seed)
    p = object.__new__(ForecastPanelV4)
    p.cfg = EEV4Config(own_carry_weeks=own_carry_weeks)
    p.zones = pd.DataFrame({"zone": np.arange(n_z) + 1, "country": ["BRAZIL"] * 3 + ["PANAMA"] * (n_z - 3),
                            "admin1": np.arange(n_z) + 1.0, "region": "x", "population": rng.uniform(1e4, 1e5, n_z),
                            "elevation": np.nan, "lon": rng.uniform(-60, -50, n_z), "lat": rng.uniform(-10, 0, n_z)})
    p.weeks = pd.date_range("2012-01-02", periods=n_w, freq="7D").values
    p.cases = rng.poisson(20, (n_z, n_w)).astype(float)
    p.cases[rng.random((n_z, n_w)) < 0.15] = np.nan
    p.cases[:, 100:106] = np.nan                                     # a gap long enough to trigger the carry rule
    w = rng.uniform(0, 1, (n_z, n_z)) * (1 - np.eye(n_z))
    p.W = sparse.csr_matrix(w / w.sum(1, keepdims=True))
    p.Wx = sparse.csr_matrix((n_z, n_z))
    months = pd.period_range("2011-10", "2015-12", freq="M")
    p.env = pd.DataFrame([{"zone": z, "month": m, **{v: rng.normal() for v in ENV_VARS}}
                          for z in p.zones["zone"] for m in months])
    p.env_clim = p._env_climatology()
    p.deep = None
    return p


def test_history_terms_reproduce_panel_rows():
    p = _panel()
    d = p.rows(4)
    assert d["own_carried"].any()
    out = HistoryTerms(p).apply(d, None, 0)
    for c in ("own_log", "own_rep", "ly_log", "ly_rep", "nbr_log", "nbr_rep", "own_last"):
        assert np.allclose(out[c].values, d[c].values, equal_nan=True), c
    assert (out["own_carried"].values == d["own_carried"].values).all()
    assert np.array_equal(out["y_obs"].values, d["y"].values)


def test_delay_shifts_history_but_not_season():
    p = _panel(own_carry_weeks=0)
    d4, d8 = p.rows(4), p.rows(8)
    out = HistoryTerms(p).apply(d4, None, 4)                         # h = 4 with a 4-week delay = history of h = 8
    m = d4.merge(d8[["zone", "week", "own_log", "nbr_log"]], on=["zone", "week"], suffixes=("", "_8"))
    o = out.merge(m[["zone", "week", "own_log_8", "nbr_log_8"]], on=["zone", "week"])
    assert np.allclose(o["own_log"], o["own_log_8"]) and np.allclose(o["nbr_log"], o["nbr_log_8"])
    assert np.allclose(out["s1"], d4["s1"]) and np.allclose(out["era5_t2m_l1"], d4["era5_t2m_l1"], equal_nan=True)


def test_masks():
    p = _panel()
    ctx = ScenarioContext(p.weeks, p.zones["country"].values, pd.Timestamp(p.weeks[120]))
    sp = SpatialIncomplete("spatial", "50pct", 1, reporting=0.5).withheld(ctx, 0)
    assert (sp.all(1) == sp.any(1)).all()                            # whole units withheld
    for c in ("BRAZIL", "PANAMA"):
        assert (~sp.all(1)[p.zones["country"].values == c]).sum() == 2   # round(0.5 * 3) units report
    assert np.array_equal(sp, SpatialIncomplete("spatial", "50pct", 1, reporting=0.5).withheld(ctx, 0))
    sh = ShortHistory("short", "3m", 4, months=3).withheld(ctx, 0)
    start = np.datetime64(ctx.fit_end - pd.DateOffset(months=3))
    assert sh[:, p.weeks <= start].all() and not sh[:, p.weeks > start].any()
    bl = Intermittent("blocks", "p0.5", 2, p=0.5, block_weeks=4).withheld(ctx, 0)
    assert all((bl[:, i:i + 4] == bl[:, [i]]).all() for i in range(0, 136, 4))
    assert 0.35 < bl.mean() < 0.65
    d = HistoryTerms(p).apply(p.rows(1), sp, 0)
    assert d.loc[d["withheld_unit"], "y_obs"].isna().all() and d.loc[d["withheld_unit"], "own_rep"].eq(0).all()
    assert d["y"].notna().all()                                      # targets keep the true counts


def test_grid_and_summary_slope(tmp_path=None):
    names = [(s.family, s.level, s.severity) for s in build_scenarios(ScarcityConfig())]
    assert names[0] == ("full", "full", 0) and ("short", "1m", 5) in names and ("delay", "12w", 4) in names
    out = Path(tmp_path or Path(__import__("tempfile").mkdtemp()))
    rows = []
    for c, b in (("BRAZIL", 0.02), ("PERU", 0.01), ("PANAMA", -0.01)):
        rows.append({"family": "full", "level": "full", "severity": 0, "diff": 0.0, "country": c})
        rows += [{"family": "short", "level": f"{k}", "severity": k, "diff": b * k, "country": c} for k in (1, 2, 3)]
    pd.DataFrame(rows).assign(horizon=1, rep=0, period="A", subset="all", model="EE3", reference="EE2",
                              metric="log_score").to_csv(out / "differences_t.csv", index=False)
    r = ScarcitySummary(out, n_boot=200).run().iloc[0]
    assert np.isclose(r["slope_mean"], 0.02 / 3) and np.isclose(r["slope_brazil"], 0.02) and r["n_positive"] == 2



def test_prior_negbin_limits():
    rng = np.random.default_rng(3)
    n = 400
    X0 = np.c_[np.ones(n), rng.normal(size=n)]
    own = rng.uniform(0, 30, n)
    comps = [(X0, np.full(n, 1e4)), (np.ones((n, 1)), own)]
    y = rng.negative_binomial(5, 5 / (5 + 2 + 0.6 * own)).astype(float)
    free = BoundedAlphaNegBin().fit(comps, y, np.zeros(n))
    theta = np.concatenate(free.coefs)
    vague = PriorNegBin(np.zeros(3), np.full(3, 1e4), 0.0).fit(comps, y, np.zeros(n))
    assert np.allclose(np.concatenate(vague.coefs), theta, atol=2e-2)
    m = np.array([-8.0, 0.3, -0.5])
    tight = PriorNegBin(m, np.full(3, 1e-4), 0.0).fit(comps, y, np.zeros(n))
    assert np.allclose(np.concatenate(tight.coefs), m, atol=1e-3)


def test_prior_sd_selection_uses_validation_only():
    import tempfile
    root = Path(tempfile.mkdtemp())
    runs = {}
    for sd, gain in ((0.5, 0.0), (0.1, 0.05), (0.05, -0.02)):
        o = root / f"sd{sd}"
        o.mkdir()
        rows = [{"horizon": 1, "family": "short", "level": lv, "rep": 0, "country": c, "period": per,
                 "subset": "all", "model": "EE3-P", "log_score": -3.0 + (gain if per == "V" else -gain)}
                for lv in ("3m", "1m") for c in ("PERU", "BRAZIL") for per in ("V", "A")]
        rows.append({**rows[0], "family": "full", "level": "full", "log_score": 9.0})     # full level ignored
        pd.DataFrame(rows).to_csv(o / "scores_x.csv", index=False)
        runs[sd] = o
    best = PriorSdSelection(runs, root).run()
    assert best.loc[0, "sd"] == 0.1 and np.isclose(best.loc[0, "median_diff"], 0.05)

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "PASS")
