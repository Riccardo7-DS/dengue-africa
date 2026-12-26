"""Tests of scripts/adapt/phase4_dynamic_calibration.py (run: python tests/test_phase4_dynamic.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/adapt"))
from phase1_calibration import PenalisedNegBin  # noqa: E402
from phase4_dynamic_calibration import (CountryFitSeries, DynamicCalibrationConfig, InterceptNegBin,  # noqa: E402
                                        Method)


def _panel(seed: int = 0, n_units: int = 20, start: str = "2020-03-02", n_weeks: int = 260, bias: float = 0.7):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, periods=n_weeks, freq="7D")
    d = pd.DataFrame([(w, z) for w in weeks for z in range(n_units)], columns=["week", "zone"])
    d["pred"] = rng.gamma(2.0, 5.0, len(d))
    mu = d["pred"] * np.exp(bias)
    d["obs"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
    d["truncated"] = False
    d["population"] = 1e4
    return d


def test_unit_weights_match_phase1_a_alpha():
    d = _panel()
    lp = np.log(d["pred"].to_numpy())
    y, tr = d["obs"].to_numpy(float), d["truncated"].to_numpy(bool)
    ref = PenalisedNegBin(np.array([5.0]), np.log(0.3), fit_alpha=True, sigma_log_alpha=2.0).fit(
        np.ones((len(d), 1)), lp, y, tr)
    new = InterceptNegBin(np.log(0.3), 0.0, 5.0, 2.0).fit(lp, y, tr)
    assert abs(ref.beta[0] - new.b) < 1e-3, (ref.beta[0], new.b)
    assert abs(ref.log_alpha - new.log_alpha) < 1e-3
    assert abs(new.b - 0.7) < 0.05


def test_no_label_after_issue_is_used():
    cfg = DynamicCalibrationConfig(horizons=(1,), delays=(0,), eval_start="2022-01-01", eval_end="2022-06-30")
    d = _panel()
    s = CountryFitSeries(cfg, d, np.log(0.5))
    issues = s.issue_dates(d["week"].to_numpy("datetime64[ns]"))[:6]
    cut = issues[3]
    d2 = d.copy()
    d2.loc[d2["week"] > cut, "obs"] *= 50                    # future labels changed
    s2 = CountryFitSeries(cfg, d2, np.log(0.5))
    for meth in (Method("Expanding", "expanding"), Method("Roll-4", "rolling", 4), Method("EW-4", "ew", 4)):
        a, b = s.dynamic(meth, issues), s2.dynamic(meth, issues)
        np.testing.assert_allclose(a["b"].to_numpy()[:4], b["b"].to_numpy()[:4])
        assert abs(a["b"].iat[5] - b["b"].iat[5]) > 0.5      # and later fits do see them


def test_rolling_window_and_weights():
    m = Method("Roll-4", "rolling", 4)
    np.testing.assert_array_equal(m.weights(np.array([0.0, 3.0, 4.0])), [1, 1, 0])
    e = Method("EW-4", "ew", 4)
    np.testing.assert_allclose(e.weights(np.array([0.0, 4.0, 8.0])), [1, 0.5, 0.25])


def test_bias_shift_is_tracked_by_rolling_not_static():
    cfg = DynamicCalibrationConfig(horizons=(1,), delays=(0,), eval_start="2022-01-01", eval_end="2023-12-31")
    d = _panel(bias=0.0)
    late = d["week"] >= "2022-06-01"
    rng = np.random.default_rng(1)
    mu = d.loc[late, "pred"] * np.exp(1.5)
    d.loc[late, "obs"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
    s = CountryFitSeries(cfg, d, np.log(0.5))
    issues = s.issue_dates(d["week"].to_numpy("datetime64[ns]"))
    roll = s.dynamic(Method("Roll-8", "rolling", 8), issues).set_index("issue")["b"]
    st = s.static(21)["b"]
    assert abs(st) < 0.1
    assert abs(roll.iloc[-1] - 1.5) < 0.15


def test_hier_prior_pulls_sparse_target():
    cfg = DynamicCalibrationConfig(horizons=(1,), delays=(0,), eval_start="2022-01-01", eval_end="2022-03-31")
    d = _panel(n_units=3, bias=0.0)
    s = CountryFitSeries(cfg, d, np.log(0.5))
    issues = s.issue_dates(d["week"].to_numpy("datetime64[ns]"))
    prior = pd.DataFrame({"issue": issues, "m": 2.0, "tau": 0.05})
    h = s.dynamic(Method("Hier-4", "hier", 4), issues, prior)
    r = s.dynamic(Method("Roll-4", "rolling", 4), issues)
    assert (h["b"] > 1.8).all() and (r["b"] < 1.5).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
