"""Checks of the Phase 1 penalised NB2 calibration (scripts/adapt/phase1_calibration.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "adapt"))
from phase1_calibration import Calibrator, PenalisedNegBin, Phase1Config, nb_loglik  # noqa: E402


def _nb_sample(rng, mu, alpha):
    r = 1.0 / alpha
    return rng.negative_binomial(r, r / (r + mu))


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(50), rng.normal(size=50)]
    off = rng.normal(size=50)
    y = rng.poisson(3, 50).astype(float)
    tr = (rng.random(50) < 0.3).astype(float)
    y[tr == 1] = np.maximum(y[tr == 1], 1)
    m = PenalisedNegBin(np.array([5.0, 0.5]), np.log(0.7), fit_alpha=True)
    th = np.array([0.2, -0.1, np.log(0.5)])
    f, g = m._objective(th, X, off, y, tr)
    num = [(m._objective(th + e, X, off, y, tr)[0] - m._objective(th - e, X, off, y, tr)[0]) / 2e-6
           for e in np.eye(3) * 1e-6]
    np.testing.assert_allclose(g, num, rtol=1e-4, atol=1e-4)


def test_intercept_recovers_scale_error():
    rng = np.random.default_rng(1)
    n = 4000
    true = rng.lognormal(1.0, 1.0, n)
    y = _nb_sample(rng, true, 0.5).astype(float)
    d = pd.DataFrame({"pred": true * np.exp(-1.5), "obs": y, "truncated": False, "population": 1e5,
                      "zone": rng.integers(0, 40, n), "week": pd.Timestamp("2021-01-04")})
    cal = Calibrator("A", Phase1Config(), np.log(0.5)).fit(d)
    assert cal.params()["intercept"] == pytest.approx(1.5, abs=0.08)


def test_affine_recovers_slope():
    rng = np.random.default_rng(2)
    n = 6000
    pop = rng.lognormal(10, 1, n)
    ell = rng.normal(-9, 1, n)                           # model log incidence
    true_log_mu = np.log(pop) + 0.6 * (ell + 9) - 9 + 0.4
    y = _nb_sample(rng, np.exp(true_log_mu), 0.3).astype(float)
    d = pd.DataFrame({"pred": pop * np.exp(ell), "obs": y, "truncated": False, "population": pop,
                      "zone": 0, "week": pd.Timestamp("2021-01-04")})
    p = Calibrator("B", Phase1Config(), np.log(0.3)).fit(d).params()
    assert p["a"] == pytest.approx(0.6, abs=0.06)


def test_truncated_loglik_normalises():
    y = np.arange(1, 400, dtype=float)
    p = np.exp(nb_loglik(y, np.full_like(y, np.log(2.0)), np.log(0.8), np.ones_like(y)))
    assert p.sum() == pytest.approx(1.0, abs=1e-6)
