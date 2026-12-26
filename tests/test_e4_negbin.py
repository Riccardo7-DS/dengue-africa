"""Checks of the E4 NB2 regression (scripts/e4_forecast_model.py) against statsmodels and scipy."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e4_forecast_model import AdditiveNegBinRegression, NegBinRegression  # noqa: E402


def _simulate(n: int, alpha: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.c_[np.ones(n), rng.normal(size=(n, 2))]
    off = rng.normal(0, 0.3, n)
    beta = np.array([0.5, 0.8, -0.4])
    mu = np.exp(X @ beta + off)
    r = 1 / alpha
    y = rng.negative_binomial(r, r / (r + mu))
    return X, y.astype(float), off, beta


class NegBinTests(unittest.TestCase):
    def test_loglik_matches_scipy(self):
        y = np.array([0, 1, 3, 10, 25], dtype=float)
        eta = np.log(np.array([0.5, 2.0, 4.0, 8.0, 30.0]))
        a = 0.7
        r = 1 / a
        mu = np.exp(eta)
        ref = stats.nbinom.logpmf(y, r, r / (r + mu))
        got = NegBinRegression.loglik_rows(y, eta, np.log(a), np.zeros(5))
        np.testing.assert_allclose(got, ref, rtol=1e-10)
        # zero-truncated: log p(y) - log(1 - p(0)) for y >= 1
        p0 = stats.nbinom.pmf(0, r, r / (r + mu))
        got_t = NegBinRegression.loglik_rows(y, eta, np.log(a), np.ones(5))
        np.testing.assert_allclose(got_t[1:], (ref - np.log1p(-p0))[1:], rtol=1e-10)

    def test_fit_matches_statsmodels(self):
        import statsmodels.api as sm
        X, y, off, _ = _simulate(4000, alpha=0.8)
        nb = NegBinRegression().fit(X, y, off, np.zeros(len(y)))
        ref = sm.NegativeBinomial(y, X, offset=off, loglike_method="nb2").fit(disp=0, maxiter=500)
        np.testing.assert_allclose(nb.beta, ref.params[:-1], atol=2e-3)
        self.assertAlmostEqual(np.exp(nb.log_alpha), ref.params[-1], delta=5e-3)

    def test_truncated_fit_recovers_beta(self):
        X, y, off, beta = _simulate(20000, alpha=0.5, seed=1)
        pos = y > 0
        nb = NegBinRegression().fit(X[pos], y[pos], off[pos], np.ones(pos.sum()))
        np.testing.assert_allclose(nb.beta, beta, atol=0.06)
        self.assertAlmostEqual(np.exp(nb.log_alpha), 0.5, delta=0.1)


def _simulate_additive(n: int, alpha: float, seed: int = 0, trunc: bool = False):
    """Endemic pop*exp(b0 + b1 x) + epidemic own*exp(g0 + g1 x) + neighbour nbr*exp(k)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    pop = rng.uniform(0.5, 2.0, n)
    own = rng.gamma(0.5, 10.0, n)
    nbr = rng.gamma(1.0, 3.0, n)
    X = np.c_[np.ones(n), x]
    comps = [(X, pop), (X, own), (np.ones((n, 1)), nbr)]
    coefs = [np.array([0.3, 0.5]), np.array([-0.4, 0.3]), np.array([-1.0])]
    mu = sum(b * np.exp(Xk @ c) for (Xk, b), c in zip(comps, coefs))
    r = 1 / alpha
    y = rng.negative_binomial(r, r / (r + mu)).astype(float)
    return comps, y, coefs


class AdditiveNegBinTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        comps, y, _ = _simulate_additive(300, 0.6, seed=2)
        m = AdditiveNegBinRegression()
        sizes = [X.shape[1] for X, _ in comps]
        rng = np.random.default_rng(0)
        theta = rng.normal(0, 0.3, sum(sizes) + 1)
        trunc = (rng.uniform(size=len(y)) < 0.5).astype(float) * (y > 0)
        f, g = m._neg_ll_grad(theta, comps, y, trunc, sizes)
        eps = 1e-6
        num = np.array([(m._neg_ll_grad(theta + eps * e, comps, y, trunc, sizes)[0]
                         - m._neg_ll_grad(theta - eps * e, comps, y, trunc, sizes)[0]) / (2 * eps)
                        for e in np.eye(len(theta))])
        np.testing.assert_allclose(g, num, rtol=1e-4, atol=1e-6)

    def test_fit_recovers_coefficients(self):
        comps, y, coefs = _simulate_additive(30000, 0.4, seed=3)
        m = AdditiveNegBinRegression().fit(comps, y, np.zeros(len(y)))
        self.assertTrue(m.converged)
        np.testing.assert_allclose(np.concatenate(m.coefs), np.concatenate(coefs), atol=0.08)
        self.assertAlmostEqual(np.exp(m.log_alpha), 0.4, delta=0.05)

    def test_truncated_fit_recovers_coefficients(self):
        comps, y, coefs = _simulate_additive(40000, 0.4, seed=4)
        pos = y > 0
        comps = [(X[pos], b[pos]) for X, b in comps]
        m = AdditiveNegBinRegression().fit(comps, y[pos], np.ones(pos.sum()))
        np.testing.assert_allclose(np.concatenate(m.coefs), np.concatenate(coefs), atol=0.12)

    def test_nests_naive_rule(self):
        """Data generated as y ~ NB(own): the epidemic rate goes to ~1 and the endemic part to ~0."""
        rng = np.random.default_rng(5)
        n = 30000
        own = rng.gamma(0.7, 15.0, n) + 0.05
        pop = rng.uniform(0.5, 2.0, n)
        r = 1 / 0.3
        y = rng.negative_binomial(r, r / (r + own)).astype(float)
        comps = [(np.ones((n, 1)), pop), (np.ones((n, 1)), own)]
        m = AdditiveNegBinRegression().fit(comps, y, np.zeros(n))
        self.assertAlmostEqual(float(np.exp(m.coefs[1][0])), 1.0, delta=0.03)
        self.assertLess(float(np.exp(m.coefs[0][0]) * pop.mean()), 0.2)


if __name__ == "__main__":
    unittest.main()
