"""Checks of scripts/eval_metrics.py: zero-truncated means and prorated capture efficiency (2026-12-15)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_metrics as em  # noqa: E402


class TruncatedMeanTest(unittest.TestCase):
    def test_review_example(self):
        self.assertAlmostEqual(float(em.truncated_mean(np.array([1.0]), 1.0)[0]), 2.0, places=10)
        self.assertAlmostEqual(float(em.truncated_mean(np.array([1.0]))[0]), 1 / (1 - np.exp(-1)), places=10)

    def test_matches_scipy_nbinom(self):
        mu = np.array([0.01, 0.3, 1.0, 5.0, 80.0])
        for alpha in (0.2, 1.0, 1.9):
            r = 1 / alpha
            dist = stats.nbinom(r, r / (r + mu))
            expected = mu / (1 - dist.pmf(0))
            np.testing.assert_allclose(em.truncated_mean(mu, alpha), expected, rtol=1e-10)

    def test_small_alpha_tends_to_poisson(self):
        mu = np.array([0.5, 2.0])
        np.testing.assert_allclose(em.truncated_mean(mu, 1e-7), em.truncated_mean(mu), rtol=1e-5)

    def test_per_row_alpha_and_nan_means_poisson(self):
        mu = np.array([1.0, 1.0])
        out = em.truncated_mean(mu, np.array([1.0, np.nan]))
        np.testing.assert_allclose(out, [2.0, 1 / (1 - np.exp(-1))])


class CaptureTest(unittest.TestCase):
    def test_efficiency_never_exceeds_one(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            n = int(rng.integers(5, 60))
            pop = rng.lognormal(10, 1.5, n)
            cases = rng.poisson(rng.lognormal(0, 2, n) * pop / 1e4).astype(float)
            if cases.sum() == 0:
                continue
            pred = np.round(rng.lognormal(0, 1, n), int(rng.integers(0, 3)))   # rounding creates ties
            cap = em._capture(pred, cases, pop)
            orc = em._capture(cases / pop, cases, pop)
            if np.isfinite(cap):
                self.assertLessEqual(cap, orc + 1e-12)

    def test_exact_budget_with_prorating(self):
        # two districts of equal population; the budget (20 %) is 40 % of the first one
        cap = em._capture(np.array([2.0, 1.0]), np.array([10.0, 0.0]), np.array([50.0, 50.0]))
        self.assertAlmostEqual(cap, 0.4)

    def test_ties_form_one_block(self):
        # tied districts are taken in the same fraction, whatever their order in the input
        a = em._capture(np.array([1.0, 1.0, 0.5]), np.array([10.0, 0.0, 0.0]), np.ones(3) * 10)
        b = em._capture(np.array([1.0, 1.0, 0.5]), np.array([0.0, 10.0, 0.0]), np.ones(3) * 10)
        self.assertAlmostEqual(a, b)
        self.assertAlmostEqual(a, 0.3)

    def test_metrics_capture_eff_bounded(self):
        rng = np.random.default_rng(1)
        n = 400
        d = pd.DataFrame({"zone": np.repeat(np.arange(40), 10), "week": np.tile(np.arange(10), 40),
                          "country": 1.0, "population": np.repeat(rng.lognormal(10, 1, 40), 10),
                          "truncated": False})
        d["obs"] = rng.poisson(5, n).astype(float)
        d["pred"] = d["obs"] + rng.normal(0, 0.1, n).clip(-0.5, 0.5)
        m = em.metrics(d, "pred")
        self.assertLessEqual(m["capture_pop20_eff"], 1 + 1e-12)


if __name__ == "__main__":
    unittest.main()
