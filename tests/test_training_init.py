"""Checks of the v15 training fixes (2026-12-18): training-only decoder-bias rate and the conditional
validation mean used for checkpoint selection on positive-only rows."""
import re
import unittest
from pathlib import Path

import numpy as np
import torch

_SRC = (Path(__file__).resolve().parents[1] / "src" / "models" / "training.py").read_text()


def _load(name: str):
    """Executes one top-level function of training.py without importing the whole module."""
    start = _SRC.index(f"def {name}(")
    end = re.search(r"\n(?:def |class |@)", _SRC[start + 4:]).start() + start + 4
    ns = {"np": np, "torch": torch}
    exec(_SRC[start:end], ns)
    return ns[name]


_base_rate = _load("_training_base_rate")
_cond_mean = _load("_conditional_mean")
_remap = _load("_remap_zone_codes")


def _cube(seed: int = 0):
    """Two zones (ids 0, 1; zone 1 twice as large) x 6 weeks; zone totals repeated in every pixel."""
    rng = np.random.default_rng(seed)
    zones = np.array([[0, 1, 1], [-1, 1, 1]])
    times = np.array([f"2018-0{m}-01" for m in range(1, 7)], dtype="datetime64[ns]")
    totals = rng.integers(0, 50, size=(6, 2)).astype(np.float32)
    y = totals[:, zones.clip(min=0)]
    y[:, zones < 0] = np.nan
    return y, np.broadcast_to(zones, (6,) + zones.shape), times, totals


class BaseRateTest(unittest.TestCase):
    pop = np.array([1000.0, 4000.0])

    def test_counts_each_zone_week_once(self):
        y, z, t, totals = _cube()
        cases, exposure, n = _base_rate(y, z, t, None, self.pop)
        self.assertAlmostEqual(cases, float(totals.sum()))
        self.assertAlmostEqual(exposure, 6 * self.pop.sum())
        self.assertEqual(n, 12)

    def test_validation_and_test_labels_do_not_matter(self):
        y, z, t, _ = _cube()
        ref = _base_rate(y, z, t, "2018-03-01", self.pop)
        y2 = y.copy()
        y2[3:] = np.where(np.isfinite(y2[3:]), 1e6, np.nan)   # change every label after train_end
        self.assertEqual(ref, _base_rate(y2, z, t, "2018-03-01", self.pop))

    def test_truncated_sign_restored(self):
        y, z, t, totals = _cube()
        cases, _, _ = _base_rate(-np.abs(y), z, t, None, self.pop)
        self.assertAlmostEqual(cases, float(totals.sum()))

    def test_missing_weeks_drop_exposure(self):
        y, z, t, totals = _cube()
        y[2, z[2] == 1] = np.nan                      # zone 1 unreported in week 3
        cases, exposure, n = _base_rate(y, z, t, None, self.pop)
        self.assertAlmostEqual(cases, float(totals.sum() - totals[2, 1]))
        self.assertAlmostEqual(exposure, 6 * self.pop.sum() - self.pop[1])
        self.assertEqual(n, 11)


class RemapTest(unittest.TestCase):
    def test_gaul_codes_index_zone_pop(self):
        # Regression (v15 crash 2026-12-19): GAUL codes larger than the number of zones must be
        # remapped before indexing zone populations; out-of-zone (-1) and unknown codes give -1.
        codes = np.array([[6333, 13352, -1], [13352, 99999, 6333]])
        lut = np.full(13353, -1, dtype=np.int32); lut[6333], lut[13352] = 0, 1
        ids = _remap(codes, lut)
        np.testing.assert_array_equal(ids, [[0, 1, -1], [1, -1, 0]])
        y = np.where(ids >= 0, 5.0, np.nan)[None]
        cases, exposure, n = _base_rate(y, ids[None], np.array(["2018-01-01"], dtype="datetime64[ns]"),
                                        None, np.array([10.0, 20.0]))
        self.assertEqual((cases, exposure, n), (10.0, 30.0, 2))


class ConditionalMeanTest(unittest.TestCase):
    lam = torch.tensor([0.01, 0.5, 2.0, 30.0], dtype=torch.float64)

    def test_untruncated_unchanged(self):
        trunc = torch.zeros(4, dtype=torch.bool)
        self.assertTrue(torch.equal(_cond_mean(self.lam, trunc, torch.tensor(0.3)), self.lam))
        self.assertTrue(torch.equal(_cond_mean(self.lam, None, None), self.lam))

    def test_poisson(self):
        trunc = torch.ones(4, dtype=torch.bool)
        want = self.lam / (1 - torch.exp(-self.lam))
        self.assertTrue(torch.allclose(_cond_mean(self.lam, trunc, None), want))

    def test_nb2_matches_scipy(self):
        from scipy import stats
        alpha = 0.7
        trunc = torch.tensor([True, False, True, True])
        got = _cond_mean(self.lam, trunc, torch.tensor(np.log(alpha)))
        r = 1 / alpha
        for i, m in enumerate(self.lam.numpy()):
            p0 = stats.nbinom.pmf(0, r, r / (r + m))
            want = m / (1 - p0) if trunc[i] else m
            self.assertAlmostEqual(float(got[i]), want, places=8)
        self.assertTrue(bool((got[trunc] > self.lam[trunc]).all()))


if __name__ == "__main__":
    unittest.main()
