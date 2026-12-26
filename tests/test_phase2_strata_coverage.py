"""Tests for scripts/adapt/phase2_strata_coverage.py: NB2 PIT/coverage and the regime labelling."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "adapt"))
from phase2_strata_coverage import NBPredictive, RegimeStrata, StrataConfig  # noqa: E402


def _draw(rng, mu, alpha, trunc, n):
    r = 1 / alpha
    y = rng.negative_binomial(r, r / (r + mu), size=n * 3)
    return (y[y > 0] if trunc else y)[:n]


def test_pit_uniform_and_coverage_nominal():
    rng = np.random.default_rng(1)
    for trunc in (False, True):
        y = _draw(rng, 3.0, 0.8, trunc, 20000)
        n = len(y)
        nb = NBPredictive(np.full(n, 3.0), np.full(n, 0.8), np.full(n, trunc))
        pit = nb.randomised_pit(y, rng)
        assert abs(pit.mean() - 0.5) < 0.01 and abs(pit.var() - 1 / 12) < 0.005
        hist = np.histogram(pit, bins=10, range=(0, 1))[0] / n
        assert np.abs(hist - 0.1).max() < 0.012
        lo, hi = nb.ppf(0.1), nb.ppf(0.9)
        assert ((y >= lo) & (y <= hi)).mean() >= 0.8 - 0.01      # discrete central intervals are conservative
        if trunc:
            assert lo.min() >= 1


def test_overdispersed_truth_gives_u_shaped_pit():
    rng = np.random.default_rng(2)
    y = _draw(rng, 3.0, 3.0, False, 20000)
    nb = NBPredictive(np.full(len(y), 3.0), np.full(len(y), 0.2), np.zeros(len(y), bool))
    pit = nb.randomised_pit(y, rng)
    assert (pit < 0.05).mean() + (pit > 0.95).mean() > 0.2


def test_regime_labels_on_synthetic_season():
    cfg = StrataConfig()
    rs = RegimeStrata(cfg, None)
    n = 104
    y = np.full(n, 2.0)
    y[60:72] = [5, 10, 20, 40, 80, 100, 80, 40, 20, 10, 5, 3]
    k = cfg.window
    m = np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(n)])
    ref = np.zeros(n, bool)
    ref[:] = True
    lab = rs._unit_regimes(y, m, ref)
    assert lab[65] == "peak" and lab[63] == "peak" and lab[67] == "peak"
    s = int(np.flatnonzero(lab == "onset").max())
    assert lab[s - 3] == "onset" and s < 63
    assert "decline" in set(lab[68:80])
    assert lab[10] in ("other", "low")
