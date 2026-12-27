import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax")
from bhee.false_alarms import QUANT, Curve, exceedance


def test_exceedance_recovers_a_negative_binomial():
    rng = np.random.default_rng(0)
    y = rng.poisson(rng.gamma(2.0, 20.0, 200_000))
    d = pd.DataFrame([np.quantile(y, [.025, .1, .5, .9, .975])] * 4, columns=QUANT)
    least = np.array([10.0, 30.0, 60.0, 120.0])
    assert np.allclose(exceedance(d, least), [(y >= k).mean() for k in least], atol=0.03)


def test_curve_matches_brute_force_and_weights_match_repetition():
    rng = np.random.default_rng(1)
    s, ev = np.round(rng.normal(size=400), 1), rng.random(400) < 0.3
    s = s + ev
    c = Curve(s, ev, np.ones(400, bool))
    pairs = s[ev][:, None] - s[~ev][None]
    assert np.isclose(c()["auc"], (pairs > 0).mean() + 0.5 * (pairs == 0).mean())
    w = rng.integers(0, 3, 400)
    i = np.repeat(np.arange(400), w)
    a, b = c(w.astype(float)), Curve(s[i], ev[i], np.ones(len(i), bool))()
    assert all(np.isclose(a[k], b[k]) for k in a)
