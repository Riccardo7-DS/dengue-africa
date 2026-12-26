"""RidgedEndemicNegBin (scripts/adapt/phase2_ee_baseline.py): analytic gradient and shrinkage of the endemic part."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "adapt"))
from phase2_ee_baseline import BoundedAlphaNegBin, RidgedEndemicNegBin  # noqa: E402


def _comps(rng, n):
    s = rng.normal(size=(n, 2))
    X0 = np.c_[np.ones(n), s]
    own = rng.uniform(0, 20, n)
    return [(X0, np.full(n, 1e4)), (np.ones((n, 1)), own)], own, s


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(5)
    comps, own, _ = _comps(rng, 300)
    y = rng.poisson(1 + 0.8 * own).astype(float)
    m = RidgedEndemicNegBin()
    m.endemic_ridge_sd = 0.5
    theta = rng.normal(0, 0.3, 5)
    theta[0] = -9.0
    f, g = m._neg_ll_grad(theta, comps, y, np.zeros(300), [3, 1])
    num = np.zeros_like(theta)
    for i in range(len(theta)):
        e = np.zeros_like(theta); e[i] = 1e-6
        num[i] = (m._neg_ll_grad(theta + e, comps, y, np.zeros(300), [3, 1])[0]
                  - m._neg_ll_grad(theta - e, comps, y, np.zeros(300), [3, 1])[0]) / 2e-6
    assert np.allclose(g[:-1], num[:-1], atol=1e-5)          # the alpha entry is itself a finite difference


def test_ridge_shrinks_unidentified_endemic_season():
    rng = np.random.default_rng(6)
    comps, own, s = _comps(rng, 400)
    y = rng.poisson(0.9 * own + 1e-3).astype(float)           # no endemic signal: season is not identified
    free = BoundedAlphaNegBin().fit(comps, y, np.zeros(400))
    ridged = RidgedEndemicNegBin()
    ridged.endemic_ridge_sd = 1.0
    ridged.fit(comps, y, np.zeros(400))
    assert np.abs(ridged.coefs[0][1:]).max() <= np.abs(free.coefs[0][1:]).max() + 1e-9
    assert np.abs(ridged.coefs[0][1:]).max() < 3.0
