import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("numpyro")
from bhee.unseen import folds, hidden_effects, outside_weights  # noqa: E402


def test_hidden_districts_and_the_own_province_never_give_information():
    r = np.random.default_rng(0)
    xy, admin = r.normal(size=(60, 2)), np.array([f"p{i % 12}" for i in range(60)])
    f = folds(admin)
    assert all(len(np.unique(f[admin == a])) == 1 for a in np.unique(admin))
    W = outside_weights(xy, admin, f != 2)
    assert (W[:, f == 2] == 0).all() and (W[admin[:, None] == admin[None]] == 0).all()
    assert np.allclose(W.sum(1), 1) and ((W > 0).sum(1) == 10).all()


def test_predicted_effects_are_accurate_and_calibrated_when_similarity_is_real():
    r = np.random.default_rng(1)
    x, noise = r.normal(size=(320, 2)), r.normal(size=(320, 2))
    u = 1.5 * np.sin(x[:, 0]) + 0.7 * x[:, 1] + 0.4 * r.normal(size=320)
    draws = u[None, :200] + 0.1 * r.normal(size=(400, 200))
    z = r.normal(size=(400, 120))
    p = {k: hidden_effects(draws, X, Y, z) for k, X, Y in (("none", [], []), ("env", [x[:200]], [x[200:]]), ("other", [noise[:200]], [noise[200:]]))}
    err = {k: np.sqrt(np.mean((v.mean(0) - u[200:]) ** 2)) for k, v in p.items()}
    assert err["env"] < 0.55 and err["env"] < 0.6 * err["none"] and err["other"] > 0.9 * err["none"]
    for v in p.values():
        lo, hi = np.quantile(v, [0.1, 0.9], axis=0)
        assert 0.68 < np.mean((u[200:] > lo) & (u[200:] < hi)) < 0.92
