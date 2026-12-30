"""Missing weeks are never read as zero cases in the recent-cases terms."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("numpyro")
from bhee.data import recent_reported  # noqa: E402
from bhee.model import Spec, mean  # noqa: E402


def window_sum(a, width=4):
    c = np.cumsum(np.nan_to_num(a), axis=1)
    out = np.full_like(c, np.nan)
    out[:, width - 1:] = c[:, width - 1:] - np.c_[np.zeros((len(a), 1)), c[:, :-width]]
    return out


def test_only_reported_weeks_enter():
    x = np.nan
    cases = np.array([[8., x, x, 4., x, x, x, x, x, x, x],
                      [0., 0., 2., 2., x, x, x, x, x, x, x],
                      [x] * 11])
    W = np.array([[0, .5, .5], [1., 0, 0], [.75, .25, 0]])
    r = recent_reported(cases, np.full(3, 1e5), W, window_sum, carry=4, carry_max=5)
    assert r["own"][0, 3] == 6 and r["own"][1, 3] == 1                  # reported zeros still count
    assert r["own"][0, 7] == 4 and r["own_ok"][0, 7]                    # last report, 4 weeks back
    assert r["own"][0, 8] == 4 and not r["nbr_ok"][0, 8]                # nothing near by: an older report
    assert not r["own_ok"][0, 9] and not r["own_ok"][2].any()
    assert r["nbr"][0, 3] == 1                                          # the silent neighbour has no weight
    assert np.isclose(r["nbr"][2, 3], (.75 * 12 + .25 * 4) / (.75 * 2 + .25 * 4))
    assert not r["nbr_ok"][:, 8].any()


def test_unknown_term_leaves_its_weight():
    p = {"a": np.full((1, 1), -30.), "beta": np.zeros((1, 4)), "k": np.zeros((1, 1)), "wn": np.zeros((1, 1))}
    d = {"country": np.zeros(4, int), "unit": np.zeros(4, int), "season": np.zeros((4, 4)), "log_pop": np.zeros(4),
         "own": np.array([10., 10, 0, 0]), "nbr": np.array([2., 0, 2, 0]), "ly": np.zeros(4),
         "own_ok": np.array([1., 1, 0, 0]), "nbr_ok": np.array([1., 0, 1, 0])}
    mu = np.asarray(mean(p, d, Spec(unit_intercept=False)))
    assert np.allclose(mu, [6, 10, 2, 0], atol=1e-4)
