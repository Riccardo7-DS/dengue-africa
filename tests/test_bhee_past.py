import numpy as np

from bhee.data import past_levels


def test_past_level_is_causal_shrunk_and_ignores_missing_reports():
    rng = np.random.default_rng(0)
    pop, country = np.full(20, 1e5), np.array(["A"] * 20)
    r = np.exp(rng.normal(0, 1, 20))
    y = rng.poisson(5 * r[:, None], (20, 200)).astype(float)
    pos = np.zeros(y.shape, bool)
    lev, w = past_levels(y, pop, country, pos)
    assert np.corrcoef(lev[:, -1], np.log(r))[0, 1] > 0.98
    assert np.abs(lev[:, 0]).max() < np.abs(lev[:, -1]).max() and (np.diff(w, axis=1) > -1e-9).all()
    y2 = y.copy()
    y2[:, 100:] = 999
    assert np.array_equal(past_levels(y2, pop, country, pos)[0][:, :100], lev[:, :100])
    y3 = y.copy()
    y3[3, 50:] = np.nan                                         # not reported: no evidence for a low level
    a, wa = past_levels(y3, pop, country, pos)
    assert abs(a[3, -1] - lev[3, -1]) < 0.35 and wa[3, -1] < w[3, -1]
    b, _ = past_levels(y3, pop, country, ~pos)                  # positive-only source: silence means zero
    assert b[3, -1] < a[3, -1] - 0.5
    n, wn = past_levels(np.full(y.shape, np.nan), pop, country, pos)
    assert (n == 0).all() and (wn == 0).all()
