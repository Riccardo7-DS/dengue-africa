import numpy as np
import pandas as pd

from bhee.anomalies import harmonics, split, windows

WEEKS = pd.date_range("2000-01-03", "2012-12-31", freq="7D").to_numpy().astype("datetime64[D]")


def test_parts_add_up_and_find_the_truth():
    rng = np.random.default_rng(0)
    s = harmonics(WEEKS)[:, 1:] @ np.array([3.0, 1, 0, 0.5, 0, 0])
    a = 20 + s[None, :, None] + rng.normal(0, 0.5, (4, len(WEEKS), 2))
    p = split(a, WEEKS, 2006)
    ok = np.isfinite(p["level"][0, :, 0])
    assert ok.sum() == (WEEKS >= np.datetime64("2006-01-01")).sum()
    assert np.allclose(sum(p.values())[:, ok], a[:, ok], atol=1e-4)
    assert np.allclose(p["level"][:, ok], 20, atol=0.2) and np.abs(p["seas"][0, ok, 0] - s[ok]).max() < 0.4


def test_expectation_uses_no_week_of_the_same_or_a_later_year():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(2, len(WEEKS), 1))
    b = a.copy()
    b[:, WEEKS >= np.datetime64("2010-01-01")] += 100
    p, q = split(a, WEEKS, 2006), split(b, WEEKS, 2006)
    m = WEEKS < np.datetime64("2011-01-01")
    for k in ("level", "seas"):
        assert np.array_equal(p[k][:, m], q[k][:, m], equal_nan=True)


def test_window_ends_the_week_before_the_issue_week():
    a = np.arange(30.0)[None, :, None]
    assert windows(a, np.array([12]))[0, 0].tolist() == list(range(3, 12))
