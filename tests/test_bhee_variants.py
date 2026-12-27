import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax")
from bhee.compare_variants import cell_sums, gains, summary


def rows(model, shift, rng):
    w = pd.date_range("2019-01-07", periods=60, freq="7D")
    d = pd.MultiIndex.from_product([["V"], ["P", "Q"], [1, 4], ["0"], range(5), w],
                                   names=["period", "country", "horizon", "budget", "zone", "week"]).to_frame(index=False)
    return d.assign(model=model, log_score=rng.normal(0, 0.1, len(d)) + shift)


def test_gain_is_recovered_and_no_gain_is_not_significant():
    rng = np.random.default_rng(0)
    d = pd.concat([rows("a", 0.1, rng), rows("b", 0, rng), rows("c", 0, rng)])
    x = summary(gains(cell_sums(d, "a", "b")), None).iloc[0]
    assert abs(x["gain"] - 0.1) < 0.02 and x["lo"] > 0 and x["won"] == x["cells"] == 4
    y = summary(gains(cell_sums(d, "c", "b")), None).iloc[0]
    assert y["lo"] < 0.01 and y["hi"] > -0.01
    assert set(summary(gains(cell_sums(d, "a", "b")), "horizon")["value"]) == {1, 4}
