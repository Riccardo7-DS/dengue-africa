import numpy as np
import pandas as pd

from bhee.ood import district_errors, partial_rank


def test_partial_rank_removes_the_confounder():
    r = np.random.default_rng(0)
    z = r.normal(size=2000)
    x, y = z + 0.3 * r.normal(size=2000), z + 0.3 * r.normal(size=2000)
    assert abs(partial_rank(x, y, z[:, None])) < 0.1 and partial_rank(x, x + y, z[:, None]) > 0.5


def test_district_errors():
    d = pd.DataFrame({"zone": np.repeat([1, 2], 10), "y": 9.0, "pred": np.repeat([9.0, 99.0], 10), "median": 9.0,
                      "pit": np.r_[np.full(10, 0.5), np.full(10, 0.001)]})
    e = district_errors(d)
    assert np.allclose(e["level"], [0, np.log(991 / 91)]) and e["outside"].tolist() == [0, 1]
