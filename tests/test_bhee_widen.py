import numpy as np

from bhee.widen import spreads


def test_controls_widen_as_much_on_average():
    d = np.array([0.5, 1.0, 3.0])
    s = spreads(d, 1.2)
    assert np.isclose((s["country"] ** 2).mean(), (d ** 2).mean()) and sorted(s["shuffled"]) == sorted(d) and (s["uniform"] == 1.2).all()
