import numpy as np
import pandas as pd

from bhee.transfer import leave_one_out, rule


def cells(slope):
    r = np.random.default_rng(0)
    return pd.DataFrame([{"country": f"C{c}", "period": p, "horizon": h, "budget": b, "x": float(c), "noise": r.normal(),
                          "gain": slope * (c - 3) + 0.1 * h} for c in range(9) for p in "AB" for h in (1, 4) for b in ("1", "3")])


def test_rule_finds_a_real_predictor_only():
    t = cells(0.5)
    p = leave_one_out(t, "x")
    assert np.allclose(p, t["gain"])                       # exact: linear, and horizon means shift with the left-out country
    a, b = rule(t, "x", n=100), rule(t, "noise", n=100)
    assert a["error"] < 1e-6 and a["p"] < 0.02 and a["policy"] > a["always_global"]
    assert b["error"] > 0.5 * b["error_mean_only"] and b["p"] > 0.05
