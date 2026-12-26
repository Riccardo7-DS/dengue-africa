"""GatedResidualModel (scripts/adapt/phase2_v15_residual.py): B outside the gate, a recovered effect inside it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "adapt"))
from phase2_v15_residual import GatedResidualModel, V15ResidualConfig  # noqa: E402


def _frame(rng, n):
    a = rng.normal(0, 1.2, n)
    return pd.DataFrame({"B": rng.uniform(2, 30, n), "alpha_B": 0.5, "truncated": False, "deep_A": a,
                         "deep_Dz": rng.normal(0, 1, n), "deep_hi": np.maximum(a - 1, 0),
                         "deep_lo": np.maximum(-1 - a, 0), "gate_ref_q": 10.0})


def test_gate_keeps_baseline_outside_and_recovers_effect_inside():
    rng = np.random.default_rng(3)
    d = _frame(rng, 20000)
    gate = d["deep_A"].values > 0
    mu = d["B"].values * np.exp(np.where(gate, 0.3 + 0.4 * d["deep_A"].values, 0.0))
    r = 1 / 0.5
    d["y"] = rng.negative_binomial(r, r / (r + mu)).astype(float)
    m = GatedResidualModel(V15ResidualConfig(), "", "level+anom", "anom").fit(d)
    pred = m.predict(d)
    assert np.allclose(pred[~gate], d["B"].values[~gate])
    assert np.allclose(m.log_alpha(d)[~gate], np.log(0.5))
    c = m.coef
    assert m.n_gated == gate.sum()
    # A enters linearly and through the hinge (A-1)+ inside the gate; the fitted surface should match 0.3 + 0.4 A
    g = gate & (d["deep_A"].values < 3)
    eff = np.log(pred[g] / d["B"].values[g])
    assert np.abs(eff - (0.3 + 0.4 * d["deep_A"].values[g])).mean() < 0.06, c


def test_base_gate_uses_unit_reference():
    rng = np.random.default_rng(4)
    d = _frame(rng, 50)
    d.loc[:9, "gate_ref_q"] = np.nan
    m = GatedResidualModel(V15ResidualConfig(), "", "level+anom", "base")
    g = m.mask(d)
    assert not g[:10].any()
    assert (g[10:] == (d["B"].values[10:] > 10.0)).all()


def test_direction_gate_opens_when_baseline_expects_growth():
    rng = np.random.default_rng(7)
    d = _frame(rng, 40)
    d["own_log"] = np.log1p(np.full(40, 10.0))
    m = GatedResidualModel(V15ResidualConfig(), "", "level+anom", "dir")
    assert (m.mask(d) == (d["B"].values > 10.0)).all()
