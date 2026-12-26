"""Phase 2 DLNM / GAM residual: spline basis properties and recovery of a known environmental effect."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/adapt"))
from phase2_env_residual import EnvResidualConfig, EnvResidualModel, NaturalSpline  # noqa: E402


def test_natural_spline_linear_outside_and_spans_lines():
    rng = np.random.default_rng(0)
    s = NaturalSpline(3).fit(rng.normal(size=5000))
    x = np.linspace(s.knots[-1] + 0.1, s.knots[-1] + 3, 30)
    B = s.basis(x)
    assert np.allclose(np.diff(B, n=2, axis=0), 0, atol=1e-9)          # linear beyond the last knot
    xs = np.linspace(-2, 2, 200)
    X = np.column_stack([np.ones_like(xs), s.basis(xs)])
    coef, *_ = np.linalg.lstsq(X, 3 - 2 * xs, rcond=None)
    assert np.allclose(X @ coef, 3 - 2 * xs, atol=1e-8)                 # contains the linear functions


def _synthetic(n: int, cfg: EnvResidualConfig, rng) -> pd.DataFrame:
    d = {"B": rng.gamma(2.0, 5.0, n), "alpha_B": np.full(n, 0.3), "truncated": np.zeros(n, bool)}
    for v in cfg.weekly_vars:
        base = rng.normal(size=n)
        for k in range(cfg.extra_lags + 1):
            d[f"lag_{v}_{k}"] = base + 0.3 * rng.normal(size=n)
    d = pd.DataFrame(d)
    recent = d[[f"lag_t2m_mean_{k}" for k in range(4)]].mean(axis=1).values
    mu = d["B"].values * np.exp(0.4 * recent)                           # true residual: +0.4 per unit of recent t2m
    d["y"] = rng.negative_binomial(1 / 0.3, 1 / (1 + 0.3 * mu))
    return d, mu


def test_gam_and_dlnm_residuals_recover_effect():
    rng = np.random.default_rng(1)
    cfg = EnvResidualConfig()
    fit, _ = _synthetic(30000, cfg, rng)
    test, mu_true = _synthetic(5000, cfg, rng)
    for kind in ("GAM", "DLNM"):
        m = EnvResidualModel(cfg, kind).fit(fit)
        r = np.corrcoef(np.log(m.predict(test)), np.log(mu_true))[0, 1]
        r_b = np.corrcoef(np.log(test["B"]), np.log(mu_true))[0, 1]
        assert r > r_b + 0.02, (kind, r, r_b)
        assert abs(m.coef["alpha_scale"] - 1.0) < 0.15                 # dispersion stays B's
