"""Phase 2 recalibration (intercept + dispersion, Phase 1's T0 rule) recovers a known shift and dispersion."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/adapt"))
from phase2_ee_baseline import InterceptDispersionRecalibrator  # noqa: E402


def _draw(rng, mu, alpha):
    return rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))


def test_recovers_shift_and_dispersion():
    rng = np.random.default_rng(0)
    mu_model = rng.gamma(2.0, 5.0, 20000)                  # the model's means
    b0_true, alpha_true = -0.7, 0.4                        # truth: model overpredicts by exp(0.7), alpha 0.4
    y = _draw(rng, mu_model * np.exp(b0_true), alpha_true)
    r = InterceptDispersionRecalibrator(5.0, 2.0).fit(mu_model, y, np.zeros_like(y), np.log(0.05))
    assert abs(r.info["b0"] - b0_true) < 0.05
    assert abs(0.05 * r.info["alpha_scale"] - alpha_true) < 0.05
    assert np.allclose(r.predict(mu_model), mu_model * np.exp(r.info["b0"]))


def test_scales_row_dispersion():
    """Two groups with model alphas 0.1 and 10, both truly 2x larger: one shared scale of 2 is recovered."""
    rng = np.random.default_rng(1)
    mu = rng.gamma(2.0, 5.0, 30000)
    la_model = np.where(np.arange(mu.size) % 2 == 0, np.log(0.1), np.log(10.0))
    y = _draw(rng, mu, 2.0 * np.exp(la_model))
    r = InterceptDispersionRecalibrator(5.0, 2.0).fit(mu, y, np.zeros_like(y), la_model)
    assert abs(r.info["alpha_scale"] - 2.0) < 0.2
    assert np.allclose(r.log_alpha(la_model), la_model + np.log(r.info["alpha_scale"]))
