import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("numpyro")
from bhee.inference import _prior_vector, pool_countries  # noqa: E402
from bhee.model import SPECS  # noqa: E402
from bhee.slopes import inputs  # noqa: E402


def test_split_parts_add_up_and_have_the_right_means():
    r = np.random.default_rng(0)
    weeks = np.arange("2013-01-07", "2019-12-30", 7, dtype="datetime64[D]")
    country = np.array(["BRAZIL"] * 6 + ["PERU"] * 4)
    x = r.normal(size=(10, 1, 3)) + r.uniform(-0.5, 0.5, (10, len(weeks), 3))   # bounded: no value is clipped
    out, means = inputs(x, country, weeks)
    fit = weeks <= np.datetime64("2018-12-31")
    w, b = out["few_split"][..., :3], out["few_split"][..., 3:6]
    assert np.abs(w[:, fit].mean(1)).max() < 1e-5                       # within part: no district level left
    assert np.ptp(b, axis=1).max() == 0                                 # between part: constant in time
    for c in ("BRAZIL", "PERU"):
        assert np.abs(b[country == c][:, 0].mean(0)).max() < 1e-5
    lvl = x[:, fit].mean(1)
    full = x - means.reindex(country).to_numpy()[:, None]
    sw, sb = (x - lvl[:, None])[country == "BRAZIL"][:, fit].std((0, 1)), (lvl - means.reindex(country).to_numpy())[country == "BRAZIL"].std(0)
    assert np.allclose(w * sw + b * sb, full, atol=1e-4)
    assert (out["few"][..., 3:] == 0).all()


def test_climate_regression_moves_the_intercept_prior_only():
    spec = SPECS["sl_climate"]
    m0, _, _ = _prior_vector(spec)
    r = np.random.default_rng(1)
    X = r.normal(size=(9, 2))
    n, prec = len(m0), 400.0
    theta = np.tile(m0, (9, 1)) + 0.05 * r.normal(size=(9, n))
    theta[:, 0] += X @ [0.8, -0.5]
    stage1 = [{"precision": prec * np.eye(n), "linear": prec * t} for t in theta]
    p0, _ = pool_countries(stage1, spec)
    p1, _ = pool_countries(stage1, spec, climate=(X, np.array([1.0, 1.0])))
    assert abs(float(p1["a_mean"][0]) - (m0[0] + 0.3)) < 0.15
    assert float(p1["a_sd"][0]) < 0.5 * float(p0["a_sd"][0])
    assert np.allclose(p0["we_mean"], p1["we_mean"], atol=0.03)


def test_scrambled_weather_keeps_values_within_the_country_and_moves_every_district():
    from bhee.slopes import scramble
    x = np.random.default_rng(0).normal(size=(9, 40, 8))
    x[:, :4] = np.nan
    x[8] = np.nan
    country = np.array(["A"] * 5 + ["B"] * 4)
    s = scramble(x, country, 4)
    assert np.isnan(s[:, :4]).all() and np.isnan(s[8]).all()
    for i in range(8):
        donors = [j for j in range(8) if np.allclose(np.sort(s[i, 4:, 0]), np.sort(x[j, 4:, 0]))]
        assert len(donors) == 1 and donors[0] != i and country[donors[0]] == country[i]
