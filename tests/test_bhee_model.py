"""BH-EE: likelihood, design, sampling and scoring checks on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("numpyro")
from scipy.stats import nbinom  # noqa: E402

from bhee.data import Design, build_design  # noqa: E402
from bhee.inference import fit_svi, sample_prior, transfer_prior  # noqa: E402
from bhee.model import Spec, arrays, draws_mu, nb2_loglik  # noqa: E402
from bhee.scoring import crps_ensemble, nb_logpmf, sample_y, score_rows  # noqa: E402


def test_nb2_matches_scipy_and_truncates():
    y, mu, la = np.array([0., 1, 7, 300]), np.array([.2, 3., 5., 250.]), np.log(np.array([.5, 1.5, 2., .1]))
    r = np.exp(-la)
    ref = nbinom.logpmf(y, r, r / (r + mu))
    assert np.allclose(nb_logpmf(y, mu, la, np.zeros(4)), ref, atol=1e-9)
    assert np.allclose(np.asarray(nb2_loglik(y, mu, la, np.zeros(4))), ref, atol=2e-3)
    k = np.arange(1, 4000)
    assert np.exp(nb_logpmf(k, 3.0, 0.4, 1.0)).sum() == pytest.approx(1, abs=1e-6)


def test_sample_y_moments_and_truncation():
    rng = np.random.default_rng(0)
    y = sample_y(np.full((200000, 1), 4.0), np.log(np.array([[.5]])), np.zeros(1), rng)
    assert y.mean() == pytest.approx(4, rel=.02) and y.var() == pytest.approx(4 + .5 * 16, rel=.05)
    z = sample_y(np.full((200000, 1), .5), np.log(np.array([[1.]])), np.ones(1), rng)
    assert z.min() >= 1 and z.mean() == pytest.approx(.5 / (1 - 1 / 1.5), rel=.02)


def test_crps_point_mass():
    assert np.allclose(crps_ensemble(np.array([3.]), np.full((10, 1), 5.)), 2)


def synthetic(C=6, units=12, weeks=80, seed=0):
    rng = np.random.default_rng(seed)
    a, lam = rng.normal(-11, .6, C), rng.normal(np.log(.6), .15, C)
    rows = []
    for c in range(C):
        for i in range(units):
            u, pop, y4 = rng.normal(0, .7), np.exp(rng.normal(11.5, .6)), [1.] * 4
            for t in range(weeks):
                w = 2 * np.pi * t / 52
                s = np.array([np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])
                own = np.mean(y4[-4:])
                mu = pop * np.exp(a[c] + u + .5 * s[0]) + np.exp(lam[c]) * own
                y = rng.poisson(rng.gamma(2.5) * mu / 2.5)
                y4.append(y)
                rows.append((f"C{c}", c * 100 + i, c, y, pop, own, *s, pd.Timestamp("2015-01-05") + pd.Timedelta(weeks=t)))
    d = pd.DataFrame(rows, columns=["country", "zone", "admin1", "y", "population", "own", "s1", "c1", "s2", "c2", "week"])
    return d.assign(own_log=np.log1p(d.own), nbr_log=0., ly_log=0., truncated=False), a, lam


def test_recovers_parameters_and_transfers():
    d, a, lam = synthetic()
    src, tgt = d[d.country != "C5"].reset_index(drop=True), d[d.country == "C5"].reset_index(drop=True)
    spec = Spec()
    post, info = fit_svi(build_design(src), spec, steps=1500)
    assert abs(info["loss_change"]) < .01
    assert np.corrcoef(np.asarray(post["a"]).mean(0)[:, 0], a[:5])[0, 1] > .8
    own = np.exp(np.asarray(post["k"])) / (1 + np.exp(np.asarray(post["wn"])))
    assert np.allclose(own.mean(0)[:, 0], np.exp(lam[:5]), atol=.2)
    prior = transfer_prior(post, spec)
    sup, ev = tgt[tgt.week < "2015-07-01"], tgt[tgt.week >= "2015-07-01"]
    units = np.sort(tgt.zone.unique())
    ds, de = build_design(sup, ["C5"], units), build_design(ev, ["C5"], units)
    zero = sample_prior(de, spec, prior)
    few, _ = fit_svi(ds, spec, prior, steps=1000)
    s0 = score_rows(ev, *draws_mu(zero, arrays(de), spec)).log_score.mean()
    s1 = score_rows(ev, *draws_mu(few, arrays(de), spec)).log_score.mean()
    assert s1 > s0


def test_target_without_rows_keeps_unit_index():
    d, _, _ = synthetic(C=1, units=3, weeks=5)
    out = build_design(d[d.zone < 2], ["C0"], np.array([0, 1, 2]))
    assert isinstance(out, Design) and len(out.units) == 3 and out.unit.max() == 1


def test_year_level_widens_what_one_short_season_can_say():
    d, _, _ = synthetic(weeks=208)                              # four years without year-to-year shocks added below
    rng = np.random.default_rng(1)
    shock = {(c, y): np.exp(rng.normal(0, .8)) for c in d.country.unique() for y in range(2014, 2021)}
    d["y"] = rng.poisson(d.y * [shock[k] for k in zip(d.country, d.week.dt.year)])
    d["own_log"] = 0.                                           # endemic part only
    src = d[d.country != "C5"].reset_index(drop=True)
    sup = d[(d.country == "C5") & (d.week < "2015-04-01")].reset_index(drop=True)
    sd = {}
    for year in (False, True):
        spec = Spec(epidemic=False, year=year)
        post, _ = fit_svi(build_design(src), spec, steps=1500)
        prior = transfer_prior(post, spec)
        few, _ = fit_svi(build_design(sup, ["C5"]), spec, prior, steps=1500)
        sd[year] = np.asarray(few["a"]).std()
    assert .5 < prior["ysd_a"] < 1.2
    assert sd[True] > 2 * sd[False] and sd[True] > .3


@pytest.mark.parametrize("mu,alpha", [(.02, 1.), (.5, 20.), (3., .5), (60., 30.)])
def test_truncated_draws_follow_the_truncated_distribution(mu, alpha):
    z = sample_y(np.full((100000, 1), mu), np.full((100000, 1), np.log(alpha)), np.ones(1), np.random.default_rng(3))[:, 0]
    r = 1 / alpha
    k = np.array([1, 2, 5, 30, 60, 300])
    p0 = nbinom.pmf(0, r, r / (r + mu))
    cdf = (nbinom.cdf(k, r, r / (r + mu)) - p0) / (1 - p0)
    assert z.min() >= 1 and np.allclose((z[:, None] <= k).mean(0), cdf, atol=.006)


def test_two_stage_pooling_recovers_mean_and_spread():
    """Exact Gaussian country likelihoods: the pooled mean and spread must match the generating values."""
    from bhee.inference import _prior_vector, pool_countries
    spec = Spec(year=True)
    m0, _, hs = _prior_vector(spec)
    rng = np.random.default_rng(0)
    g, sd = m0 + .3 * hs, .8 * hs
    st = []
    for _ in range(40):
        se = .2 * hs
        x = rng.normal(rng.normal(g, sd), se)
        st.append({"precision": np.diag(1 / se ** 2), "linear": x / se ** 2})
    prior, q = pool_countries(st, spec, warmup=300, draws=300)
    assert q["max_rhat"] < 1.05 and q["divergences"] == 0
    assert np.all(np.abs(q["g"].mean(0) - g) < 4 * sd / np.sqrt(40)) and np.allclose(q["sd"].mean(0) / sd, 1, atol=.45)
    assert set(prior) >= {"a_mean", "a_sd", "tau_log_mean", "ysd_a", "ysd_k", "ysd_log_alpha"}


def test_neighbour_rates_ignore_districts_without_credible_population():
    from types import SimpleNamespace

    from bhee.data import neighbour_matrix
    rng = np.random.default_rng(0)
    z = pd.DataFrame({"country": ["A"] * 30 + ["B"] * 8, "lon": rng.uniform(0, 5, 38), "lat": rng.uniform(0, 5, 38),
                      "population": 5e4})
    z.loc[3, "population"] = 0.002
    W = neighbour_matrix(SimpleNamespace(zones=z, cfg=SimpleNamespace(k_neighbours=10))).toarray()
    assert np.allclose(W.sum(1), 1) and not W[:, 3].any() and not np.diag(W).any()
    assert ((W[:30] > 0).sum(1) == 10).all() and not W[:30, 30:].any() and ((W[30:] > 0).sum(1) == 7).all()


def test_static_basis_ignores_other_countries_and_centres():
    from bhee.covariates import reduce_blocks
    rng = np.random.default_rng(0)
    c, b = np.repeat(["BRAZIL", "A"], [200, 40]), [rng.normal(size=(240, 20)), rng.normal(3, 2, (240, 3))]
    z = reduce_blocks(b, c, "BRAZIL", 5)
    b2 = [x.copy() for x in b]
    b2[0][200:] *= 7                                         # another country's inputs must not move Brazil's components
    assert np.allclose(z[:200], reduce_blocks(b2, c, "BRAZIL", 5)[:200]) and np.allclose(z[:200].mean(0), 0, atol=.02)
    b[1][5] = np.nan
    assert (reduce_blocks(b, c, "BRAZIL", 5)[5] == 0).all()


def test_weather_slopes_are_recovered():
    src, _, _ = synthetic(C=2, units=30, weeks=100, seed=3)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(len(src), 8))
    mu = src.population * np.exp(-9.5 + .5 * x[:, 0]) + .5 * np.exp(.3 * x[:, 3]) * src.own
    src["y"] = rng.poisson(rng.gamma(5, size=len(src)) * mu / 5)
    from bhee.inference import wide_prior
    spec = Spec(unit_intercept=False, weather_end=True, weather_epi=True)
    d = src[src.country == "C0"].reset_index(drop=True)
    post, _ = fit_svi(build_design(d, x=x[(src.country == "C0").to_numpy()]), spec, wide_prior(spec), steps=1500)
    we, wk = np.asarray(post["we"])[:, 0], np.asarray(post["wk"])[:, 0]
    assert we.mean(0)[0] == pytest.approx(.5, abs=.1) and wk.mean(0)[3] == pytest.approx(.3, abs=.1)
    assert np.abs(we.mean(0)[1:]).max() < .1


def test_environment_prior_on_district_levels():
    """u_i ~ N(w' z_i, tau^2): the fast fit must agree with NUTS on w and its uncertainty, and pass w on to new districts."""
    from bhee.inference import fit_nuts, wide_prior
    rng = np.random.default_rng(4)
    U, T = 60, 40
    z = pd.DataFrame(rng.normal(size=(U, 8)), index=np.arange(U))
    u = .8 * z[0] - .4 * z[2] + rng.normal(0, .6, U)
    d = pd.DataFrame({"zone": np.repeat(np.arange(U), T), "t": np.tile(np.arange(T), U)})
    d = d.assign(country="A", admin1=0, population=1e5, own_log=0., nbr_log=0., ly_log=0., truncated=False, s1=0., c1=0., s2=0.,
                 c2=0., week=pd.Timestamp("2015-01-05") + pd.to_timedelta(7 * d.t, "D"))
    d["y"] = rng.poisson(rng.gamma(2, size=len(d)) / 2 * 1e5 * np.exp(-10 + u.to_numpy()[d.zone]))
    spec = Spec(epidemic=False, year=True, static="env")
    fit = d[d.zone < 45].reset_index(drop=True)
    D = build_design(fit, ["A"], np.arange(U), static=z)
    svi, _ = fit_svi(D, spec, wide_prior(spec), steps=2500, n_draws=1000)
    nuts, info = fit_nuts(D, spec, wide_prior(spec))
    a, b = np.asarray(svi["wz"])[:, 0], np.asarray(nuts["wz"])[:, 0]
    assert info["max_rhat"] < 1.05
    assert abs(b.mean(0)[0] - .8) < 4 * b.std(0)[0] and abs(b.mean(0)[2] + .4) < 4 * b.std(0)[2]
    print(np.c_[a.mean(0), b.mean(0), a.std(0), b.std(0)].round(3), np.asarray(svi["tau"]).mean(), np.asarray(nuts["tau"]).mean())
    assert np.abs(a.mean(0) - b.mean(0)).max() < .5 * b.std(0).min() and np.allclose(a.std(0) / b.std(0), 1, atol=.35)
    new = (z.to_numpy() @ b.T)[45:].mean(1)                                    # districts without any count
    assert np.corrcoef(new, u[45:])[0, 1] > .6


def yearly_districts(units=40, years=6, tau=0.5, t=0.8, ta=0.4, seed=0):
    """Endemic-only country whose district effects have a persistent part (tau) and a part redrawn every year (t)."""
    rng = np.random.default_rng(seed)
    w = pd.date_range("2013-01-07", periods=52 * years, freq="7D")
    yr = w.year - w.year.min()
    lev, u, e = rng.normal(-10, ta, yr.max() + 1), rng.normal(0, tau, units), rng.normal(0, t, (units, yr.max() + 1))
    x = np.arange(len(w)) * 2 * np.pi / 52.18
    d = pd.DataFrame({"zone": np.repeat(np.arange(units), len(w)), "week": np.tile(w, units), "country": "X", "admin1": 0,
                      "population": 1e5, "s1": np.tile(np.sin(x), units), "c1": np.tile(np.cos(x), units), "s2": 0.0,
                      "c2": 0.0, "own_log": 0.0, "nbr_log": 0.0, "ly_log": 0.0, "truncated": False})
    mu = 1e5 * np.exp((lev[yr][None] + u[:, None] + e[:, yr]).ravel())
    d["y"] = rng.poisson(rng.gamma(4, mu / 4)).astype(float)
    return d, u, e


def test_district_effects_split_into_persistent_and_yearly_parts():
    from bhee.inference import fit_nuts, wide_prior
    spec = Spec(epidemic=False, year=True, unit_year=True)
    d, u, _ = yearly_districts()
    post, _ = fit_svi(build_design(d), spec, wide_prior(spec), steps=2000)
    assert np.asarray(post["tau"]).mean() == pytest.approx(u.std(), abs=0.2)
    assert np.asarray(post["ysd_u"]).mean() == pytest.approx(0.8, abs=0.12)
    m = np.asarray(post["u"]).mean(0)
    assert np.corrcoef(m, u)[0, 1] > 0.7 and m.std() < 1.3 * u.std()
    # short record, spreads frozen as for a target: the fast fit agrees with NUTS in level and uncertainty
    prior = {**{k: v for k, v in wide_prior(spec).items() if not k.startswith("ysd_log")},
             "ysd_a": 0.4, "ysd_log_alpha": 0.2, "ysd_u": 0.8, "tau_log_mean": np.log(0.5), "tau_log_sd": 0.1}
    s = d[(d["week"] >= "2016-09-01") & (d["week"] < "2017-04-01") & (d["zone"] < 15)].reset_index(drop=True)
    a, _ = fit_svi(build_design(s), spec, prior, steps=2500, n_draws=1000)
    b, i = fit_nuts(build_design(s), spec, prior)
    assert i["max_rhat"] < 1.05
    for k in ("a", "u"):
        x, y = (np.asarray(q[k]).reshape(len(q[k]), -1) for q in (a, b))
        assert np.abs(x.mean(0) - y.mean(0)).max() < 0.2
        assert np.allclose(x.std(0).mean(), y.std(0).mean(), rtol=0.2), k
