"""NumPyro model: Bayesian hierarchical endemic-epidemic regression (BH-EE).

    y_it ~ NB2(mu_it, alpha_c), zero-truncated on positive-only rows
    mu_it = N_i exp(a_c + u_i + beta_c' s_t)                                               endemic
            + exp(k_c + v_i + g_c' s_t) [ w_own O_{i,t-h} + w_nbr S_{i,t-h} (+ w_ly L_it) ]   epidemic
    (w_own, w_nbr, w_ly) = softmax(0, wn_c, wl_c)
Phase 3 adds, one at a time: we_c' x_it (weather) or wz_c' z_i (static representation) in the endemic exponent, or
wk_c' x_it in the epidemic one. The slopes are country parameters like the others, so their mean and spread are learned
from the source countries. wz_c' z_i without a district effect is the environment-conditioned level of the district.
Phase 4 has both: the district's level is u_i ~ N(wz_c' z_i, tau_c^2), a prior set by the environment that the district's
own counts then correct. With static_fixed the mapping learned in the source countries is not updated in the target.

O: own mean cases over the 4 weeks to the origin; S: neighbour incidence x population; L: cases one year earlier.
With data.PanelRows(missing="skip") O and S use reported weeks only, and where one is unknown its weight goes to the other.
The local, spatial and last-year coefficients are lambda = K w_own, phi = K w_nbr, psi = K w_ly with K = exp(k): the
total K alone decides the stability of the recursion (the neighbour weights sum to 1), and a coefficient near 0 is a
bounded weight, not a log coefficient drifting to -inf, so the spread between countries stays transferable.
Country parameters are drawn from global normals; u_i and v_i are district effects. The joint source
model is centred (years of data per country), the target model non-centred (short records).
With Spec.year, a_c, k_c and log alpha_c each get a country-by-calendar-year deviation whose spread is learned from the
source countries and frozen for the target. Weeks of one season are not independent evidence on a country: without this
level a few quiet months fix a_c and alpha_c far too tightly. Forecast years get new draws of the deviation.
Parameter uncertainty is carried by the posterior; overdispersion by alpha. Intercepts are not reporting rates.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import gammaln

from bhee.data import Design

# Country-level blocks: name -> (dimension, prior mean, prior sd of the global mean, half-normal scale of the spread)
BLOCKS = {
    "a": (1, -12.0, 3.0, 1.5),            # log weekly reported incidence per person
    "beta": (4, 0.0, 1.0, 0.5),           # seasonal harmonics of the endemic part
    "k": (1, -0.3, 0.5, 0.3),             # log total epidemic coefficient
    "g": (4, 0.0, 0.5, 0.3),              # seasonal harmonics of the epidemic part
    "wn": (1, -2.0, 1.0, 1.0),            # neighbour weight, logit against the own weight
    "wl": (1, -2.0, 1.0, 1.0),            # last-year weight, logit against the own weight
    "log_alpha": (1, 0.0, 1.0, 0.7),      # overdispersion
    "we": (8, 0.0, 0.3, 0.15),            # weather slopes, endemic (per within-country sd)
    "wa": (8, 0.0, 0.3, 0.15),            # slopes of a second weather input, endemic (bhee.anomalies)
    "wk": (8, 0.0, 0.15, 0.1),            # weather slopes, epidemic
    "wz": (8, 0.0, 0.3, 0.2),             # static slopes, endemic (per sd of a component)
}

# year deviations: half-normal scale of their spread; "u": of the district-by-year effects (Spec.unit_year)
YEAR = {"a": 0.5, "k": 0.2, "log_alpha": 0.5, "u": 0.5}


@dataclass(frozen=True)
class Spec:
    """Which levels are active. country=False is complete pooling."""

    country: bool = True
    unit_intercept: bool = True
    unit_year: bool = False               # district effect = persistent part + a part redrawn every calendar year
    unit_own: bool = False
    epi_season: bool = False
    last_year: bool = False
    year: bool = False
    weather_end: bool = False
    weather_epi: bool = False
    weather_src: str = "month"            # EE3's monthly terms, or a file of bhee.attention: 9 weeks
    weather_src2: str = ""                # a second file with its own 8 slopes, columns 8-15 of x
    static: str = ""                      # "", raw, trained or random
    static_fixed: bool = False            # the target keeps the source countries' mean mapping wz
    slopes: str = ""                      # target weather slopes: "" partially pooled, fixed (source mean), local (no pooling)
    climate: bool = False                 # prior mean of the country intercept from its mean climate (bhee.slopes)
    local: float = 0.0                    # > 0: no source countries; the weak prior of a country fitted alone, its sds times this
    season: str = ""                      # target season prior: "" from the sources, own (generic, narrow, centred on no season),
                                          # narrow (the sources' mean, the same narrow sds)
    epidemic: bool = True                 # False: endemic part only (strict zero-shot)

    def blocks(self) -> list[str]:
        out = ["a", "beta", "log_alpha"]
        if self.epidemic:
            out += ["k", "wn"] + ["g"] * self.epi_season + ["wl"] * self.last_year
        return out + ["we"] * self.weather_end + ["wa"] * bool(self.weather_src2) + ["wk"] * self.weather_epi + ["wz"] * bool(self.static)

    @property
    def weather(self) -> bool:
        return self.weather_end or self.weather_epi

    def year_blocks(self) -> list[str]:
        return [b for b in ("a", "k", "log_alpha") if b in self.blocks()] if self.year else []

    def spreads(self) -> list[str]:
        """Year spreads that are learned from the source countries."""
        return self.year_blocks() + ["u"] * self.unit_year


SPECS = {
    "pooled": Spec(country=False, unit_intercept=False),
    "country": Spec(unit_intercept=False),
    "country_u": Spec(),
    "country_us": Spec(epi_season=True),
    "country_uvs": Spec(epi_season=True, unit_own=True),
    "country_s_ly": Spec(epi_season=True, unit_intercept=False, last_year=True),   # EE2's terms
    "country_us_ly": Spec(epi_season=True, last_year=True),
    "endemic": Spec(epidemic=False),
    "country_y": Spec(unit_intercept=False, epi_season=True, year=True),
    "country_u_y": Spec(year=True),
    "country_us_y": Spec(epi_season=True, year=True),
    "country_uvs_y": Spec(epi_season=True, unit_own=True, year=True),
    "country_us_ly_y": Spec(epi_season=True, last_year=True, year=True),
    "endemic_y": Spec(epidemic=False, year=True),
    **{f"era5_{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end="e" in n, weather_epi="k" in n)
       for n in ("e", "k", "ek")},                                                  # endemic, epidemic, both
    **{f"{c}_{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src=f"{c}_{n}")
       for c in ("att", "attc") for n in ("trained", "random", "raw")},
    **{f"static_{n}": Spec(unit_intercept=False, epi_season=True, year=True, static=n)
       for n in ("raw", "trained", "random", "dtrained", "drandom")},
    # attention over each district's own weeks, run by a V15 trained that way (bhee.attention --district)
    **{f"{c}_{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src=f"{c}_{n}")
       for c in ("datt", "dattc") for n in ("trained", "random")},
    # Phase 4, on top of attc_raw: prior mean of the district level
    **{f"p4_{n}": Spec(epi_season=True, year=True, weather_end=True, weather_src="attc_daily", **k) for n, k in (
        ("unit", {}),                                                    # the same for all districts of a country
        ("env", {"static": "env"}),                                      # from the environment (bhee.environment)
        ("envfix", {"static": "env", "static_fixed": True}),             # the same, mapping not updated locally
        ("shuffled", {"static": "shuffled"}),                            # control: environment of another district
        ("reg", {"static": "env", "unit_intercept": False}))},           # environment as a plain covariate
    # Phase A: everything from the other countries but the season (bhee.decompose shows that its transfer hurts)
    **{f"seas_{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src="attc_daily", season=n)
       for n in ("own", "narrow")},
    # Learned priors: the same with the district description of V15, trained and untrained (bhee.attention --prior)
    **{f"p4_{n}": Spec(epi_season=True, year=True, weather_end=True, weather_src="attc_daily", static=n)
       for n in ("gtrained", *(f"grandom{i}" for i in range(5)))},
    # Follow-up Phase 1: map-fixed V15 with district attention, untrained encoders, random projections of raw ERA5
    **{n: Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src=n)
       for n in ("fatt_trained", "fattp_trained", *(f"{k}{i}" for k in ("fatt_random", "rp") for i in range(5)))},
    # Follow-up Phase 4: district effects of which only a learned share persists from year to year
    "du_unit": Spec(epi_season=True, year=True, unit_year=True, weather_end=True, weather_src="attc_daily"),
    # the district's own past level as a covariate (covariates.past), alone or with the environment where it is missing
    **{n: Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src="attc_daily", weather_src2=n)
       for n in ("hist", "hist_env", "hist_shuffled")},
    # Follow-up Phase 4: how weather slopes are shared between countries, and with which inputs (bhee.slopes)
    **{n: Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, **k) for n, k in (
        ("sl_fixed", {"weather_src": "attc_daily", "slopes": "fixed"}),
        ("sl_local", {"weather_src": "attc_daily", "slopes": "local"}),
        ("sl_climate", {"weather_src": "attc_daily", "climate": True}),
        ("few", {"weather_src": "few"}),
        ("few_fixed", {"weather_src": "few", "slopes": "fixed"}),
        ("few_split", {"weather_src": "few_split"}),
        ("noise", {"weather_src": "noise"}))},                           # control: scrambled weather
    # Is learning from other countries worth it? attc_raw fitted on the target country alone, four prior widths
    **{f"alone{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src="attc_daily", local=v)
       for n, v in (("_q", 0.25), ("_half", 0.5), ("", 1.0), ("_x3", 3.0))},
    # the same without weather: country_y fitted on the target country alone
    **{f"dry{n}": Spec(unit_intercept=False, epi_season=True, year=True, local=v)
       for n, v in (("_q", 0.25), ("_half", 0.5), ("", 1.0), ("_x3", 3.0))},
    "endemic_noise": Spec(epidemic=False, year=True, weather_end=True, weather_src="noise"),
    # Follow-up Phase 2: parts of the raw ERA5 of attc_raw (bhee.anomalies)
    **{f"dec_{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src=f"dec_{n}")
       for n in ("level", "seas", "anom", "clim", "rawold")},
    **{f"dec_clim_{n}": Spec(unit_intercept=False, epi_season=True, year=True, weather_end=True, weather_src="dec_clim",
                             weather_src2=f"dec_{n}") for n in ("anom", "anomold")},
    # Follow-up Phase 3: strict zero-shot with weather, no case input at all
    "endemic_attc_raw": Spec(epidemic=False, year=True, weather_end=True, weather_src="attc_daily"),
}

# the reference with weather keeps its name; its input is the corrected ERA5 (bhee.era5_daily)
SPECS["attc_raw"] = replace(SPECS["attc_raw"], weather_src="attc_daily")


def nb2_loglik(y, mu, log_alpha, trunc):
    """Row log-likelihood of NB2 (variance mu + alpha mu^2), zero-truncated where trunc = 1."""
    log_alpha = jnp.clip(log_alpha, -8.0, 4.0)
    a = jnp.exp(log_alpha)
    r = 1.0 / a
    mu = jnp.maximum(mu, 1e-10)
    l1 = jnp.log1p(a * mu)
    ll = gammaln(y + r) - gammaln(r) - gammaln(y + 1) - r * l1 + y * (log_alpha + jnp.log(mu) - l1)
    log_p0 = jnp.minimum(-r * l1, -1e-7)
    return ll - trunc * jnp.log(-jnp.expm1(log_p0))


def mean(p: dict, d: dict, spec: Spec):
    """mu per row. p: country parameters [C, dim] and unit effects [U]; d: design arrays."""
    c, u = d["country"], d["unit"]
    dev = lambda b: p[f"y_{b}"][d["cy"]] if b in spec.year_blocks() else 0.0
    eta = p["a"][c, 0] + dev("a") + (p["beta"][c] * d["season"]).sum(-1)
    if spec.unit_intercept:
        eta = eta + p["u"][u] + (p["uy"][d["uy"]] if spec.unit_year else 0.0)
    if spec.weather_end:
        eta = eta + (p["we"][c] * d["x"][:, :8]).sum(-1)
    if spec.weather_src2:
        eta = eta + (p["wa"][c] * d["x"][:, 8:]).sum(-1)
    if spec.static:
        eta = eta + (p["wz"][c] * d["z"][u]).sum(-1)
    mu = jnp.exp(jnp.clip(d["log_pop"] + eta, -30, 30))
    if spec.epidemic:
        k = p["k"][c, 0] + dev("k") + (p["v"][u] if spec.unit_own else 0.0)
        if spec.epi_season:
            k = k + (p["g"][c] * d["season"]).sum(-1)
        if spec.weather_epi:
            k = k + (p["wk"][c] * d["x"][:, :8]).sum(-1)
        en = jnp.exp(p["wn"][c, 0])
        el = jnp.exp(p["wl"][c, 0]) if spec.last_year else 0.0
        # a term that is unknown leaves its weight to the others; both unknown: endemic part only
        w = d["own_ok"] + en * d["nbr_ok"] + el
        recent = (d["own_ok"] * d["own"] + en * d["nbr_ok"] * d["nbr"] + el * d["ly"]) / jnp.where(w > 0, w, 1.0)
        mu = mu + jnp.exp(jnp.clip(k, -10, 3)) * recent
    return mu


def log_alpha(p: dict, d: dict, spec: Spec):
    la = p["log_alpha"][d["country"], 0]
    return la + p["y_log_alpha"][d["cy"]] if spec.year else la


def arrays(d: Design) -> dict:
    f = lambda x: jnp.asarray(x, jnp.float32)
    key = d.country * 10000 + d.week.astype("datetime64[Y]").astype(int) + 1970
    cy = np.unique(key, return_inverse=True)[1]
    return {"y": f(d.y), "trunc": f(d.trunc), "log_pop": f(d.log_pop), "own": f(d.own), "nbr": f(d.nbr),
            "ly": f(d.ly), "season": f(d.season), "country": jnp.asarray(d.country), "unit": jnp.asarray(d.unit),
            "unit_country": jnp.asarray(d.unit_country), "n_country": len(d.countries), "n_unit": len(d.units),
            "cy": jnp.asarray(cy), "n_cy": int(cy.max()) + 1 if len(cy) else 0, **unit_years(d),
            **{k: f(np.ones(len(d)) if v is None else v) for k, v in (("own_ok", d.own_ok), ("nbr_ok", d.nbr_ok))},
            **{k: f(v) for k, v in (("x", d.x), ("z", d.z)) if v is not None}}


def unit_years(d: Design) -> dict:
    """uy: index of each row's district-year; uy_unit, uy_cy: the district and the calendar-year index of each one."""
    yr = d.week.astype("datetime64[Y]").astype(int) + 1970
    key, uy = np.unique(d.unit.astype(np.int64) * 10000 + yr, return_inverse=True)
    if not len(key):
        return {"uy": jnp.zeros(0, int), "uy_unit": jnp.zeros(0, int), "uy_cy": jnp.zeros(0, int), "n_uy": 0}
    unit = key // 10000
    ck = np.asarray(d.unit_country)[unit].astype(np.int64) * 10000 + key % 10000
    cy = np.unique(d.country.astype(np.int64) * 10000 + yr)
    return {"uy": jnp.asarray(uy), "uy_unit": jnp.asarray(unit), "uy_cy": jnp.asarray(np.searchsorted(cy, ck)), "n_uy": len(key)}


def unit_year_levels(p: dict, d: dict, prior: dict, fitting: bool) -> None:
    """District effects of a single country: persistent u_i ~ N(0, tau^2) and e_ij = u_i + N(0, t^2) in year j.

    As in year_levels the data only see the e_ij, which are sampled from their marginal prior: per district with n years
    the covariance is t^2 I + tau^2 11', with symmetric root t I + (sqrt(t^2 + n tau^2) - t) / n 11'. u_i follows from
    its exact conditional. Forecast years get new deviations (draws_mu)."""
    U, n, i, tau = d["n_unit"], d["n_uy"], d["uy_unit"], p["tau"][0]
    t = (jnp.asarray(prior["ysd_u"]) if "ysd_u" in prior else
         jnp.exp(prior["ysd_log_u"][0] + prior["ysd_log_u"][1] * numpyro.sample("ysd_u_z", dist.Normal(0, 1))))
    count, total = jnp.zeros(U), jnp.zeros(U)
    if n:
        z = numpyro.sample("uy_z", dist.Normal(0, 1).expand([n]).to_event(1))
        count = jnp.zeros(U).at[i].add(1.0)
        s = jnp.zeros(U).at[i].add(z)
        e = t * z + ((jnp.sqrt(t ** 2 + count * tau ** 2) - t) / jnp.maximum(count, 1.0) * s)[i]
        total = total.at[i].add(e)
    if fitting:
        p["u"], p["uy"] = jnp.zeros(U), e
        return
    v = 1 / (1 / tau ** 2 + count / t ** 2)
    p["u"] = v * total / t ** 2 + jnp.sqrt(v) * numpyro.sample("u_new_z", dist.Normal(0, 1).expand([U]).to_event(1))
    numpyro.deterministic("ysd_u", t)


def year_levels(p: dict, b: str, n: int, prior: dict, fitting: bool) -> None:
    """Block b of a single target country with year deviations: level c ~ N(m, s^2), years e_j ~ N(c, t^2).

    The data only see the e_j. They are sampled from their marginal prior N(m, s^2 11' + t^2 I) and the level is
    drawn afterwards from its exact normal conditional given them. (Sampling c and e_j - c separately leaves a nearly
    flat ridge in short records, on which variational fits understate the uncertainty of c by about half.)"""
    m, s = prior[f"{b}_mean"][0], prior[f"{b}_sd"][0]
    # frozen spread for a target; unknown when a source country is fitted on its own (inference.fit_source_country)
    t = (jnp.asarray(prior[f"ysd_{b}"]) if f"ysd_{b}" in prior else
         jnp.exp(prior[f"ysd_log_{b}"][0] + prior[f"ysd_log_{b}"][1] * numpyro.sample(f"ysd_{b}_z", dist.Normal(0, 1))))
    e = None
    if n:
        L = jnp.linalg.cholesky(s ** 2 + (t ** 2 + 1e-8) * jnp.eye(n))
        e = m + L @ numpyro.sample(f"y_{b}_z", dist.Normal(0, 1).expand([n]).to_event(1))
    if fitting:
        p[b], p[f"y_{b}"] = jnp.zeros((1, 1)), e
        return
    v = 1 / (1 / s ** 2 + n / (t ** 2 + 1e-8))
    c = m if e is None else v * (m / s ** 2 + e.sum() / (t ** 2 + 1e-8))
    p[b] = (c + jnp.sqrt(v) * numpyro.sample(f"{b}_z", dist.Normal(0, 1))).reshape(1, 1)
    numpyro.deterministic(f"ysd_{b}", t)


def bhee(d: dict, spec: Spec, prior: dict | None = None, centred: bool = True):
    """prior=None: joint model of the source countries. Otherwise `prior` maps "<block>_mean", "<block>_sd",
    "tau_log_mean", "tau_log_sd", "omega" to frozen values from the sources, and only the target country's
    parameters and unit effects are free."""
    C, U = d["n_country"], d["n_unit"]
    fitting = d["y"].shape[0] > 0
    p = {}
    for b in spec.blocks():
        dim, m0, s0, hs = BLOCKS[b]
        if prior is not None and b in spec.year_blocks():
            year_levels(p, b, d["n_cy"], prior, fitting)
            continue
        if prior is not None:
            z = numpyro.sample(f"{b}_z", dist.Normal(0, 1).expand([C, dim]).to_event(2))
            p[b] = prior[f"{b}_mean"] + prior[f"{b}_sd"] * z
            continue
        g = numpyro.sample(f"{b}_mean", dist.Normal(m0, s0).expand([dim]).to_event(1))
        if spec.country:
            sd = numpyro.sample(f"{b}_sd", dist.HalfNormal(hs).expand([dim]).to_event(1))
            if centred:
                p[b] = numpyro.sample(f"{b}_c", dist.Normal(g, sd).expand([C, dim]).to_event(2))
            else:
                p[b] = g + sd * numpyro.sample(f"{b}_z", dist.Normal(0, 1).expand([C, dim]).to_event(2))
        else:
            p[b] = jnp.broadcast_to(g, (C, dim))
    if spec.unit_intercept:
        if prior is None:
            m = numpyro.sample("tau_log_mean", dist.Normal(0.0, 0.7))
            s = numpyro.sample("tau_log_sd", dist.HalfNormal(0.5))
        else:
            m, s = prior["tau_log_mean"], prior["tau_log_sd"]
        tz = numpyro.sample("tau_z", dist.Normal(0, 1).expand([C]).to_event(1))
        p["tau"] = numpyro.deterministic("tau", jnp.exp(m + s * tz))
        if spec.unit_year:
            if prior is None or C != 1:
                raise NotImplementedError("district-year effects need one country at a time (two_stage)")
            unit_year_levels(p, d, prior, fitting)
        elif prior is None and centred:
            uc = d["unit_country"]
            p["u"] = numpyro.sample("u_c", dist.Normal(p["a"][uc, 0], p["tau"][uc]).to_event(1)) - p["a"][uc, 0]
        else:
            p["u"] = p["tau"][d["unit_country"]] * numpyro.sample("u_z", dist.Normal(0, 1).expand([U]).to_event(1))
    if spec.unit_own:
        om = numpyro.sample("omega", dist.HalfNormal(0.3)) if prior is None else prior["omega"]
        p["v"] = om * numpyro.sample("v_z", dist.Normal(0, 1).expand([U]).to_event(1))
    for b in spec.year_blocks():
        if prior is not None:
            break
        s = numpyro.sample(f"ysd_{b}", dist.HalfNormal(YEAR[b]))
        if fitting:
            p[f"y_{b}"] = (numpyro.sample(f"y_{b}_c", dist.Normal(0, s).expand([d["n_cy"]]).to_event(1)) if centred else
                           s * numpyro.sample(f"y_{b}_z", dist.Normal(0, 1).expand([d["n_cy"]]).to_event(1)))
    for k, v in p.items():
        if k != "tau":
            numpyro.deterministic(k, v)
    if fitting:
        mu = mean(p, d, spec)
        numpyro.factor("ll", nb2_loglik(d["y"], mu, log_alpha(p, d, spec), d["trunc"]).sum())


def draws_mu(samples: dict, d: dict, spec: Spec, batch: int = 50, seed: int = 0):
    """(mu, log_alpha) per posterior draw and row: arrays [S, n]. Rows are forecasts for years outside the fit, so
    year deviations are drawn anew from their spread."""
    keys = [k for k in (*spec.blocks(), "u", "v") if k in samples]
    for b, r in zip(spec.year_blocks(), jax.random.split(jax.random.PRNGKey(seed), 3)):
        s = jnp.asarray(samples[f"ysd_{b}"]).reshape(-1, 1)
        samples = {**samples, f"y_{b}": s * jax.random.normal(r, (s.shape[0], d["n_cy"]))}
        keys.append(f"y_{b}")
    if spec.unit_year:
        s = jnp.asarray(samples["ysd_u"]).reshape(-1, 1)
        samples = {**samples, "uy": s * jax.random.normal(jax.random.PRNGKey(seed + 5), (s.shape[0], d["n_uy"]))}
        keys.append("uy")
    fn = jax.jit(jax.vmap(lambda p: (mean(p, d, spec), log_alpha(p, d, spec))))
    s = samples["a"].shape[0]
    out = [fn({k: samples[k][i:i + batch] for k in keys}) for i in range(0, s, batch)]
    return jnp.concatenate([o[0] for o in out]), jnp.concatenate([o[1] for o in out])
