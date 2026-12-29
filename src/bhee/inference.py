"""Fits: variational (SVI) for the experiments, NUTS to check them on small data, and transfer of global parameters."""
from __future__ import annotations

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO, init_to_median, init_to_value
from numpyro import handlers
from numpyro.infer.autoguide import AutoGuideList, AutoMultivariateNormal, AutoNormal

from bhee.data import Design
from bhee.model import BLOCKS, YEAR, Spec, arrays, bhee


def fit_svi(d: Design, spec: Spec, prior: dict | None = None, steps: int = 4000, lr: float = 0.02,
            n_draws: int = 300, seed: int = 0) -> tuple[dict, dict]:
    """Full-batch SVI with a decaying step size. Returns (posterior draws, info).

    Joint source model: factorised normal guide, centred. Target country (prior given): full covariance among the country
    parameters (endemic and epidemic levels trade off in short records); district effects factorised, followed by
    an exact draw of the split between a_c and the mean of u_i (shift_level)."""
    a = arrays(d)
    init = init_to_median(num_samples=10)
    t = time.time()
    if prior is None:
        # A factorised guide recovers the spread between countries only in the centred form, and that form converges only
        # from a good start: fit the non-centred form first, then restart from its medians.
        warm = AutoNormal(partial(bhee, centred=False), init_loc_fn=init, init_scale=0.03)
        opt = optax.chain(optax.clip_by_global_norm(1e4), optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.02)))
        w = SVI(partial(bhee, centred=False), warm, opt, Trace_ELBO()).run(jax.random.PRNGKey(seed + 7), steps, a, spec,
                                                                          progress_bar=False, stable_update=True)
        guide = AutoNormal(bhee, init_loc_fn=init_to_value(values=centred_values(warm.median(w.params), a, spec)),
                           init_scale=0.03)
        lr = lr / 4
    else:
        units = lambda site: site.get("name") in ("u_z", "v_z", "u_c", "uy_z")
        guide = AutoGuideList(bhee)
        guide.append(AutoMultivariateNormal(
            handlers.block(bhee, hide_fn=lambda s: units(s) or s["type"] == "deterministic"),
            init_loc_fn=init, init_scale=0.03))
        if spec.unit_intercept or spec.unit_own:
            guide.append(AutoNormal(
                handlers.block(bhee, hide_fn=lambda s: s["type"] in ("sample", "deterministic") and not units(s)),
                init_loc_fn=init, init_scale=0.03))
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.02)
    svi = SVI(bhee, guide, optax.chain(optax.clip_by_global_norm(1e4), optax.adam(sched)), Trace_ELBO(num_particles=1))
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    res = svi.run(k1, steps, a, spec, prior, progress_bar=False, stable_update=True)
    loss = np.asarray(res.losses)
    tail = max(steps // 10, 1)
    info = {"seconds": time.time() - t, "loss": float(np.nanmean(loss[-tail:])),
            # relative change of the mean loss over the last two tenths: convergence check
            "loss_change": float((np.nanmean(loss[-2 * tail:-tail]) - np.nanmean(loss[-tail:]))
                                 / max(abs(np.nanmean(loss[-tail:])), 1.0))}
    post = guide.sample_posterior(k2, res.params, a, spec, prior, sample_shape=(n_draws,))
    if prior is not None:
        post = (shift_years if spec.unit_year else shift_level)(post, a, spec, prior, jax.random.PRNGKey(seed + 11))
        for i in range(20 if spec.static and spec.unit_intercept else 0):       # Gibbs sweeps over the two directions
            post = shift_static(post, a, spec, prior, jax.random.PRNGKey(1000 * seed + 100 + 2 * i))
            post = shift_level(post, a, spec, prior, jax.random.PRNGKey(1000 * seed + 101 + 2 * i))
    return with_levels(post, a, spec, prior, k2), info


def wide_prior(spec: Spec) -> dict:
    """Weak prior for one country fitted alone: the marginal prior of a country parameter in the joint model."""
    out = {}
    for b in spec.blocks():
        dim, m0, s0, hs = BLOCKS[b]
        out[f"{b}_mean"], out[f"{b}_sd"] = jnp.full(dim, m0), jnp.full(dim, float(np.hypot(s0, hs)))
    out |= {"tau_log_mean": 0.0, "tau_log_sd": 0.86}
    return out | {f"ysd_log_{b}": (float(np.log(0.67 * YEAR[b])), 0.8) for b in spec.spreads()}


def alone_prior(spec: Spec) -> dict:
    """wide_prior with the sds of the country parameters times spec.local. The spread between years is estimated from the
    country's own years under the same generic prior for every width."""
    return {k: v * spec.local if k.endswith("_sd") and k[:-3] in spec.blocks() else v for k, v in wide_prior(spec).items()}


def season_prior(spec: Spec, width: float = 0.25) -> dict:
    """Prior of the target's seasonal harmonics for Spec.season: sds of the generic prior times width (alone_q's), around
    zero (own) or, if the means are left out, around the mean of the source countries (narrow)."""
    p = wide_prior(spec)
    out = {f"{b}_sd": p[f"{b}_sd"] * width for b in ("beta", "g")}
    return out | ({f"{b}_mean": p[f"{b}_mean"] for b in ("beta", "g")} if spec.season == "own" else {})


def _vector(post: dict, spec: Spec) -> np.ndarray:
    """Country parameters per draw [S, D]: blocks, log tau, log year spreads."""
    n = len(post["a"])
    cols = [np.asarray(post[b]).reshape(n, -1) for b in spec.blocks()]
    cols += [np.log(np.asarray(post["tau"]).reshape(n, -1))] if spec.unit_intercept else []
    cols += [np.log(np.asarray(post[f"ysd_{b}"]).reshape(n, 1)) for b in spec.spreads()]
    return np.hstack(cols)


def _prior_vector(spec: Spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and sd of the weak prior, and the half-normal scale of the spread between countries, per dimension."""
    p = wide_prior(spec)
    m = np.concatenate([np.asarray(p[f"{b}_mean"]) for b in spec.blocks()])
    s = np.concatenate([np.asarray(p[f"{b}_sd"]) for b in spec.blocks()])
    hs = np.concatenate([np.full(BLOCKS[b][0], BLOCKS[b][3]) for b in spec.blocks()])
    extra = [(0.0, 0.86, 0.5)] * spec.unit_intercept + [(*p[f"ysd_log_{b}"], 0.5) for b in spec.spreads()]
    if extra:
        e = np.array(extra)
        m, s, hs = np.r_[m, e[:, 0]], np.r_[s, e[:, 1]], np.r_[hs, e[:, 2]]
    return m, s, hs


def fit_source_country(d: Design, spec: Spec, steps: int = 2500, seed: int = 0, draws: int = 1000
                       ) -> tuple[dict, dict]:
    """First stage: one source country under the weak prior. Returns the Gaussian summary of its likelihood."""
    post, info = fit_svi(d, spec, wide_prior(spec), steps=steps, n_draws=draws, seed=seed)
    x = _vector(post, spec)
    m0, s0, _ = _prior_vector(spec)
    S = np.cov(x.T) + 1e-8 * np.eye(x.shape[1])
    P = np.linalg.inv(S)
    L = P - np.diag(1 / s0 ** 2)                                  # posterior precision minus prior precision
    w, V = np.linalg.eigh((L + L.T) / 2)
    L = V @ np.diag(np.clip(w, 0, None)) @ V.T
    return {"mean": x.mean(0), "sd": x.std(0), "precision": L, "linear": P @ x.mean(0) - m0 / s0 ** 2}, info


def pool_countries(stage1: list[dict], spec: Spec, seed: int = 0, warmup: int = 500, draws: int = 500,
                   climate: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[dict, dict]:
    """Second stage: theta_c ~ N(g, sd^2) per dimension over the source countries, by NUTS. Returns the transfer prior
    for a new country and the draws of g and sd.
    climate = (features of the sources [C, F], of the target [F]): the mean of the intercept a_c is g_a + B' x_c."""
    import numpyro
    import numpyro.distributions as dist
    m0, s0, hs = _prior_vector(spec)
    L, b = (jnp.asarray(np.stack([s[k] for s in stage1])) for k in ("precision", "linear"))
    s_g = np.sqrt(np.maximum(s0 ** 2 - hs ** 2, 0.25 * s0 ** 2))

    def model():
        g = numpyro.sample("g", dist.Normal(m0, s_g).to_event(1))
        sd = numpyro.sample("sd", dist.HalfNormal(hs).to_event(1))
        gc = jnp.broadcast_to(g, b.shape)
        if climate is not None:
            B = numpyro.sample("B", dist.Normal(0, 0.5).expand([climate[0].shape[1]]).to_event(1))
            gc = gc.at[:, 0].add(jnp.asarray(climate[0]) @ B)            # block "a" comes first
        # country values integrated out: theta_c = g + sd z, Gaussian likelihood exp(b' theta - theta' L theta / 2)
        A = jnp.eye(len(m0)) + sd[:, None] * L * sd
        v = sd * (b - jnp.einsum("cde,ce->cd", L, gc))
        w = jnp.linalg.solve(A, v[..., None])[..., 0]
        ll = (b * gc).sum(1) - 0.5 * jnp.einsum("cd,cde,ce->c", gc, L, gc) + 0.5 * (v * w).sum(1) - 0.5 * jnp.linalg.slogdet(A)[1]
        numpyro.factor("ll", ll.sum())

    k = MCMC(NUTS(model, target_accept_prob=0.95), num_warmup=warmup, num_samples=draws, num_chains=2,
             chain_method="vectorized", progress_bar=False)
    k.run(jax.random.PRNGKey(seed))
    p = k.get_samples()
    g, sd = np.asarray(p["g"]), np.asarray(p["sd"])
    if climate is not None:
        g = np.concatenate([g[:, :1] + (np.asarray(p["B"]) @ climate[1])[:, None], g[:, 1:]], axis=1)
    mean, total = g.mean(0), np.sqrt(g.var(0) + (sd ** 2).mean(0))
    out, i = {}, 0
    for bl in spec.blocks():
        n = BLOCKS[bl][0]
        out[f"{bl}_mean"], out[f"{bl}_sd"] = jnp.asarray(mean[i:i + n]), jnp.asarray(total[i:i + n])
        i += n
    if spec.unit_intercept:
        out["tau_log_mean"], out["tau_log_sd"] = float(mean[i]), float(total[i])
        i += 1
    for bl in spec.spreads():
        out[f"ysd_{bl}"] = float(np.exp(mean[i] + total[i] ** 2))       # root mean square of a log-normal spread
        i += 1
    from numpyro.diagnostics import summary
    rhat = max(float(np.nanmax(v["r_hat"])) for v in summary(k.get_samples(group_by_chain=True)).values())
    return out, {"g": g, "sd": sd, "divergences": int(k.get_extra_fields()["diverging"].sum()), "max_rhat": rhat}


def shift_level(post: dict, a: dict, spec: Spec, prior: dict, key) -> dict:
    """Exact conditional draw of the one direction the likelihood cannot see: all year levels up by delta, all district
    effects down by delta. The factorised guide treats the two as independent and understates it."""
    if not (spec.unit_intercept and "a" in spec.year_blocks()) or a["n_cy"] == 0:
        return post
    n, U = a["n_cy"], a["n_unit"]
    s = prior["a_sd"][0]
    t = (jnp.exp(prior["ysd_log_a"][0] + prior["ysd_log_a"][1] * post["ysd_a_z"]) if "ysd_a_z" in post
         else jnp.full(len(post["u_z"]), prior["ysd_a"]))
    tau = jnp.exp(prior["tau_log_mean"] + prior["tau_log_sd"] * post["tau_z"][:, 0])

    def one(z, uz, t, tau, r):
        L = jnp.linalg.cholesky(s ** 2 + (t ** 2 + 1e-8) * jnp.eye(n))
        w = jax.scipy.linalg.solve_triangular(L, jnp.ones(n), lower=True)          # L^-1 1; z = L^-1 (e - m)
        prec = U / tau ** 2 + w @ w
        delta = (uz.sum() / tau - w @ z) / prec + r / jnp.sqrt(prec)
        return z + w * delta, uz - delta / tau

    z, uz = jax.vmap(one)(post["y_a_z"], post["u_z"], t, tau, jax.random.normal(key, (len(tau),)))
    return {**post, "y_a_z": z, "u_z": uz}


def _grid_draw(logp, key, lo: float = -5.0, hi: float = 5.0, n: int = 401):
    """Draw of a standardised scalar from its unnormalised log density on a grid (linear interpolation of the cdf)."""
    g = jnp.linspace(lo, hi, n)
    w = jax.nn.softmax(jax.vmap(logp)(g) - 0.5 * g ** 2)
    return jnp.interp(jax.random.uniform(key), jnp.cumsum(w) - 0.5 * w, g)


def shift_years(post: dict, a: dict, spec: Spec, prior: dict, key, sweeps: int = 30) -> dict:
    """Exact Gibbs sweeps for district-year effects. The likelihood sees only the sums x_ij = L_j + e_ij (L: the country's
    year levels, e: district effect in year j). Given the x_ij of a variational draw, the levels, the persistent spread
    tau, the yearly spread t and the spread of the L_j have closed-form conditionals. The factorised guide alone puts tau
    much too low and is ten times too certain of it (tests)."""
    n, U, i, j = a["n_cy"], a["n_unit"], a["uy_unit"], a["uy_cy"]
    if n == 0 or "a" not in spec.year_blocks():
        return post
    m, s, S = prior["a_mean"][0], prior["a_sd"][0], len(post["uy_z"])
    free = {b: f"ysd_{b}_z" in post for b in ("a", "u")}
    spread = lambda b, z: jnp.exp(prior[f"ysd_log_{b}"][0] + prior[f"ysd_log_{b}"][1] * z) if free[b] else prior[f"ysd_{b}"]
    tau_of = lambda z: jnp.exp(prior["tau_log_mean"] + prior["tau_log_sd"] * z)
    A = jnp.zeros((U, n)).at[i, j].set(1.0)                               # which years a district has
    c = A.sum(1)
    per_unit = lambda x: jnp.zeros(U).at[i].add(x)
    root_of = lambda ta: jnp.linalg.cholesky(s ** 2 + (ta ** 2 + 1e-8) * jnp.eye(n))
    used = c > 0

    def one(z, uz, ta_z, tu_z, tau_z, key):
        ta, tu, tau = spread("a", ta_z), spread("u", tu_z), tau_of(tau_z)
        g = (jnp.sqrt(tu ** 2 + c * tau ** 2) - tu) / jnp.maximum(c, 1.0)
        x = m + (root_of(ta) @ z)[j] + tu * uz + (g * per_unit(uz))[i]

        def sweep(state, key):
            ta_z, tu_z, tau_z = state
            k = jax.random.split(key, 4)
            ta, tu, tau = spread("a", ta_z), spread("u", tu_z), tau_of(tau_z)
            q = tau ** 2 / (tu ** 2 + c * tau ** 2)                       # precision of e_i: (I - q 11') / tu^2
            K = jax.scipy.linalg.cho_solve((root_of(ta), True), jnp.eye(n))
            P = jnp.linalg.cholesky(K + (jnp.diag(A.sum(0)) - A.T @ (q[:, None] * A)) / tu ** 2)
            rhs = K @ jnp.full(n, m) + jnp.zeros(n).at[j].add(x - (q * per_unit(x))[i]) / tu ** 2
            L = jax.scipy.linalg.cho_solve((P, True), rhs) + jax.scipy.linalg.solve_triangular(
                P.T, jax.random.normal(k[0], (n,)), lower=False)
            e = x - L[j]
            mean = per_unit(e) / jnp.maximum(c, 1.0)
            within = ((e - mean[i]) ** 2).sum()

            def ll(tau, tu):
                v = tu ** 2 + c * tau ** 2
                return -0.5 * (jnp.where(used, (c - 1) * jnp.log(tu ** 2) + jnp.log(v) + c * mean ** 2 / v, 0).sum() + within / tu ** 2)

            tau_z = _grid_draw(lambda h: ll(tau_of(h), tu), k[1])
            if free["u"]:
                tu_z = _grid_draw(lambda h: ll(tau_of(tau_z), spread("u", h)), k[2])
            if free["a"]:
                dev, avg = ((L - L.mean()) ** 2).sum(), L.mean() - m
                f = lambda t: -0.5 * ((n - 1) * jnp.log(t ** 2) + jnp.log(t ** 2 + n * s ** 2) + dev / t ** 2
                                      + n * avg ** 2 / (t ** 2 + n * s ** 2))
                ta_z = _grid_draw(lambda h: f(spread("a", h)), k[3])
            return (ta_z, tu_z, tau_z), L

        (ta_z, tu_z, tau_z), L = jax.lax.scan(sweep, (ta_z, tu_z, tau_z), jax.random.split(key, sweeps))
        ta, tu, tau, L = spread("a", ta_z), spread("u", tu_z), tau_of(tau_z), L[-1]
        e = x - L[j]
        r = jnp.sqrt(tu ** 2 + c * tau ** 2)
        # inverse of the symmetric root t I + g 11': (I - g / r 11') / t
        uz = (e - ((r - tu) / jnp.maximum(c, 1.0) / r * per_unit(e))[i]) / tu
        return jax.scipy.linalg.solve_triangular(root_of(ta), L - m, lower=True), uz, ta_z, tu_z, tau_z

    zero = jnp.zeros(S)
    z, uz, ta_z, tu_z, tau_z = jax.lax.map(lambda v: one(*v), (
        post["y_a_z"], post["uy_z"], post.get("ysd_a_z", zero), post.get("ysd_u_z", zero), post["tau_z"][:, 0],
        jax.random.split(key, S)), batch_size=50)
    out = {**post, "y_a_z": z, "uy_z": uz, "tau_z": tau_z[:, None]}
    return out | ({"ysd_a_z": ta_z} if free["a"] else {}) | ({"ysd_u_z": tu_z} if free["u"] else {})


def shift_static(post: dict, a: dict, spec: Spec, prior: dict, key) -> dict:
    """Exact conditional draw of the environment slopes given the district levels t_i = wz' z_i + tau u_i, which are all
    that the likelihood sees. As in shift_level, the factorised guide understates this direction."""
    if not (spec.unit_intercept and spec.static):
        return post
    m, s, Z = prior["wz_mean"], prior["wz_sd"], a["z"]
    tau = jnp.exp(prior["tau_log_mean"] + prior["tau_log_sd"] * post["tau_z"][:, 0])

    def one(wz_z, uz, tau, r):
        t = Z @ (m + s * wz_z) + tau * uz
        L = jnp.linalg.cholesky(jnp.diag(1 / s ** 2) + Z.T @ Z / tau ** 2)
        mean = jax.scipy.linalg.cho_solve((L, True), m / s ** 2 + Z.T @ t / tau ** 2)
        w = mean + jax.scipy.linalg.solve_triangular(L.T, r, lower=False)
        return (w - m) / s, (t - Z @ w) / tau

    wz, uz = jax.vmap(one)(post["wz_z"][:, 0], post["u_z"], tau, jax.random.normal(key, (len(tau), Z.shape[1])))
    return {**post, "wz_z": wz[:, None], "u_z": uz}


def centred_values(m: dict, a: dict, spec: Spec) -> dict:
    """Medians of the non-centred joint fit, expressed as sites of the centred form."""
    out = {k: v for k, v in m.items() if not k.endswith("_z") or k in ("tau_z", "v_z")}
    if spec.country:
        for b in spec.blocks():
            out[f"{b}_c"] = m[f"{b}_mean"] + m[f"{b}_sd"] * m[f"{b}_z"]
            # spreads restart from the prior median: the first fit can end at a spurious spread of 0
            out[f"{b}_sd"] = jnp.maximum(m[f"{b}_sd"], 0.67 * BLOCKS[b][3])
    level = out["a_c"] if spec.country else jnp.broadcast_to(m["a_mean"], (a["n_country"], 1))
    if spec.unit_intercept:
        tau, uc = jnp.exp(m["tau_log_mean"] + m["tau_log_sd"] * m["tau_z"]), a["unit_country"]
        out["u_c"] = level[uc, 0] + tau[uc] * m["u_z"]
    for b in spec.year_blocks():
        out[f"y_{b}_c"] = m[f"ysd_{b}"] * m[f"y_{b}_z"]
    return out


def with_levels(post: dict, a: dict, spec: Spec, prior: dict | None, key) -> dict:
    """Adds the parameters on their natural scale (and, with year deviations, draws the country levels)."""
    # sites of the fit that the likelihood-free pass replaces (levels set to 0 while years are fitted)
    stale = spec.spreads() if prior is not None else []
    base = {k: v for k, v in post.items() if k not in stale}
    det = Predictive(bhee, base)(key, {**a, "y": a["y"][:0]}, spec, prior)
    return {**base, **{k: v for k, v in det.items() if k not in base}}


def fit_nuts(d: Design, spec: Spec, prior: dict | None = None, warmup: int = 500, draws: int = 500,
             chains: int = 2, seed: int = 0, start: dict | None = None) -> tuple[dict, dict]:
    """start: posterior draws of fit_svi on the same data; the chains begin at their medians."""
    from numpyro.diagnostics import summary
    a = arrays(d)
    t = time.time()
    init = init_to_median if start is None else init_to_value(
        values={k: jnp.median(jnp.asarray(v), 0) for k, v in start.items()})
    m = MCMC(NUTS(bhee, init_strategy=init, target_accept_prob=0.85), num_warmup=warmup, num_samples=draws,
             num_chains=chains, chain_method="vectorized", progress_bar=False)
    m.run(jax.random.PRNGKey(seed), a, spec, prior)
    g = m.get_samples(group_by_chain=True)
    s = summary({k: v for k, v in g.items() if k.endswith(("_z", "_c", "_mean", "_sd")) or k == "omega"})
    info = {"seconds": time.time() - t, "divergences": int(m.get_extra_fields()["diverging"].sum()),
            "max_rhat": float(max(np.nanmax(v["r_hat"]) for v in s.values())),
            "min_ess": float(min(np.nanmin(v["n_eff"]) for v in s.values()))}
    return with_levels(m.get_samples(), a, spec, prior, jax.random.PRNGKey(seed + 1)), info


def transfer_prior(post: dict, spec: Spec) -> dict:
    """Prior for an unseen country from the source posterior: a new country's parameter is
    N(global mean, spread^2) with the uncertainty of the global mean added to the variance."""
    out = {}
    for b in spec.blocks():
        g = np.asarray(post[f"{b}_mean"])
        sd2 = np.mean(np.asarray(post[f"{b}_sd"]) ** 2, 0) if f"{b}_sd" in post else 0.0
        out[f"{b}_mean"] = jnp.asarray(g.mean(0))
        out[f"{b}_sd"] = jnp.asarray(np.sqrt(g.var(0) + sd2))
    if spec.unit_intercept:
        m = np.asarray(post["tau_log_mean"])
        out["tau_log_mean"] = float(m.mean())
        out["tau_log_sd"] = float(np.sqrt(m.var() + np.mean(np.asarray(post["tau_log_sd"]) ** 2)))
    for b in spec.spreads():
        out[f"ysd_{b}"] = float(np.sqrt(np.mean(np.asarray(post[f"ysd_{b}"]) ** 2)))
    if spec.unit_own:
        out["omega"] = float(np.mean(np.asarray(post["omega"])))
    return out


def sample_prior(d: Design, spec: Spec, prior: dict, n_draws: int = 300, seed: int = 0) -> dict:
    """Draws for a target with no local labels: the transfer prior itself."""
    a = arrays(d)
    a = {**a, "y": a["y"][:0], "n_cy": 0, "n_uy": 0}
    return Predictive(bhee, num_samples=n_draws)(jax.random.PRNGKey(seed), a, spec, prior)
