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
        units = lambda site: site.get("name") in ("u_z", "v_z", "u_c")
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
        post = shift_level(post, a, spec, prior, jax.random.PRNGKey(seed + 11))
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
    return out | {f"ysd_log_{b}": (float(np.log(0.67 * YEAR[b])), 0.8) for b in spec.year_blocks()}


def _vector(post: dict, spec: Spec) -> np.ndarray:
    """Country parameters per draw [S, D]: blocks, log tau, log year spreads."""
    n = len(post["a"])
    cols = [np.asarray(post[b]).reshape(n, -1) for b in spec.blocks()]
    cols += [np.log(np.asarray(post["tau"]).reshape(n, -1))] if spec.unit_intercept else []
    cols += [np.log(np.asarray(post[f"ysd_{b}"]).reshape(n, 1)) for b in spec.year_blocks()]
    return np.hstack(cols)


def _prior_vector(spec: Spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and sd of the weak prior, and the half-normal scale of the spread between countries, per dimension."""
    p = wide_prior(spec)
    m = np.concatenate([np.asarray(p[f"{b}_mean"]) for b in spec.blocks()])
    s = np.concatenate([np.asarray(p[f"{b}_sd"]) for b in spec.blocks()])
    hs = np.concatenate([np.full(BLOCKS[b][0], BLOCKS[b][3]) for b in spec.blocks()])
    extra = [(0.0, 0.86, 0.5)] * spec.unit_intercept + [(*p[f"ysd_log_{b}"], 0.5) for b in spec.year_blocks()]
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


def pool_countries(stage1: list[dict], spec: Spec, seed: int = 0, warmup: int = 500, draws: int = 500
                   ) -> tuple[dict, dict]:
    """Second stage: theta_c ~ N(g, sd^2) per dimension over the source countries, by NUTS. Returns the transfer prior
    for a new country and the draws of g and sd."""
    import numpyro
    import numpyro.distributions as dist
    m0, s0, hs = _prior_vector(spec)
    L, b = (jnp.asarray(np.stack([s[k] for s in stage1])) for k in ("precision", "linear"))
    s_g = np.sqrt(np.maximum(s0 ** 2 - hs ** 2, 0.25 * s0 ** 2))

    def model():
        g = numpyro.sample("g", dist.Normal(m0, s_g).to_event(1))
        sd = numpyro.sample("sd", dist.HalfNormal(hs).to_event(1))
        # country values integrated out: theta_c = g + sd z, Gaussian likelihood exp(b' theta - theta' L theta / 2)
        A = jnp.eye(len(m0)) + sd[:, None] * L * sd
        v = sd * (b - L @ g)
        w = jnp.linalg.solve(A, v[..., None])[..., 0]
        ll = b @ g - 0.5 * jnp.einsum("d,cde,e->c", g, L, g) + 0.5 * (v * w).sum(1) - 0.5 * jnp.linalg.slogdet(A)[1]
        numpyro.factor("ll", ll.sum())

    k = MCMC(NUTS(model, target_accept_prob=0.95), num_warmup=warmup, num_samples=draws, num_chains=2,
             chain_method="vectorized", progress_bar=False)
    k.run(jax.random.PRNGKey(seed))
    p = k.get_samples()
    g, sd = np.asarray(p["g"]), np.asarray(p["sd"])
    mean, total = g.mean(0), np.sqrt(g.var(0) + (sd ** 2).mean(0))
    out, i = {}, 0
    for bl in spec.blocks():
        n = BLOCKS[bl][0]
        out[f"{bl}_mean"], out[f"{bl}_sd"] = jnp.asarray(mean[i:i + n]), jnp.asarray(total[i:i + n])
        i += n
    if spec.unit_intercept:
        out["tau_log_mean"], out["tau_log_sd"] = float(mean[i]), float(total[i])
        i += 1
    for bl in spec.year_blocks():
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
    stale = [b for b in spec.year_blocks()] if prior is not None else []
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
    for b in spec.year_blocks():
        out[f"ysd_{b}"] = float(np.sqrt(np.mean(np.asarray(post[f"ysd_{b}"]) ** 2)))
    if spec.unit_own:
        out["omega"] = float(np.mean(np.asarray(post["omega"])))
    return out


def sample_prior(d: Design, spec: Spec, prior: dict, n_draws: int = 300, seed: int = 0) -> dict:
    """Draws for a target with no local labels: the transfer prior itself."""
    a = arrays(d)
    a = {**a, "y": a["y"][:0], "n_cy": 0}
    return Predictive(bhee, num_samples=n_draws)(jax.random.PRNGKey(seed), a, spec, prior)
