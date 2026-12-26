"""Fits: variational (SVI) for the experiments, NUTS to check them on small data, and transfer of global parameters."""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO, init_to_median
from numpyro import handlers
from numpyro.infer.autoguide import AutoGuideList, AutoMultivariateNormal, AutoNormal

from bhee.data import Design
from bhee.model import Spec, arrays, bhee


def fit_svi(d: Design, spec: Spec, prior: dict | None = None, steps: int = 4000, lr: float = 0.02,
            n_draws: int = 300, seed: int = 0) -> tuple[dict, dict]:
    """Full-batch SVI with a decaying step size. Returns (posterior draws, info).

    Joint source model: factorised normal guide. Target country (prior given): full covariance among the country
    parameters (endemic and epidemic levels trade off in short records); district effects factorised, so the split
    between a_c and the mean of u_i is less certain than reported, but not their sum, which is what forecasts use."""
    a = arrays(d)
    init = init_to_median(num_samples=10)
    if prior is None:
        guide = AutoNormal(bhee, init_loc_fn=init, init_scale=0.03)
    else:
        units = lambda site: site.get("name") in ("u_z", "v_z")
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
    t = time.time()
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    res = svi.run(k1, steps, a, spec, prior, progress_bar=False, stable_update=True)
    loss = np.asarray(res.losses)
    tail = max(steps // 10, 1)
    info = {"seconds": time.time() - t, "loss": float(np.nanmean(loss[-tail:])),
            # relative change of the mean loss over the last two tenths: convergence check
            "loss_change": float((np.nanmean(loss[-2 * tail:-tail]) - np.nanmean(loss[-tail:]))
                                 / max(abs(np.nanmean(loss[-tail:])), 1.0))}
    post = guide.sample_posterior(k2, res.params, a, spec, prior, sample_shape=(n_draws,))
    return with_levels(post, a, spec, prior, k2), info


def with_levels(post: dict, a: dict, spec: Spec, prior: dict | None, key) -> dict:
    """Adds the parameters on their natural scale (and, with year deviations, draws the country levels)."""
    # sites of the fit that the likelihood-free pass replaces (levels set to 0 while years are fitted)
    stale = [b for b in spec.year_blocks()] if prior is not None else []
    base = {k: v for k, v in post.items() if k not in stale}
    det = Predictive(bhee, base)(key, {**a, "y": a["y"][:0]}, spec, prior)
    return {**base, **{k: v for k, v in det.items() if k not in base}}


def fit_nuts(d: Design, spec: Spec, prior: dict | None = None, warmup: int = 500, draws: int = 500,
             chains: int = 2, seed: int = 0) -> tuple[dict, dict]:
    from numpyro.diagnostics import summary
    a = arrays(d)
    t = time.time()
    m = MCMC(NUTS(bhee, init_strategy=init_to_median, target_accept_prob=0.9), num_warmup=warmup, num_samples=draws,
             num_chains=chains, chain_method="vectorized", progress_bar=False)
    m.run(jax.random.PRNGKey(seed), a, spec, prior)
    g = m.get_samples(group_by_chain=True)
    s = summary({k: v for k, v in g.items() if k.endswith(("_z", "_mean", "_sd")) or k == "omega"})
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
