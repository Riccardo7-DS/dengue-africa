"""Input-level permutation importance, scored with the training loss itself.

Used by training.py --test_only --permutation_importance. Unlike scripts/permutation_importance.py
(feature-level, written for job 136534/157518 and the old data pipeline), this module takes the
datasets, model and compute_loss_fn exactly as main() builds them, so the population exposure
(--gpw_path pop_map), zero truncation, records-only countries, the partial-district correction and
the 5 static channels are all handled as in training and test scoring.

Method: a fixed random pool of samples from the chosen split is held in CPU memory. For each
branch and each of `n_perm` permutations, that branch's input tensor is reassigned across the
whole pool (sample i receives sample perm[i]'s input; every other input, the labels, the zone map
and pop_map stay with sample i) and the pool is re-scored with compute_loss_fn in eval mode.
Importance = permuted metric - baseline metric (mean and std over permutations).

Branches: high (VIIRS), med (ERA5), static (all static channels), static:<k> (one static channel),
lc (land cover), sm, suit, popch (2026-12-13: with --use_gpw_static, the population INPUT channel;
pop_map is shuffled for the input only, the likelihood's exposure term keeps each sample's own
pop_map). Not permutable here: the zone-identity embedding, because x_cond is also the zone map the
loss aggregates over; pop_map as exposure, because it is part of the likelihood, not a model input.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

METRICS = ("poisson_loss", "rmsle", "mae", "rmse", "log_ratio", "bias")
INPUT_KEYS = ("x_high", "x_med", "x_static", "x_suit", "x_cond", "x_sm", "x_lc", "pop_map",
              "x_static_1km", "y")
BRANCH_KEY = {"high": "x_high", "med": "x_med", "static": "x_static", "lc": "x_lc", "sm": "x_sm",
              "suit": "x_suit", "popch": "pop_map"}
INPUT_ONLY = {"popch"}      # permuted as model input only (see module docstring)


def _unpack(batch: list[torch.Tensor], cfg: dict) -> dict:
    """Same item layout as evaluate_one_epoch."""
    items = list(batch)
    out = dict.fromkeys(INPUT_KEYS)
    if cfg.get("add_pop", False):
        out["pop_map"] = items[-2]
        items = items[:-2] + [items[-1]]
    if cfg.get("add_static_1km", False):
        out["x_static_1km"] = items[3]
        items = items[:3] + items[4:]
    add_sm, add_lc = cfg.get("add_sm", False), cfg.get("add_lc", False)
    names = ["x_high", "x_med", "x_static", "x_suit", "x_cond"] + (["x_sm"] if add_sm else []) \
        + (["x_lc"] if add_lc else []) + ["y"]
    out.update(dict(zip(names, items)))
    return out


def _collect_pool(dataset, loader_kwargs: dict, cfg: dict, pool_size: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = min(pool_size, len(dataset))
    idx = np.sort(rng.choice(len(dataset), size=n, replace=False))
    kwargs = {k: v for k, v in loader_kwargs.items() if k not in ("sampler", "shuffle", "dataset")}
    loader = DataLoader(Subset(dataset, idx.tolist()), shuffle=False, **kwargs)
    parts: dict[str, list] = {k: [] for k in INPUT_KEYS}
    for batch in loader:
        if batch is None:
            continue
        d = _unpack(batch, cfg)
        if not torch.isfinite(d["y"]).any():
            continue
        for k in INPUT_KEYS:
            parts[k].append(d[k].cpu() if d[k] is not None else None)
    pool = {k: (torch.cat(v) if v and v[0] is not None else None) for k, v in parts.items()}
    return pool


@torch.no_grad()
def _score(model, compute_loss_fn, pool: dict, device, cfg: dict, batch_size: int,
           branch_key: str | None = None, channel: int | None = None,
           perm: np.ndarray | None = None, input_only: bool = False) -> dict:
    model.eval()
    n = pool["y"].shape[0]
    sums = dict.fromkeys(METRICS, 0.0)
    count = 0
    amp_device = cfg.get("device", "cuda")
    amp_enabled = cfg.get("amp", True)
    for start in range(0, n, batch_size):
        rows = np.arange(start, min(start + batch_size, n))
        x = {k: (v[rows] if v is not None else None) for k, v in pool.items()}
        pop_in = None
        if branch_key is not None and input_only:
            pop_in = pool[branch_key][perm[rows]].to(device, non_blocking=True)
        elif branch_key is not None:
            src = pool[branch_key][perm[rows]]
            if channel is None:
                x[branch_key] = src
            else:
                x[branch_key] = x[branch_key].clone()
                x[branch_key][:, channel] = src[:, channel]
        x = {k: (v.to(device, non_blocking=True) if v is not None else None) for k, v in x.items()}
        with torch.amp.autocast(enabled=amp_enabled, device_type=amp_device):
            loss, metrics = compute_loss_fn(model, x["x_high"], x["x_med"], x["x_static"], x["x_suit"],
                                            x["x_cond"], x["y"], None, x_sm=x["x_sm"], x_lc=x["x_lc"],
                                            pop_map=x["pop_map"], x_static_1km=x["x_static_1km"],
                                            **({"pop_map_input": pop_in} if pop_in is not None else {}))
        if torch.isnan(loss) or math.isnan(metrics.get("mae", float("nan"))):
            continue
        bs = len(rows)
        for k in METRICS:
            sums[k] += float(metrics[k]) * bs
        count += bs
    return {k: sums[k] / max(count, 1) for k in METRICS} | {"n_scored": count}


def run(model, compute_loss_fn, dataset, loader_kwargs: dict, device, cfg: dict, logger, out_dir: Path,
        branches: list[str], pool_size: int = 512, n_perm: int = 20, seed: int = 0) -> dict:
    pool = _collect_pool(dataset, loader_kwargs, cfg, pool_size, seed)
    n = pool["y"].shape[0]
    bs = int(loader_kwargs.get("batch_size", 8))
    logger.info(f"Permutation importance: pool of {n} samples, {n_perm} permutations, branches {branches}")
    base = _score(model, compute_loss_fn, pool, device, cfg, bs)
    logger.info(f"  baseline: {base}")
    rng = np.random.default_rng(seed + 1)
    perms = [rng.permutation(n) for _ in range(n_perm)]
    rows = []
    for name in branches:
        key_name, _, ch = name.partition(":")
        key = BRANCH_KEY[key_name]
        if pool.get(key) is None or (key_name in INPUT_ONLY and not cfg.get("use_gpw_static", False)):
            logger.info(f"  {name}: input not present in this run, skipped")
            continue
        channel = int(ch) if ch else None
        trials = [_score(model, compute_loss_fn, pool, device, cfg, bs, key, channel, p,
                         input_only=key_name in INPUT_ONLY) for p in perms]
        row = {"branch": name, "n_pool": n, "n_perm": n_perm}
        for k in METRICS:
            d = np.array([t[k] - base[k] for t in trials])
            row[f"delta_{k}_mean"], row[f"delta_{k}_std"] = float(d.mean()), float(d.std(ddof=1))
        rows.append(row)
        logger.info(f"  {name}: dPoissonNLL {row['delta_poisson_loss_mean']:+.4f} "
                    f"(±{row['delta_poisson_loss_std']:.4f}), dRMSLE {row['delta_rmsle_mean']:+.4f}")
    result = {"baseline": base, "branches": rows, "pool_size": n, "n_perm": n_perm, "seed": seed}
    out = Path(out_dir) / "permutation_importance.json"
    out.write_text(json.dumps(result, indent=2))
    logger.info(f"Permutation importance written to {out}")
    return result
