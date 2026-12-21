"""Per district-week test predictions WITH the target week and the partial-district share.

Used by training.py --test_only --dump_weekly_dir <dir> [--dump_weekly_split test|val|train] (the split's
samples; file <split>_predictions_weekly.parquet, test keeps its old name). The older --dump_test_predictions files have no
week and store labels already scaled by the population share of the district inside the patch, which
rules out within-district / within-week correlations and incidence. This module walks the test samples
in order in the main process (so each sample's target week and share are known), scores them with the
same compute_loss_fn as training/test scoring, and writes one parquet file:

    week        target week of the sample (case-cube label, Monday)
    sample      index of the sample in the full dataset (patch x week)
    zone        FAO_GAUL code of the district
    lam         predicted expected count for the part of the district inside the patch
    y           observed count scaled by `share` (as in the loss)
    share       population share of the district inside the patch (1 without the correction)
    truncated   positive-only reporting flag (zero-truncated likelihood)

Unscaled observed = y / share; predicted for the whole district = lam / share.
With --dump_all_zones (and --patch_selection coverage) every district present in the patch is written,
y = NaN where the week has no record: a dense prediction field for the E4 hybrid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.permutation_importance import _unpack


def _score_batch(batch, meta, model, compute_loss_fn, cfg, device, pred_buffer, zone_codes, all_zones,
                 amp_enabled, amp_device) -> list:
    """Run one collated batch through the model and return its district-week rows."""
    if batch is None:
        return []
    x = _unpack([b.to(device) for b in batch], cfg)
    if not all_zones and not torch.isfinite(x["y"]).any():
        return []
    pred_buffer.clear()
    with torch.amp.autocast(enabled=amp_enabled, device_type=amp_device):
        compute_loss_fn(model, x["x_high"], x["x_med"], x["x_static"], x["x_suit"], x["x_cond"],
                        x["y"], None, x_sm=x["x_sm"], x_lc=x["x_lc"], pop_map=x["pop_map"],
                        x_static_1km=x["x_static_1km"])
    rows = []
    for entry in pred_buffer:
        bp, zi = entry["batch_pos"], entry["zone_idx"]
        sample = np.array([meta[b][0] for b in bp])
        week = np.array([meta[b][1] for b in bp], dtype="datetime64[ns]")
        share = np.array([1.0 if meta[b][2] is None else float(meta[b][2][z]) for b, z in zip(bp, zi)])
        rows.append(pd.DataFrame({"week": week, "sample": sample, "zone": zone_codes[zi - 1],
                                  "lam": entry["lam"], "y": entry["y"], "share": share,
                                  "truncated": entry["truncated"]}))
    return rows


@torch.no_grad()
def run(model, compute_loss_fn, test_dataset, device, cfg: dict, logger, out_dir: Path,
        zone_codes: np.ndarray, pred_buffer: list, batch_size: int = 8,
        file_name: str = "test_predictions_weekly.parquet") -> Path:
    from models import collate_skip_none

    model.eval()
    base = test_dataset.dataset
    idx = np.asarray(test_dataset.indices)
    times = pd.DatetimeIndex(base.get_target_times()[idx])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cfg["_collect_preds"] = True
    all_zones = bool(cfg.get("dump_all_zones", False))
    cfg["_collect_all_zones"] = all_zones
    amp_device = cfg.get("device", "cuda")
    amp_enabled = cfg.get("amp", True)
    n_skipped = 0
    try:
        for start in range(0, len(idx), batch_size):
            items, meta = [], []
            for k in range(start, min(start + batch_size, len(idx))):
                base._last_share = None
                item = base[int(idx[k])]
                if item is None:
                    n_skipped += 1
                    continue
                share = getattr(base, "_last_share", None)
                items.append(item)
                meta.append((int(idx[k]), times[k], None if share is None else share.cpu().numpy()))
            if not items:
                continue
            try:
                groups = [(collate_skip_none(items), meta)]
            except RuntimeError as err:
                # 2026-12-14: samples of different shapes cannot be stacked; score them one at a time.
                logger.warning(f"weekly dump: batch at {start} not stackable ({err}); scoring samples singly")
                groups = [(collate_skip_none([it]), [m]) for it, m in zip(items, meta)]
            for batch, bmeta in groups:
                batch_rows = _score_batch(batch, bmeta, model, compute_loss_fn, cfg, device, pred_buffer, zone_codes,
                                         all_zones, amp_enabled, amp_device)
                rows.extend(batch_rows)
            if (start // batch_size) % 200 == 0:
                logger.info(f"weekly dump: {start}/{len(idx)} samples")
    finally:
        cfg["_collect_preds"] = False
        cfg["_collect_all_zones"] = False
        pred_buffer.clear()
    df = pd.concat(rows, ignore_index=True)
    if all_zones:
        # Same rule as the labels: a district counts in a patch only with >= coverage_min of its population.
        threshold = np.full(len(df), float(cfg.get("coverage_min", 0.5)))
        if cfg.get("coverage_min_admin1") is not None and cfg.get("zone_country_path"):
            # Admin1 zones (zone_country.csv level == Admin1) use --coverage_min_admin1, as in the labels.
            zc = pd.read_csv(cfg["zone_country_path"])
            admin1 = zc.loc[zc["level"] == "Admin1", "zone"].astype(np.int64).values
            threshold[np.isin(df["zone"].to_numpy(np.int64), admin1)] = float(cfg["coverage_min_admin1"])
        df = df[df["share"].to_numpy() >= threshold].reset_index(drop=True)
    path = out_dir / file_name
    df.to_parquet(path, index=False)
    logger.info(f"weekly dump: {len(df)} district-week rows from {len(idx) - n_skipped} samples "
                f"({n_skipped} empty samples skipped) -> {path}")
    return path
