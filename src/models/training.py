import os
import math
import hashlib
import json
import argparse
import logging
import gc
from torch.utils.data import DataLoader
import torch.distributed as dist

import time
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm
import xarray as xr

from models import (
    VIIRSData,
    ERA5Daily,
    StaticLayer,
    XarraySpatioTemporalDataset,
    DengueDataset,
    collate_skip_none
)
from definitions import DATA_PATH, ROOT_DIR, SM_DATA_PATH, LC_DATA_PATH
from models.model_utils import (
    EarlyStopping,
    MaskedAdmin2Loss,
    nan_checks_replace,
    standardize_tensor,
    TerrainLayer,
    MultiStaticLayer,
    export_batches,
    SoilMoistureData,
    LandCoverData,
    GPWv4Population,
    _compute_zone_populations,
    temporal_split,
)
from models.encoder_config import DEFAULT_ERA5_TEMPORAL_ENCODER
from models.transformer import DenguePredictor
from modis_majortom.utils import latin_box, init_logging
from eo_data.aedes_suitability import from_era5_dataset


# ------------------------------------------------------------------
# RISK PRIOR LOSS
# ------------------------------------------------------------------

def _risk_prior_loss(pred: torch.Tensor, x_static_prior: torch.Tensor,
                     domain: torch.Tensor | None = None) -> torch.Tensor:
    """
    Spatial Pearson correlation loss between predicted intensity and risk raster.

    Encourages the model's predicted spatial pattern to agree with the risk map
    without forcing exact magnitude match.  Returns -correlation (range [-1, 1])
    so minimising this loss maximises spatial agreement.

    pred:            [B, 1, H_pred, W_pred]         log per-capita rate (model output)
    x_static_prior:  [B, C, H_s, W_s]              full static tensor; channel 0 is the
                                                    risk raster (0 = nodata/ocean/low risk)
    """
    B = pred.shape[0]

    # Extract only the risk raster channel (ch0); other channels are terrain features
    x_static_prior = x_static_prior[:, 0:1, :, :]

    # Resize risk raster to match pred spatial dimensions if needed
    if x_static_prior.shape[-2:] != pred.shape[-2:]:
        x_static_prior = F.interpolate(
            x_static_prior, size=pred.shape[-2:], mode="bilinear", align_corners=False
        )

    pred_flat  = pred.view(B, -1)                    # [B, H*W]
    risk_flat  = x_static_prior.view(B, -1).float()  # [B, H*W]

    # Mask nodata (pixels that were 0 after nan_to_num), and pixels outside the training districts
    valid = risk_flat > 0  # [B, H*W]
    if domain is not None:
        valid = valid & domain.reshape(B, -1)
    if not valid.any():
        return pred.new_tensor(0.0)

    # Exponentiate pred to get intensity; apply valid mask
    intensity = torch.exp(pred_flat) * valid.float()
    risk_masked = risk_flat * valid.float()

    # Per-sample Pearson correlation over spatial dimension
    def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_c = a - a.mean(dim=-1, keepdim=True)
        b_c = b - b.mean(dim=-1, keepdim=True)
        num = (a_c * b_c).sum(dim=-1)
        den = (a_c.pow(2).sum(dim=-1) * b_c.pow(2).sum(dim=-1)).clamp(min=1e-8).sqrt()
        return num / den  # [B]

    corr = _pearson(intensity, risk_masked)  # [B], range [-1, 1]
    return -corr.mean()                      # minimise → maximise agreement


def _risk_kl_loss(pred: torch.Tensor, x_static_prior: torch.Tensor) -> torch.Tensor:
    """
    KL divergence loss: KL( P(ŷ) ‖ P(r) )

    Normalises predicted intensity and the risk raster independently into
    probability distributions over space (per tile), then computes the
    forward KL divergence.  Minimising KL pushes the predicted spatial
    distribution toward the risk surface while leaving the overall scale
    (seasonality, magnitude) unconstrained.

    pred:           [B, 1, H_pred, W_pred]  log per-capita rate
    x_static_prior: [B, C, H_s, W_s]       static tensor; channel 0 = risk raster
    """
    B = pred.shape[0]

    risk = x_static_prior[:, 0:1, :, :].float()
    if risk.shape[-2:] != pred.shape[-2:]:
        risk = F.interpolate(risk, size=pred.shape[-2:], mode="bilinear", align_corners=False)

    pred_flat = pred.view(B, -1)        # [B, N]
    risk_flat = risk.view(B, -1)        # [B, N]

    valid = risk_flat > 0               # mask nodata / ocean
    if not valid.any():
        return pred.new_tensor(0.0)

    # P(ŷ): softmax of log-rates over valid pixels → sums to 1 per sample
    masked_pred = pred_flat.masked_fill(~valid, float("-inf"))
    p_pred = torch.softmax(masked_pred, dim=-1)  # [B, N]

    # P(r): normalise risk over valid pixels → sums to 1 per sample
    risk_masked = risk_flat * valid.float()
    p_risk = risk_masked / risk_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    # KL(P ‖ Q) = Σ P * log(P / Q), summed over valid pixels only
    eps = 1e-8
    kl = (p_pred * (torch.log(p_pred + eps) - torch.log(p_risk + eps)))
    kl = kl.masked_fill(~valid, 0.0).sum(dim=-1)  # [B]

    return kl.mean()


def _compute_zone_confidence(ds_cases, zone_remap: np.ndarray, num_zones: int,
                             default_conf: float = 0.5) -> torch.Tensor:
    """
    c_z = (# observed zero weeks) / (# observed weeks) per zone.

    Zones that reliably report zero are high-confidence suppression targets.
    Zones that always report positive cases get c_z=0 (no suppression signal).
    Unobserved zones default to `default_conf` (neutral).

    Returns a float32 tensor of shape [num_zones], indexed by remapped zone ID.
    """
    # ds_cases["FAO_GAUL_code"] still holds original GAUL codes (not yet remapped)
    gaul = np.asarray(ds_cases["FAO_GAUL_code"].values)
    if gaul.ndim == 3:
        gaul = gaul[0]               # [lat, lon]
    dengue = np.asarray(ds_cases["dengue_total"].values)  # [time, lat, lon]

    unique_zones = np.unique(gaul[gaul >= 0])
    max_remap = len(zone_remap) - 1

    conf = np.full(num_zones, default_conf, dtype=np.float32)
    for z in unique_zones:
        if z > max_remap:
            continue
        new_id = zone_remap[z]
        if new_id < 0 or new_id >= num_zones:
            continue
        # Pick one representative pixel for this zone (all pixels share the same value)
        pixel_mask = (gaul == z)
        z_vals = dengue[:, pixel_mask][:, 0]   # [time]
        observed = ~np.isnan(z_vals)
        n_obs = int(observed.sum())
        if n_obs == 0:
            continue
        n_zero = int((z_vals[observed] == 0).sum())
        conf[new_id] = n_zero / n_obs

    return torch.tensor(conf, dtype=torch.float32)


def _suppression_loss(pred: torch.Tensor, x_static_prior: torch.Tensor,
                      zone_map: torch.Tensor | None = None,
                      zone_conf: torch.Tensor | None = None,
                      gamma: float = 2.0,
                      domain: torch.Tensor | None = None) -> torch.Tensor:
    """
    Ecological suppression loss: penalizes predicted intensity in low-risk areas.

        L_sup = mean[ c_z * (1 - r)^gamma * exp(pred) ]

    where c_z = fraction of observed weeks with zero cases for the Admin2 zone
    (confidence-weighted form). When zone_conf is None, c_z=1 everywhere (uniform).

    pred:            [B, 1, H_pred, W_pred]  log per-capita rate (model output)
    x_static_prior:  [B, C, H_s, W_s]       full static tensor; channel 0 = risk raster
    zone_map:        [B, H, W] long          remapped Admin2 zone IDs (0..num_zones-1)
    zone_conf:       [num_zones] float        c_z per zone; None → uniform weight=1
    gamma:           sharpness of suppression; higher → steeper falloff near risk=0
    """
    risk = x_static_prior[:, 0:1, :, :].float()
    if risk.shape[-2:] != pred.shape[-2:]:
        risk = F.interpolate(risk, size=pred.shape[-2:], mode="bilinear", align_corners=False)

    risk = risk.clamp(0.0, 1.0)
    weight = (1.0 - risk) ** gamma       # [B, 1, H, W]; 1 where risk=0, 0 where risk=1

    if zone_conf is not None and zone_map is not None:
        # Per-pixel confidence: look up c_z for each pixel's Admin2 zone
        zm = zone_map.clamp(min=0)                               # [B, H, W]
        valid = (zone_map >= 0).unsqueeze(1).float()             # [B, 1, H, W]; 0 for OOB pixels
        conf_map = zone_conf.to(pred.device)[zm].unsqueeze(1)   # [B, 1, H, W]
        weight = weight * (conf_map * valid)
    if domain is not None:
        # Only pixels in training districts: held-out countries and outside areas get no penalty.
        weight = weight * domain.unsqueeze(1).float()

    return (weight * torch.exp(pred)).mean()


# ------------------------------------------------------------------
# PSEUDO-NEGATIVE LOSS
# ------------------------------------------------------------------


def _pseudo_neg_loss(criterion, pred: torch.Tensor, zone_map: torch.Tensor,
                     zone_conf: torch.Tensor, conf_threshold: float = 0.5,
                     gamma: float = 2.0) -> torch.Tensor:
    """
    Confidence-weighted pseudo-negative loss.

    For Admin2 zones whose historical zero-report fraction c_z >= conf_threshold,
    adds a Poisson NLL-for-y=0 term weighted by c_z^gamma:

        L_pneg = mean[ c_z^gamma * λ_z ]   over eligible zones present in the patch

    The gamma exponent makes the weighting nonlinear: zones with very high c_z
    (e.g. 0.95) retain near-full weight, while zones with moderate c_z (e.g. 0.6)
    are down-weighted more aggressively.  With gamma=1 the weighting is linear;
    gamma=2 squares the confidence, concentrating the signal on reliably-zero zones.

    During active outbreak weeks the primary Poisson NLL provides a large gradient
    toward the true positive count, overriding the pseudo-neg penalty.  During quiet
    weeks (the majority for Brazil/Argentina) both losses agree in direction.

    Naturally targets Brazil and Argentina (reliable zero reporters; Colombia c_z≈0
    is excluded; unobserved zones default to c_z=0.5, excluded when threshold>0.5).

    pred:           [B, 1, H, W]   log per-capita rate (model output)
    zone_map:       [B, H, W]      remapped Admin2 zone IDs
    zone_conf:      [num_zones]    historical zero fraction c_z per zone
    conf_threshold: minimum c_z to include a zone in the penalty
    gamma:          exponent applied to c_z (gamma>1 → sharper, focuses on high-c_z zones)
    """
    log_zone_rates, zone_counts = criterion.zone_aggregate(pred, zone_map)
    # log_zone_rates: [B, num_zones]; gradients flow here

    conf = zone_conf.to(pred.device)                              # [num_zones]
    eligible = (conf >= conf_threshold)                           # [num_zones]
    present  = (zone_counts > 0)                                  # [B, num_zones]
    mask = present & eligible.unsqueeze(0).expand_as(present)    # [B, num_zones]

    if not mask.any():
        return pred.new_tensor(0.0)

    zone_lambda  = torch.exp(log_zone_rates)                      # [B, num_zones]
    conf_nonlin  = conf.pow(gamma)                                # [num_zones]  c_z^gamma
    weight_map   = conf_nonlin.unsqueeze(0).expand_as(zone_lambda)

    # c_z^gamma-weighted Poisson NLL for y=0: contribution = c_z^gamma * λ_z
    return (weight_map * zone_lambda)[mask].mean()


# ------------------------------------------------------------------
# VAE MODEL
# ------------------------------------------------------------------


class InputUpsampler(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=16, out_channels=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(size=(128, 128), mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class OutputDownsampler(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=16, out_channels=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((86, 86)),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class VAEWithTrainableResize(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.pre = InputUpsampler(in_channels=1, hidden_channels=16, out_channels=1)
        self.vae = vae
        self.post = OutputDownsampler(in_channels=1, hidden_channels=16, out_channels=1)

    def forward(self, x):
        x_up = self.pre(x)
        enc = self.vae.encode(x_up)
        posterior = enc.latent_dist
        z = posterior.rsample() if hasattr(posterior, "rsample") else posterior.sample()
        recon_up = self.vae.decode(z).sample
        recon = self.post(recon_up)
        return recon, posterior.mean, posterior.logvar


# ------------------------------------------------------------------
# SHARED UTILS
# ------------------------------------------------------------------


def plot_learning_curves(train_losses, val_losses, plot_dir, logger):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss Over Epochs', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = plot_dir / "learning_curves.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Learning curves saved to {plot_path}")
    plt.close()


def save_prediction_snapshot(model, snapshot_batch, device, num_zones, plot_dir,
                              epoch, cfg, logger):
    """
    Save a 3-panel prediction map for one fixed reference batch.
    Called every `snapshot_every` epochs so you can watch predictions evolve.
    Panels: pixel log-rate | zone-level predicted rate | zone-level actual cases.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    is_poisson = cfg.get("loss_fn", "mse") == "poisson"
    add_sm         = cfg.get("add_sm", False)
    add_lc         = cfg.get("add_lc", False)
    add_pop        = cfg.get("add_pop", False)
    use_gpw_static = cfg.get("use_gpw_static", False)
    zero_viirs     = cfg.get("zero_viirs", False)

    _items = [t.to(device) for t in snapshot_batch]
    x_high, x_med, x_static, x_suit, x_cond = _items[0], _items[1], _items[2], _items[3], _items[4]
    y_batch = _items[-1]
    x_sm = x_lc = pop_map = None

    # Extract optional channels in the same order as train_one_epoch
    idx = 5
    if add_sm:
        x_sm = _items[idx]; idx += 1
    if add_lc:
        x_lc = _items[idx]; idx += 1
    if add_pop:
        pop_map = _items[idx]   # second-to-last (y_batch is last)

    x_static_raw = x_static
    x_high   = torch.nan_to_num(x_high,   nan=0.0)
    x_med    = torch.nan_to_num(x_med,    nan=0.0)
    x_static = torch.nan_to_num(x_static, nan=0.0)
    x_suit   = torch.nan_to_num(x_suit,   nan=0.0)
    if x_sm is not None:
        x_sm = torch.nan_to_num(x_sm, nan=0.0)
    if zero_viirs:
        x_high = torch.zeros_like(x_high)
    if use_gpw_static and pop_map is not None:
        gpw_ch = torch.nn.functional.interpolate(
            pop_map.unsqueeze(1).float(),
            size=x_static.shape[-2:], mode="bilinear", align_corners=False,
        )
        x_static = torch.cat([x_static, gpw_ch], dim=1)
    if _STATIC_NORM is not None:
        _priors = (cfg.get("risk_prior_weight", 0.0) > 0 or cfg.get("risk_kl_weight", 0.0) > 0
                   or cfg.get("suppression_weight", 0.0) > 0)
        x_static = _model_static_input(x_static_raw, pop_map, zero_risk=_priors)

    m = model.module if hasattr(model, "module") else model
    m.eval()
    with torch.no_grad():
        pred = m(x_high, x_med, x_static, x_suit, x_cond, x_sm, x_lc)   # [B, 1, H, W]

    pred_cpu = pred[0, 0].cpu().float()              # [H, W]
    zone_map = x_cond[0].squeeze().long().cpu()      # [H, W]
    H, W     = zone_map.shape
    valid_zm = (zone_map >= 0) & (zone_map < num_zones)
    zm_flat  = zone_map[valid_zm].view(-1)
    pv_flat  = pred_cpu[valid_zm].view(-1)

    # Zone-level predicted rates via logsumexp (consistent with loss)
    zone_max = torch.full((num_zones,), float('-inf'))
    with torch.no_grad():
        zone_max.scatter_reduce_(0, zm_flat, pv_flat, reduce='amax', include_self=True)
    exp_sum = torch.zeros(num_zones)
    exp_sum.scatter_add_(0, zm_flat, torch.exp(pv_flat - zone_max[zm_flat]))
    zone_pred_rates = torch.exp(zone_max + torch.log(exp_sum + 1e-8))

    # Zone-level actual cases
    if is_poisson:
        zone_actual = y_batch[0].cpu().float().abs()  # [num_zones]; sign = truncation flag
    else:
        y_2d      = y_batch[0, 0].cpu().float()
        z_sums    = torch.zeros(num_zones)
        z_cnt     = torch.zeros(num_zones)
        valid_y   = valid_zm & torch.isfinite(y_2d)
        if valid_y.any():
            zm2 = zone_map[valid_y].view(-1)
            yv2 = y_2d[valid_y].view(-1)
            z_sums.scatter_add_(0, zm2, yv2)
            z_cnt.scatter_add_(0, zm2, torch.ones_like(yv2))
        zone_actual = torch.where(z_cnt > 0, z_sums / z_cnt,
                                  torch.full_like(z_sums, float('nan')))

    def zone_to_img(values):
        img = np.full((H, W), np.nan, dtype=np.float32)
        zm_np = zone_map.numpy()
        mask  = (zm_np >= 0) & (zm_np < num_zones)
        img[mask] = values.numpy()[zm_np[mask]]
        return img

    pred_img        = pred_cpu.numpy()
    zone_pred_img   = zone_to_img(zone_pred_rates)
    zone_actual_img = zone_to_img(zone_actual)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Epoch {epoch:03d} — prediction snapshot", fontsize=12)

    ax = axes[0]
    im = ax.imshow(pred_img, cmap="YlOrRd", origin="upper")
    ax.set_title("Pixel log-rate (model output)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis("off")

    ax = axes[1]
    vp = np.nanpercentile(zone_pred_img, 99) if np.any(np.isfinite(zone_pred_img)) else 1.0
    im = ax.imshow(zone_pred_img, cmap="YlOrRd", origin="upper", vmin=0, vmax=vp)
    ax.set_title("Predicted rate (zone level)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis("off")

    ax = axes[2]
    va = np.nanpercentile(zone_actual_img, 99) if np.any(np.isfinite(zone_actual_img)) else 1.0
    im = ax.imshow(zone_actual_img, cmap="Blues", origin="upper", vmin=0, vmax=va)
    ax.set_title("Actual cases (zone level)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis("off")

    plt.tight_layout()
    snap_dir = plot_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    out_path = snap_dir / f"snapshot_epoch_{epoch:03d}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if logger:
        logger.info(f"Prediction snapshot saved to {out_path}")


def save_checkpoint(path, model, optimizer, epoch, extra=None):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra is not None:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    start_epoch = ckpt.get("epoch", 0) + 1
    return start_epoch, ckpt


def ensure_bchw_1x86x86(x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Input is not a torch.Tensor, got: {type(x)}")

    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        if x.shape[0] == 1:
            x = x.unsqueeze(0)
        else:
            x = x.unsqueeze(1)
    elif x.ndim == 4:
        pass
    elif x.ndim == 5:
        if x.shape[1] == 1:
            x = x.squeeze(1)
        elif x.shape[2] == 1:
            x = x.squeeze(2)
        else:
            raise ValueError(f"Incompatible 5D input shape: {tuple(x.shape)}")
    else:
        raise ValueError(f"Unsupported number of dimensions: {tuple(x.shape)}")

    if x.ndim != 4:
        raise ValueError(f"Expected a 4D tensor after reshape, got: {tuple(x.shape)}")

    if x.shape[1] != 1:
        raise ValueError(
            f"Expected a single channel, but got shape {tuple(x.shape)}. "
            f"C={x.shape[1]} instead of 1."
        )

    if x.shape[2] != 86 or x.shape[3] != 86:
        raise ValueError(f"Expected H=W=86, but got shape {tuple(x.shape)}")

    return x


def normalize_to_neg_one_one(x, data_min, data_max):
    denom = torch.clamp(torch.tensor(data_max - data_min, device=x.device), min=1e-6)
    return 2.0 * (x - data_min) / denom - 1.0


def denormalize_from_neg_one_one(x, data_min, data_max):
    data_min = torch.as_tensor(data_min, device=x.device, dtype=x.dtype)
    data_max = torch.as_tensor(data_max, device=x.device, dtype=x.dtype)
    return 0.5 * (x + 1.0) * (data_max - data_min) + data_min


def compute_global_minmax(loader, device):
    global_min = None
    global_max = None

    for batch in tqdm(loader, desc="Compute global min/max", leave=False):
        if batch is None:
            continue

        _, _, _, _, y_batch = [b.to(device, non_blocking=True) for b in batch]
        y_batch = ensure_bchw_1x86x86(y_batch)

        valid = y_batch[~torch.isnan(y_batch)]
        if valid.numel() == 0:
            continue

        batch_min = valid.min()
        batch_max = valid.max()

        if global_min is None:
            global_min = batch_min
            global_max = batch_max
        else:
            global_min = torch.minimum(global_min, batch_min)
            global_max = torch.maximum(global_max, batch_max)

    return global_min, global_max


def masked_mse_loss(pred, target, valid_mask):
    if pred.shape != target.shape or pred.shape != valid_mask.shape:
        raise ValueError(
            f"Shape mismatch: pred={pred.shape}, target={target.shape}, mask={valid_mask.shape}"
        )

    diff2 = (pred - target) ** 2
    diff2 = diff2[valid_mask]

    if diff2.numel() == 0:
        return pred.sum() * 0.0

    return diff2.mean()


# ------------------------------------------------------------------
# MODEL FACTORY
# ------------------------------------------------------------------


def build_model(cfg, num_zones, log_zone_pop=None, zone_conf_tensor=None):
    """Return (model, compute_loss_fn) for the requested cfg["model"]."""

    if cfg["model"] == "vae":
        from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL

        vae = AutoencoderKL(
            in_channels=1,
            out_channels=1,
            latent_channels=cfg["latent_channels"],
            down_block_types=("DownEncoderBlock2D",) * 3,
            up_block_types=("UpDecoderBlock2D",) * 3,
            block_out_channels=tuple(cfg["block_out_channels"]),
            layers_per_block=cfg["layers_per_block"],
            norm_num_groups=cfg["norm_num_groups"],
        )
        model = VAEWithTrainableResize(vae)

        beta_kl = cfg["beta_kl"]
        use_kl = cfg["use_kl"]

        def compute_loss_fn(model, x_high, x_med, x_static, x_cond, y_batch, valid_mask):
            recon, posterior_mean, posterior_logvar = model(y_batch)
            if recon.shape != y_batch.shape:
                raise ValueError(f"Shape mismatch: recon {recon.shape} vs y_batch {y_batch.shape}")
            recon_loss = masked_mse_loss(recon, y_batch, valid_mask)
            kl_loss = -0.5 * torch.mean(
                1 + posterior_logvar - posterior_mean.pow(2) - posterior_logvar.exp()
            )
            loss = recon_loss + beta_kl * kl_loss if use_kl else recon_loss
            return loss, {"recon": recon_loss.item(), "kl": kl_loss.item()}

    elif cfg["model"] == "transformer":
        model = DenguePredictor(
            med_in_ch=cfg["med_in_ch"],
            era5_temporal_encoder=cfg.get("era5_temporal_encoder", DEFAULT_ERA5_TEMPORAL_ENCODER),
            # --holdout_train_countries: embedding table sized as in the training run; the loss and
            # metrics below still aggregate over every district of the full cube (num_zones).
            num_zones=cfg.get("model_num_zones") or num_zones,
            swin_model=cfg.get("swin_model", "swin_tiny_patch4_window7_224.ms_in1k"),
            use_titok=cfg.get("use_titok", False),
            titok_backbone=cfg.get("titok_backbone", "vit_base_patch16_224.mae"),
            titok_num_latent_tokens=cfg.get("titok_num_latent_tokens", 32),
            add_sm=cfg.get("add_sm", False),
            add_lc=cfg.get("add_lc", False),
            zone_embed_dim=cfg.get("zone_embed_dim", 128),
            zone_dropout=cfg.get("zone_dropout", 0.0),
            static_in_ch=cfg.get("static_in_ch", 1),
            output_size=(int(cfg.get("label_cells") or 86),) * 2,
        )

        logging.getLogger(__name__).info(
            "ERA5 encoder %s: %s trainable parameters",
            model.med_branch.temporal_encoder,
            sum(p.numel() for p in model.med_branch.parameters() if p.requires_grad),
        )
        use_negbin = cfg.get("count_likelihood", "poisson") == "negbin"
        if use_negbin:
            # Single learned NB2 dispersion, stored on the model so it is saved in checkpoints,
            # optimised with the network and synchronised by DDP. log(alpha) = 0 -> alpha = 1.
            model.register_parameter("nb_log_alpha", nn.Parameter(
                torch.tensor(float(cfg.get("nb_log_alpha_init", 0.0)))))

        if cfg.get("loss_fn", "mse") == "poisson":
            _criterion = MaskedAdmin2Loss(
                loss_fn=nn.PoissonNLLLoss(log_input=True, reduction='mean'),
                num_zones=num_zones,
                device=cfg.get("device", "cpu"),
                log_zone_pop=log_zone_pop,
            )

            def compute_loss_fn(model, x_high, x_med, x_static, x_suit, x_cond, y_batch, valid_mask, x_sm=None, x_lc=None, pop_map=None, x_static_1km=None, pop_map_input=None):
                # pop_map_input: population map used only for the --use_gpw_static INPUT channel (default: pop_map);
                # permutation importance passes a shuffled one, the exposure term keeps pop_map (2026-12-13)
                _pop_in = pop_map if pop_map_input is None else pop_map_input
                x_high   = torch.nan_to_num(x_high,   nan=0.0)
                x_med    = torch.nan_to_num(x_med,    nan=0.0)
                x_suit   = torch.nan_to_num(x_suit,   nan=0.0)
                if x_sm is not None:
                    x_sm = torch.nan_to_num(x_sm, nan=0.0)
                if cfg.get("zero_viirs", False):
                    x_high = torch.zeros_like(x_high)
                x_static_clean = torch.nan_to_num(x_static, nan=0.0)
                if cfg.get("use_gpw_static", False) and _pop_in is not None:
                    gpw_ch = F.interpolate(_pop_in.unsqueeze(1).float(),
                                           size=x_static_clean.shape[-2:],
                                           mode="bilinear", align_corners=False)
                    x_static_clean = torch.cat([x_static_clean, gpw_ch], dim=1)

                risk_prior_weight  = cfg.get("risk_prior_weight", 0.0)
                risk_kl_weight     = cfg.get("risk_kl_weight", 0.0)
                suppression_weight = cfg.get("suppression_weight", 0.0)
                suppression_gamma  = cfg.get("suppression_gamma", 2.0)
                use_any_prior = (risk_prior_weight > 0.0) or (risk_kl_weight > 0.0) or (suppression_weight > 0.0)
                x_static_prior = x_static_clean if use_any_prior else None

                if use_any_prior:
                    # Zero only channel 0 (risk raster) — other channels pass through
                    x_static_model = x_static_clean.clone()
                    x_static_model[:, 0:1, :, :] = 0.0
                else:
                    x_static_model = x_static_clean
                if _STATIC_NORM is not None:
                    # Priors above keep the raw risk channel; only the model input is standardised.
                    x_static_model = _model_static_input(x_static, _pop_in, zero_risk=use_any_prior)

                x_cond_model = x_cond
                if _ZONE_INPUT_LUT is not None:
                    # Held-out-country scoring: the model sees zone ids as in its training run
                    # (held-out districts = -1); zone_map below keeps the true districts for scoring.
                    _lut = _ZONE_INPUT_LUT.to(x_cond.device)
                    x_cond_model = _lut[(x_cond.long() + 1).clamp(min=0)].to(x_cond.dtype)
                pred = model(x_high, x_med, x_static_model, x_suit, x_cond_model, x_sm, x_lc, x_static_1km)
                zone_map = x_cond.view(x_cond.shape[0], x_cond.shape[-2], x_cond.shape[-1]).long()
                # Labels from positive-only sources are stored negated (see main(), truncated
                # reporting); recover the sign as the zero-truncation flag, then use |y|.
                truncated = y_batch < 0
                y_batch = y_batch.abs()
                domain = (zone_map >= 0) if cfg.get("aux_loss_scope", "domain") == "domain" else None
                log_alpha = None
                if use_negbin:
                    log_alpha = (model.module if hasattr(model, "module") else model).nb_log_alpha
                primary_loss = _criterion.zone_loss(pred, y_batch, zone_map, pop_map=pop_map,
                                                    normalize_exposure=cfg.get("normalize_gpw_exposure", False),
                                                    truncated=truncated, log_alpha=log_alpha)

                loss = primary_loss
                pearson_term     = pred.new_tensor(0.0)
                suppression_term = pred.new_tensor(0.0)
                pseudo_neg_term  = pred.new_tensor(0.0)
                if risk_prior_weight > 0.0 and x_static_prior is not None:
                    pearson_term = _risk_prior_loss(pred, x_static_prior, domain)
                    loss = loss + risk_prior_weight * pearson_term
                if risk_kl_weight > 0.0 and x_static_prior is not None:
                    loss = loss + risk_kl_weight * _risk_kl_loss(pred, x_static_prior)
                if suppression_weight > 0.0 and x_static_prior is not None:
                    _zc = zone_conf_tensor if cfg.get("use_zone_confidence", False) else None
                    suppression_term = _suppression_loss(pred, x_static_prior, zone_map, _zc, suppression_gamma,
                                                         domain=domain)
                    loss = loss + suppression_weight * suppression_term
                pseudo_neg_weight  = cfg.get("pseudo_neg_weight", 0.0)
                pseudo_neg_conf_th = cfg.get("pseudo_neg_conf_threshold", 0.5)
                if pseudo_neg_weight > 0.0 and zone_conf_tensor is not None:
                    pseudo_neg_gamma = cfg.get("pseudo_neg_gamma", 2.0)
                    pseudo_neg_term = _pseudo_neg_loss(
                        _criterion, pred, zone_map, zone_conf_tensor,
                        pseudo_neg_conf_th, pseudo_neg_gamma,
                    )
                    loss = loss + pseudo_neg_weight * pseudo_neg_term
                # Spatial intensity diagnostics: mean exp(pred) in low-risk vs high-risk pixels
                mean_pred_low_risk = mean_pred_high_risk = 0.0
                if x_static_prior is not None:
                    with torch.no_grad():
                        _r   = x_static_prior[:, 0:1, :, :].float().clamp(0.0, 1.0)
                        # Resize risk to match pred spatial dims if needed
                        if _r.shape[-2:] != pred.shape[-2:]:
                            _r = F.interpolate(_r, size=pred.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                        _intensity = torch.exp(pred.detach().float())  # [B, 1, H, W]
                        _mask_low  = (_r < 0.1).expand_as(_intensity)
                        _mask_high = (_r > 0.5).expand_as(_intensity)
                        if _mask_low.any():
                            mean_pred_low_risk  = _intensity[_mask_low].mean().item()
                        if _mask_high.any():
                            mean_pred_high_risk = _intensity[_mask_high].mean().item()
                # Diagnostic metrics — no gradient, float32 for numerical stability
                with torch.no_grad():
                    log_rates, zone_counts = _criterion.zone_aggregate(pred, zone_map, pop_map)
                    lam   = torch.exp(log_rates).float()   # continuous expected counts
                    valid = (zone_counts > 0) & torch.isfinite(y_batch)
                    if valid.any():
                        # Positive-only (truncated) rows are compared with E[Y | Y > 0] = lam / (1 - P(0)),
                        # the same conditional expectation the test scorer uses, so checkpoint selection
                        # and final scoring agree. Rows with explicit zeros keep the unconditional lam.
                        lam_v = _conditional_mean(lam, truncated, log_alpha)[valid]
                        y_v   = y_batch[valid].float()

                        # MAE / Bias (integer-rounded, for interpretability)
                        residual = lam_v.round() - y_v
                        mae  = residual.abs().mean().item()
                        bias = residual.mean().item()

                        # RMSE — continuous λ̂, quadratic penalty amplifies extremes
                        rmse = ((lam_v - y_v) ** 2).mean().sqrt().item()

                        # RMSLE — log-scale; equal weight to relative errors at all scales
                        rmsle = ((torch.log1p(lam_v) - torch.log1p(y_v)) ** 2).mean().sqrt().item()

                        # Poisson unit deviance: 2·[Y·log(Y/λ̂) − (Y−λ̂)]
                        # Y=0 branch reduces to 2λ̂ (correct by L'Hôpital)
                        # Disabled at runtime — enable by uncommenting below:
                        # lam_s  = lam_v.clamp(min=1e-8)
                        # zero_y = y_v == 0
                        # deviance = torch.where(
                        #     zero_y,
                        #     2.0 * lam_s,
                        #     2.0 * (y_v * (y_v.clamp(min=1e-8).log() - lam_s.log()) - y_v + lam_s)
                        # ).mean().item()
                        deviance = float("nan")

                        # Mean absolute log-ratio: |log((λ̂+1)/(Y+1))| — symmetric relative error
                        log_ratio = (torch.log1p(lam_v) - torch.log1p(y_v)).abs().mean().item()
                    else:
                        mae = bias = rmse = rmsle = deviance = log_ratio = float("nan")
                    # Opt-in per district-week dump (test-only scoring, --dump_test_predictions).
                    # --dump_all_zones: every district present in the patch, y NaN where unreported.
                    collect = (zone_counts > 0) if cfg.get("_collect_all_zones", False) else valid
                    if cfg.get("_collect_preds", False) and collect.any():
                        batch_pos, zone_idx = collect.nonzero(as_tuple=True)
                        _PRED_BUFFER.append({"lam": lam[collect].cpu().numpy(),
                                             "y": y_batch[collect].float().cpu().numpy(),
                                             "zone_idx": zone_idx.cpu().numpy(),
                                             "batch_pos": batch_pos.cpu().numpy(),
                                             "truncated": truncated[collect].cpu().numpy()})
                return loss, {
                    "recon": loss.item(), "kl": 0.0,
                    "mae": mae, "bias": bias, "rmse": rmse,
                    "rmsle": rmsle, "deviance": deviance, "log_ratio": log_ratio,
                    "poisson_loss":         primary_loss.item(),
                    "pearson_raw":          pearson_term.item(),
                    "suppression_raw":      suppression_term.item(),
                    "suppression_weighted": (suppression_weight * suppression_term).item(),
                    "pseudo_neg_raw":       pseudo_neg_term.item(),
                    "pseudo_neg_weighted":  (pseudo_neg_weight * pseudo_neg_term).item(),
                    "mean_pred_low_risk":   mean_pred_low_risk,
                    "mean_pred_high_risk":  mean_pred_high_risk,
                    "nb_alpha": float(log_alpha.detach().exp()) if log_alpha is not None else float("nan"),
                }
        else:
            def compute_loss_fn(model, x_high, x_med, x_static, x_suit, x_cond, y_batch, valid_mask, x_sm=None, x_lc=None, pop_map=None, x_static_1km=None, pop_map_input=None):
                # pop_map_input: population map used only for the --use_gpw_static INPUT channel (default: pop_map);
                # permutation importance passes a shuffled one, the exposure term keeps pop_map (2026-12-13)
                _pop_in = pop_map if pop_map_input is None else pop_map_input
                # Replace NaN in inputs (cloud/nodata pixels, out-of-region ERA5) with 0
                # before forward pass — NaN propagates through Swin attention and BatchNorm.
                x_static_raw = x_static
                x_high   = torch.nan_to_num(x_high,   nan=0.0)
                x_med    = torch.nan_to_num(x_med,    nan=0.0)
                x_static = torch.nan_to_num(x_static, nan=0.0)
                x_suit   = torch.nan_to_num(x_suit,   nan=0.0)
                if x_sm is not None:
                    x_sm = torch.nan_to_num(x_sm, nan=0.0)
                if cfg.get("zero_viirs", False):
                    x_high = torch.zeros_like(x_high)
                if cfg.get("use_gpw_static", False) and _pop_in is not None:
                    gpw_ch = F.interpolate(_pop_in.unsqueeze(1).float(),
                                           size=x_static.shape[-2:],
                                           mode="bilinear", align_corners=False)
                    x_static = torch.cat([x_static, gpw_ch], dim=1)
                if _STATIC_NORM is not None:
                    x_static = _model_static_input(x_static_raw, _pop_in, zero_risk=False)
                pred = model(x_high, x_med, x_static, x_suit, x_cond, x_sm, x_lc, x_static_1km)
                if pred.shape != y_batch.shape:
                    raise ValueError(f"Shape mismatch: pred {pred.shape} vs y_batch {y_batch.shape}")
                loss = masked_mse_loss(pred, y_batch, valid_mask)
                return loss, {"recon": loss.item(), "kl": 0.0}

    else:
        raise ValueError(f"Unknown model '{cfg['model']}'. Choose 'vae' or 'transformer'.")

    return model, compute_loss_fn


# ------------------------------------------------------------------
# TRAIN / EVAL
# ------------------------------------------------------------------


# --normalize_static: per-channel (mean, sd) of the static model input, set once in main().
# Without it the raw channels differ by orders of magnitude (elevation SD ~950 m, slope ~12,
# travel log1p ~1.5, surveillance ~0.25) and the first static conv is dominated by elevation:
# in V0/V0-GPW (179159/179398) weight x SD was ~10,000 for elevation vs ~16 travel and ~2.5
# surveillance, and permuting travel or surveillance changed the loss by 0 (2026-11-23).
_STATIC_NORM: dict | None = None


def _study_box(cfg: dict) -> list[float]:
    """Study area [lat_min, lon_min, lat_max, lon_max]: --bbox, else latin_box() (lat -35.32..13.11,
    lon -86.31..-34.28, inherited from modis_majortom, which leaves out Argentina south of 35.3 S).
    It bounds patch sampling and the --normalize_static statistics."""
    if cfg.get("bbox"):
        box = [float(v) for v in str(cfg["bbox"]).split(",")]
        if len(box) != 4 or not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f"--bbox must be lat_min,lon_min,lat_max,lon_max, got {cfg['bbox']}")
        return box
    return list(latin_box())


def _conditional_mean(lam: torch.Tensor, truncated: torch.Tensor | None,
                      log_alpha: torch.Tensor | None) -> torch.Tensor:
    """Expected count used for validation RMSLE: E[Y | Y > 0] = lam / (1 - P(0)) on truncated rows.

    P(0) = (1 + alpha*lam)^(-1/alpha) for NB2 (alpha = exp(log_alpha)), exp(-lam) for Poisson
    (log_alpha None). Matches scripts/eval_metrics.py. Untruncated rows return lam unchanged.
    """
    if truncated is None or not bool(truncated.any()):
        return lam
    lam64 = lam.double()
    if log_alpha is None:
        p_pos = -torch.expm1(-lam64)
    else:
        a = torch.exp(log_alpha.detach().double())
        p_pos = -torch.expm1(-torch.log1p(a * lam64) / a)
    cond = lam64 / p_pos.clamp(min=1e-12)
    return torch.where(truncated, cond, lam64).to(lam.dtype)


def _remap_zone_codes(codes: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Original zone codes -> contiguous ids via the dataset's lookup table (codes < 0 or unknown -> -1)."""
    codes = np.asarray(codes)
    lut = np.asarray(lut)
    ok = np.isfinite(codes) & (codes >= 0) & (codes < lut.size)
    out = np.full(codes.shape, -1, dtype=np.int64)
    out[ok] = lut[codes[ok].astype(np.int64)]
    return out


def _training_base_rate(dengue_total: np.ndarray, zone_ids: np.ndarray, times: np.ndarray,
                        train_end: str | None, zone_pop: np.ndarray | None) -> tuple[float, float, int]:
    """Cases and person-weeks over training-period zone-weeks, for the decoder-bias initialisation.

    The case cube repeats each zone's weekly total in every pixel of the zone, so cases are read once
    per (week, zone). Labels are taken as |y| (positive-only rows are stored negated). Only weeks up to
    train_end count, so validation and test labels never affect initialisation. Exposure is the zone's
    time-independent population (zone_pop, indexed by zone id) for every observed zone-week; without
    zone_pop it is the number of observed zone-weeks (the caller then supplies a population scale).
    Returns (cases, exposure, n_zone_weeks).
    """
    keep = np.ones(len(times), bool) if not train_end else times <= np.datetime64(train_end)
    cases, exposure, n = 0.0, 0.0, 0
    for t in np.nonzero(keep)[0]:
        y, z = dengue_total[t], zone_ids[t]
        ok = np.isfinite(y) & (z >= 0)
        if not ok.any():
            continue
        zones, first = np.unique(z[ok], return_index=True)
        cases += float(np.abs(y[ok][first]).sum())
        exposure += float(zone_pop[zones].sum()) if zone_pop is not None else float(len(zones))
        n += len(zones)
    return cases, exposure, n


def _raster_stats(path, bbox) -> tuple[float, float]:
    """Mean and SD of a single-band raster's valid pixels inside bbox (W, S, E, N)."""
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(str(path)) as src:
        a = src.read(1, window=from_bounds(*bbox, src.transform)).astype(np.float64)
        nodata = src.nodata
    bad = ~np.isfinite(a) | (np.abs(a) > 1e30)
    if nodata is not None and np.isfinite(nodata):
        bad |= a == nodata
    v = a[~bad]
    return float(v.mean()), float(v.std())


def _model_static_input(x_static: torch.Tensor, pop_map, zero_risk: bool) -> torch.Tensor:
    """Static model input under --normalize_static: channels standardised with _STATIC_NORM
    (channel 0, the risk raster, keeps mean 0 / SD 1, i.e. raw values; it is zeroed when a risk
    prior is active, as without normalisation), missing values -> 0 (the mean), and with
    --use_gpw_static a standardised log1p(population per GPW pixel) channel appended."""
    n = _STATIC_NORM
    xs = x_static.float()
    mean = torch.tensor(n["mean"], device=xs.device, dtype=xs.dtype).view(1, -1, 1, 1)
    sd = torch.tensor(n["sd"], device=xs.device, dtype=xs.dtype).view(1, -1, 1, 1)
    xs = torch.nan_to_num((xs - mean) / sd, nan=0.0)
    if zero_risk:
        xs = xs.clone()
        xs[:, 0:1] = 0.0
    if n.get("gpw") is not None and pop_map is not None:
        g = F.interpolate(pop_map.unsqueeze(1).float(), size=xs.shape[-2:], mode="bilinear", align_corners=False)
        pop = torch.clamp(torch.exp(g + n["gpw"]["log_mean_pop"]) - 1e-6, min=0.0)
        xs = torch.cat([xs, (torch.log1p(pop) - n["gpw"]["mean"]) / n["gpw"]["sd"]], dim=1)
    return xs


def censor_zero_blocks(codes: np.ndarray, labels: np.ndarray, times: np.ndarray, censor_codes,
                       share: float, seed: int, until) -> tuple[np.ndarray, dict]:
    """E1 censoring experiment (docs/next_steps.md): mimic positive-only reporting in districts that do
    report zeros. Each (district, calendar year) up to `until` gets one uniform draw from `seed`;
    blocks with draw < `share` lose their zeros (-> NaN) and their positive weeks are flagged
    zero-truncated (negated, as for ARG/COL/PER). The draws do not depend on `share`, so the blocks
    censored at a smaller share are a subset of those at a larger one.

    codes: (T, H, W) or (H, W) zone code per pixel (-1 outside); labels: (T, H, W) float, already
    carrying any earlier truncation flags; times: (T,) datetime64. Returns (labels, counts).
    """
    labels = np.array(labels, copy=True)
    codes_t = np.broadcast_to(codes, labels.shape) if codes.ndim == 2 else codes
    years = pd.DatetimeIndex(times).year.values
    y0 = int(years.min())
    censor_codes = np.unique(np.asarray(list(censor_codes), dtype=np.int64))
    draws = np.random.default_rng(seed).random((censor_codes.size, int(years.max()) - y0 + 1))
    until = np.datetime64(until)
    counts = {"blocks_censored": 0, "zero_pixels_to_nan": 0, "positive_pixels_truncated": 0}
    seen = set()
    for t in np.flatnonzero(np.asarray(times) <= until):
        c = codes_t[t]
        idx = np.searchsorted(censor_codes, np.clip(c, 0, None))
        in_set = (c >= 0) & (idx < censor_codes.size) & (censor_codes[np.minimum(idx, censor_codes.size - 1)] == c)
        if not in_set.any():
            continue
        hit = np.zeros_like(in_set)
        hit[in_set] = draws[idx[in_set], years[t] - y0] < share
        lab = labels[t]
        zero = hit & (lab == 0)
        pos = hit & (lab > 0)
        lab[zero] = np.nan
        lab[pos] = -lab[pos]
        counts["zero_pixels_to_nan"] += int(zero.sum())
        counts["positive_pixels_truncated"] += int(pos.sum())
        for code in np.unique(c[hit]):
            seen.add((int(code), int(years[t])))
    counts["blocks_censored"] = len(seen)
    counts["blocks_eligible"] = int(censor_codes.size * len(np.unique(years[np.asarray(times) <= until])))
    return labels, counts


# Per district-week predictions collected only while cfg["_collect_preds"] is set
# (evaluate_test_period with --dump_test_predictions); empty otherwise.
_PRED_BUFFER: list[dict] = []
_ZONE_CODES: np.ndarray | None = None
# --holdout_train_countries: maps full-cube zone indices (x_cond, offset by +1 into the table) to the
# zone indices the checkpoint was trained with; districts outside the training countries -> -1.
_ZONE_INPUT_LUT: torch.Tensor | None = None

_POISSON_METRIC_KEYS = (
    "mae", "bias", "rmse", "rmsle", "deviance", "log_ratio",
    # per-component loss diagnostics (always 0.0 when the term is disabled)
    "poisson_loss", "pearson_raw", "suppression_raw", "suppression_weighted",
    "pseudo_neg_raw", "pseudo_neg_weighted",
    "mean_pred_low_risk", "mean_pred_high_risk",
    "nb_alpha",  # learned NB2 dispersion (--loss_fn negbin); NaN for Poisson
)


def train_one_epoch(model, compute_loss_fn, train_loader, optimizer, device,
                    data_min, data_max, scaler=None, cfg=None, logger=None, is_ddp=False):
    model.train()
    running_loss = 0.0
    running_recon = 0.0
    running_kl = 0.0
    running_pm = dict.fromkeys(_POISSON_METRIC_KEYS, 0.0)
    n_batches = 0
    n_pm = 0   # batches with valid Poisson metrics
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1) if cfg else 1))
    is_poisson = (cfg.get("loss_fn", "mse") == "poisson") if cfg else False

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx == 0 and logger is not None:
            logger.info("[train_one_epoch] First batch received from DataLoader")
        start = time.time()

        # Synchronize skip decision across DDP ranks.
        skip = (batch is None)
        x_high = x_med = x_static = x_suit = x_cond = x_sm = x_lc = pop_map = x_static_1km = y_batch = valid_mask = None
        add_sm         = (cfg.get("add_sm",         False) if cfg else False)
        add_lc         = (cfg.get("add_lc",         False) if cfg else False)
        add_pop        = (cfg.get("add_pop",        False) if cfg else False)
        add_static_1km = (cfg.get("add_static_1km", False) if cfg else False)
        if not skip:
            items = [b.to(device, non_blocking=True) for b in batch]
            # pop_map is always second-to-last when add_pop is True
            if add_pop:
                pop_map = items[-2]
                items = items[:-2] + [items[-1]]
            # x_static_1km is always at index 3 when present
            if add_static_1km:
                x_static_1km = items[3]
                items = items[:3] + items[4:]
            if add_sm and add_lc:
                x_high, x_med, x_static, x_suit, x_cond, x_sm, x_lc, y_batch = items
            elif add_sm:
                x_high, x_med, x_static, x_suit, x_cond, x_sm, y_batch = items
            elif add_lc:
                x_high, x_med, x_static, x_suit, x_cond, x_lc, y_batch = items
            else:
                x_high, x_med, x_static, x_suit, x_cond, y_batch = items
            if is_poisson:
                # y_batch is [B, num_zones] — zone-level counts from DengueDataset
                valid_mask = None
                if not torch.isfinite(y_batch).any():
                    skip = True
            else:
                y_batch = ensure_bchw_1x86x86(y_batch)
                valid_mask = (~torch.isnan(y_batch)).bool()
                if not valid_mask.any():
                    skip = True
        if is_ddp:
            skip_t = torch.tensor(int(skip), dtype=torch.int32, device=device)
            dist.all_reduce(skip_t, op=dist.ReduceOp.MAX)
            skip = skip_t.item() > 0
        if skip:
            continue

        if not is_poisson:
            y_batch = nan_checks_replace([y_batch], replace_nan=-2.0)[0]
            y_batch = normalize_to_neg_one_one(y_batch, data_min, data_max)

        amp_device = cfg.get("device", "cuda") if cfg else "cuda"
        amp_enabled = cfg.get("amp", True) if cfg else True
        with torch.amp.autocast(enabled=amp_enabled, device_type=amp_device):
            loss, metrics = compute_loss_fn(
                model, x_high, x_med, x_static, x_suit, x_cond, y_batch, valid_mask,
                x_sm=x_sm, x_lc=x_lc, pop_map=pop_map, x_static_1km=x_static_1km,
            )

            if torch.isnan(loss):
                if logger:
                    logger.warning("[train] Loss is NaN, skipping this batch")
                continue

            scaled_loss = loss / grad_accum_steps
            if scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if (batch_idx + 1) % grad_accum_steps == 0:
            max_grad_norm = float(cfg.get("max_grad_norm", 0)) if cfg else 0
            if scaler:
                scaler.unscale_(optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        bs = y_batch.size(0)
        n_batches += bs
        running_loss += loss.item() * bs
        running_recon += metrics["recon"] * bs
        running_kl += metrics["kl"] * bs
        if is_poisson and not math.isnan(metrics.get("mae", float("nan"))):
            for k in _POISSON_METRIC_KEYS:
                running_pm[k] += metrics[k] * bs
            n_pm += bs

        del x_high, x_med, x_static, x_suit, x_cond, x_sm, x_lc, pop_map, y_batch, loss, valid_mask

        cleanup_every = int(cfg.get("memory_cleanup_interval", 0) if cfg else 0)
        if cleanup_every > 0 and (batch_idx + 1) % cleanup_every == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Handle trailing gradients from incomplete accumulation window.
    if n_batches > 0 and (n_batches % grad_accum_steps) != 0:
        max_grad_norm = float(cfg.get("max_grad_norm", 0)) if cfg else 0
        if scaler:
            scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    _nan = float("nan")
    _pm_avg = (
        {k: running_pm[k] / n_pm for k in _POISSON_METRIC_KEYS}
        if n_pm > 0
        else {k: _nan for k in _POISSON_METRIC_KEYS}
    )

    if is_ddp:
        world_size = dist.get_world_size()
        count_tensor = torch.tensor(float(n_batches), device=device)
        dist.all_reduce(count_tensor)
        if count_tensor.item() == 0:
            return {"loss": _nan, "recon": _nan, "kl": _nan, **{k: _nan for k in _POISSON_METRIC_KEYS}}
        scalars = {"loss": running_loss, "recon": running_recon, "kl": running_kl}
        if n_pm > 0:
            scalars.update(running_pm)
        tensors = {k: torch.tensor(v / max(n_batches, 1), device=device) for k, v in scalars.items()}
        for t in tensors.values():
            dist.all_reduce(t)
        out = {k: t.item() / world_size for k, t in tensors.items()}
        for k in _POISSON_METRIC_KEYS:
            if k not in out:
                out[k] = _nan
        return out

    if n_batches == 0:
        return {"loss": _nan, "recon": _nan, "kl": _nan, **{k: _nan for k in _POISSON_METRIC_KEYS}}

    return {
        "loss": running_loss / n_batches,
        "recon": running_recon / n_batches,
        "kl": running_kl / n_batches,
        **_pm_avg,
    }


@torch.inference_mode()
def _population_on_label_grid(gpw_file, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Sums GPWv4 population counts into the cells of the label grid (cell centres lat x lon).

    A tiny uniform floor (1e-3 people per cell) is added so that uninhabited districts fall back
    to an area share instead of being dropped by the coverage rule.
    """
    gpw = xr.open_dataset(gpw_file)
    # Files differ in extra variables (e.g. a scalar spatial_ref) and in a time axis.
    var = "population_count" if "population_count" in gpw else next(
        v for v in gpw.data_vars if {"lat", "lon"} <= set(gpw[v].dims))
    da = gpw[var]
    if "time" in da.dims:
        da = da.isel(time=0)
    da = da.transpose("lat", "lon")
    counts = np.nan_to_num(np.asarray(da.values, dtype=np.float64), nan=0.0)
    g_lat, g_lon = np.asarray(gpw["lat"].values), np.asarray(gpw["lon"].values)
    d_lat, d_lon = lat[1] - lat[0], lon[1] - lon[0]
    i = np.rint((g_lat - lat[0]) / d_lat).astype(np.int64)
    j = np.rint((g_lon - lon[0]) / d_lon).astype(np.int64)
    ok_i, ok_j = (i >= 0) & (i < lat.size), (j >= 0) & (j < lon.size)
    rows = np.zeros((ok_i.sum(), lon.size))
    for k, row in enumerate(np.flatnonzero(ok_i)):        # collapse longitude per GPW row
        rows[k] = np.bincount(j[ok_j], weights=counts[row, ok_j], minlength=lon.size)
    out = np.zeros((lat.size, lon.size))
    np.add.at(out, i[ok_i], rows)                          # then latitude
    return (out + 1e-3).astype(np.float32)


def evaluate_test_period(model, compute_loss_fn, test_dataset, loader_kwargs, metadata_path,
                         device, data_min, data_max, cfg, logger, is_ddp, rank, world_size,
                         out_dir):
    """Loads a saved checkpoint and scores it on the held-out test period (after --val_end).

    The test period is never used for training, early stopping or the LR schedule, so this is
    an independent check of the checkpoint selected on the validation year. Metrics are given
    for the whole period and for each calendar year, and written to <out_dir>/test_metrics.json.
    """
    import json
    from torch.utils.data.distributed import DistributedSampler

    metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
    state = torch.load(metadata["components"]["model_state"], map_location="cpu", weights_only=True)
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(state)

    times = pd.DatetimeIndex(test_dataset.dataset.get_target_times()[test_dataset.indices])
    subsets = {"all": test_dataset}
    for year in sorted(set(times.year)):
        subsets[str(year)] = Subset(test_dataset.dataset,
                                    np.asarray(test_dataset.indices)[np.asarray(times.year == year)])

    results = {"checkpoint": str(metadata_path), "epoch": int(metadata["epoch"])}
    for name, subset in subsets.items():
        kwargs = dict(loader_kwargs, dataset=subset)
        if is_ddp:
            kwargs["sampler"] = DistributedSampler(subset, num_replicas=world_size, rank=rank,
                                                   shuffle=False, drop_last=True)
        dump = cfg.get("dump_test_predictions", False) and name != "all"
        _PRED_BUFFER.clear()
        cfg["_collect_preds"] = dump
        metrics = evaluate_one_epoch(model=model, compute_loss_fn=compute_loss_fn,
                                     loader=DataLoader(**kwargs), device=device,
                                     data_min=data_min, data_max=data_max, desc=f"Test {name}",
                                     cfg=cfg, logger=logger, is_ddp=is_ddp)
        cfg["_collect_preds"] = False
        if dump:
            # One file per rank and year: district-week expected count (lam), label (y), zone
            # index (k-th sorted FAO_GAUL_code, see zone_codes) and the zero-truncation flag.
            parts = {k: np.concatenate([p[k] for p in _PRED_BUFFER]) if _PRED_BUFFER else np.array([])
                     for k in ("lam", "y", "zone_idx", "truncated")}
            np.savez_compressed(Path(out_dir) / f"test_predictions_{name}_rank{rank}.npz",
                                zone_codes=_ZONE_CODES if _ZONE_CODES is not None else np.array([]), **parts)
            _PRED_BUFFER.clear()
        results[name] = {"n_samples": len(subset),
                         **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}}
        if rank == 0:
            parts = [f"{lbl}={metrics.get(k, float('nan')):{fmt}}" for k, fmt, lbl in
                     (("mae", ".2f", "MAE"), ("bias", "+.2f", "Bias"), ("rmse", ".2f", "RMSE"),
                      ("rmsle", ".4f", "RMSLE"), ("log_ratio", ".4f", "LogRatio"))]
            logger.info(f"  Test {name} (n={len(subset)}, epoch {metadata['epoch']}): {', '.join(parts)}")
    if rank == 0:
        out = Path(out_dir) / "test_metrics.json"
        out.write_text(json.dumps(results, indent=2))
        logger.info(f"Test metrics written to {out}")
    return results


def evaluate_one_epoch(model, compute_loss_fn, loader, device, data_min, data_max,
                       desc="Eval", cfg=None, logger=None, is_ddp=False):
    model.eval()
    running_loss = 0.0
    running_recon = 0.0
    running_kl = 0.0
    running_pm = dict.fromkeys(_POISSON_METRIC_KEYS, 0.0)
    n_batches = 0
    n_pm = 0
    is_poisson = (cfg.get("loss_fn", "mse") == "poisson") if cfg else False

    add_sm         = (cfg.get("add_sm",         False) if cfg else False)
    add_lc         = (cfg.get("add_lc",         False) if cfg else False)
    add_pop        = (cfg.get("add_pop",        False) if cfg else False)
    add_static_1km = (cfg.get("add_static_1km", False) if cfg else False)
    for batch_idx, batch in enumerate(loader):
        skip = (batch is None)
        x_high = x_med = x_static = x_suit = x_cond = x_sm = x_lc = pop_map = x_static_1km = y_batch = valid_mask = None
        if not skip:
            items = [b.to(device, non_blocking=True) for b in batch]
            if add_pop:
                pop_map = items[-2]
                items = items[:-2] + [items[-1]]
            if add_static_1km:
                x_static_1km = items[3]
                items = items[:3] + items[4:]
            if add_sm and add_lc:
                x_high, x_med, x_static, x_suit, x_cond, x_sm, x_lc, y_batch = items
            elif add_sm:
                x_high, x_med, x_static, x_suit, x_cond, x_sm, y_batch = items
            elif add_lc:
                x_high, x_med, x_static, x_suit, x_cond, x_lc, y_batch = items
            else:
                x_high, x_med, x_static, x_suit, x_cond, y_batch = items
            if is_poisson:
                valid_mask = None
                if not torch.isfinite(y_batch).any():
                    skip = True
            else:
                y_batch = ensure_bchw_1x86x86(y_batch)
                valid_mask = (~torch.isnan(y_batch)).bool()
                if not valid_mask.any():
                    skip = True
        if is_ddp:
            skip_t = torch.tensor(int(skip), dtype=torch.int32, device=device)
            dist.all_reduce(skip_t, op=dist.ReduceOp.MAX)
            skip = skip_t.item() > 0
        if skip:
            continue

        if not is_poisson:
            y_batch = nan_checks_replace([y_batch], replace_nan=-2.0)[0]
            y_batch = normalize_to_neg_one_one(y_batch, data_min, data_max)

        amp_device = cfg.get("device", "cuda") if cfg else "cuda"
        amp_enabled = cfg.get("amp", True) if cfg else True
        with torch.amp.autocast(enabled=amp_enabled, device_type=amp_device):
            loss, metrics = compute_loss_fn(
                model, x_high, x_med, x_static, x_suit, x_cond, y_batch, valid_mask,
                x_sm=x_sm, x_lc=x_lc, pop_map=pop_map, x_static_1km=x_static_1km,
            )

            if torch.isnan(loss):
                if logger:
                    logger.warning(f"[{desc}] Loss is NaN, skipping this batch")
                continue

        bs = y_batch.size(0)
        n_batches += bs
        running_loss += loss.item() * bs
        running_recon += metrics["recon"] * bs
        running_kl += metrics["kl"] * bs
        if is_poisson and not math.isnan(metrics.get("mae", float("nan"))):
            for k in _POISSON_METRIC_KEYS:
                running_pm[k] += metrics[k] * bs
            n_pm += bs

        del x_high, x_med, x_static, x_suit, x_cond, x_sm, x_lc, pop_map, y_batch, loss, valid_mask

        cleanup_every = int(cfg.get("memory_cleanup_interval", 0) if cfg else 0)
        if cleanup_every > 0 and (batch_idx + 1) % cleanup_every == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _nan = float("nan")
    _pm_avg = (
        {k: running_pm[k] / n_pm for k in _POISSON_METRIC_KEYS}
        if n_pm > 0
        else {k: _nan for k in _POISSON_METRIC_KEYS}
    )

    if is_ddp:
        world_size = dist.get_world_size()
        count_tensor = torch.tensor(float(n_batches), device=device)
        dist.all_reduce(count_tensor)
        if count_tensor.item() == 0:
            return {"loss": _nan, "recon": _nan, "kl": _nan, **{k: _nan for k in _POISSON_METRIC_KEYS}}
        scalars = {"loss": running_loss, "recon": running_recon, "kl": running_kl}
        if n_pm > 0:
            scalars.update(running_pm)
        tensors = {k: torch.tensor(v / max(n_batches, 1), device=device) for k, v in scalars.items()}
        for t in tensors.values():
            dist.all_reduce(t)
        out = {k: t.item() / world_size for k, t in tensors.items()}
        for k in _POISSON_METRIC_KEYS:
            if k not in out:
                out[k] = _nan
        return out

    if n_batches == 0:
        return {"loss": _nan, "recon": _nan, "kl": _nan, **{k: _nan for k in _POISSON_METRIC_KEYS}}

    return {
        "loss":  running_loss  / n_batches,
        "recon": running_recon / n_batches,
        "kl":    running_kl    / n_batches,
        **_pm_avg,
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------


def main(config: dict | None = None):
    default_config = {
        # --- shared ---
        "model": "vae",
        "batch_size": 1,
        "train_split": 0.8,
        "num_workers": 4,
        "num_epochs": 100,
        "learning_rate": 1e-3,
        "patience": 5,
        "amp": True,
        "grad_accum_steps": 1,
        "memory_cleanup_interval": 100,
        "save_dir": ROOT_DIR / "checkpoints",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "loss_fn": "mse",
        "ddp": False,
        "snapshot_every": 5,
        # --- VAE-specific ---
        "beta_kl": 0.01,
        "use_kl": False,
        "latent_channels": 4,
        "block_out_channels": (64, 128, 256),
        "layers_per_block": 2,
        "norm_num_groups": 32,
        # --- transformer-specific ---
        "med_in_ch": 18,
        "era5_temporal_encoder": DEFAULT_ERA5_TEMPORAL_ENCODER,
        "era5_complete_weeks": False,
        "swin_model": "swin_tiny_patch4_window7_224.ms_in1k",
        "use_titok": False,
        "titok_backbone": "vit_base_patch16_224.mae",
        "titok_num_latent_tokens": 32,
        # --- soil moisture ---
        "add_sm": False,
        "sm_data_path": None,
        # --- land cover ---
        "add_lc": True,
        "lc_data_path": None,
        # --- GPWv4 population exposure (Poisson loss only) ---
        "gpw_path": None,
        "add_pop": False,
        "normalize_gpw_exposure": False,
        # --- Risk raster spatial prior (Poisson loss only) ---
        "risk_prior_weight": 0.0,
        "risk_kl_weight": 0.0,
        "suppression_weight": 0.0,
        "suppression_gamma": 2.0,
        "use_zone_confidence": False,
        # --- Pseudo-negative loss (Poisson loss only) ---
        "pseudo_neg_weight": 0.0,
        "pseudo_neg_conf_threshold": 0.5,
        "pseudo_neg_gamma": 2.0,
        # --- Admin2 embedding regularisation ---
        "zone_embed_dim": 64,
        "zone_dropout": 0.3,
        "zone_mask_prob": 0.0,
        "zone_weight_decay": 1e-2,
        "embed_anneal_epochs": 0,
        "embed_anneal_min": 0.1,
    }
    if config:
        default_config.update(config)
    cfg = default_config
    # Input lags (0 = behaviour of all runs before 2026-12-21); parsed once, used below
    viirs_lag_months = int(cfg.get("viirs_lag_months") or 0)
    lc_lag_years = int(cfg.get("lc_lag_years") or 0)

    from torch.utils.data.distributed import DistributedSampler

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = cfg.get("ddp", False) and world_size > 1

    if is_ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            timeout=timedelta(hours=2),
        )
        rank = dist.get_rank()
        print(f"Initialized DDP: world_size={world_size}, local_rank={local_rank}, global_rank={rank}")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(cfg["device"])
        local_rank = 0
        rank = 0

    if cfg.get("seed") is not None:
        # Same seed on every rank: model init must match across ranks (DDP also broadcasts rank 0's
        # weights), and DistributedSampler already gives each rank its own shard of the seeded order.
        import random as _random
        _seed = int(cfg["seed"])
        _random.seed(_seed)
        np.random.seed(_seed)
        torch.manual_seed(_seed)
        torch.cuda.manual_seed_all(_seed)

    base_dir = Path(cfg.get("save_dir", ROOT_DIR / "checkpoints"))
    if rank == 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Include PBS job ID (or a random suffix) to prevent collisions when
        # multiple jobs start at the same second on a shared filesystem.
        job_id = os.environ.get("PBS_JOBID", "").split(".")[0]
        suffix = f"_{job_id}" if job_id else f"_{os.getpid()}"
        run_name = [f"run_{timestamp}{suffix}"]
    else:
        run_name = [None]
    if is_ddp:
        dist.broadcast_object_list(run_name, src=0)
    run_dir = base_dir / run_name[0]

    for d in [run_dir / "checkpoints", run_dir / "logs", run_dir / "plots"]:
        d.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    plot_dir = run_dir / "plots"

    if rank == 0:
        logger = init_logging(log_file=log_dir / "training.log", verbose=False)
        logger.info(f"Starting {cfg['model'].upper()} training run at {timestamp}")
        logger.info(f"Run directory: {run_dir}")
        if is_ddp:
            logger.info(f"Using DDP: device={device}, world_size={world_size}, local_rank={local_rank}")
        else:
            logger.info(f"Using single GPU/CPU: device={device}")
    else:
        logger = None

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    viirs_data_path = DATA_PATH / "modis" / "VIIRS_nightlight"
    if cfg.get("viirs_path"):
        # Several folders allowed (comma-separated): torchgeo mosaics files of the same month by bounds.
        viirs_data_path = [Path(p.strip()) for p in str(cfg["viirs_path"]).split(",") if p.strip()]
    era5_path = Path(cfg["era5_path"]) if cfg.get("era5_path") else DATA_PATH / "ERA5" / "Latin_america"
    risk_raster_path = DATA_PATH / "riskmaps" / "DEN_riskmap_wmean_masked.tif"
    admin_path = Path(cfg["admin_path"]) if cfg.get("admin_path") else DATA_PATH / "dengue_cases"

    start_date = cfg.get("start_date") or "2012-01-01"
    end_date   = cfg.get("end_date")   or "2023-12-31"

    # Soil moisture is only available 2016-2022 — restrict window when enabled
    if cfg.get("add_sm", False):
        start_date = max(start_date, "2016-01-01")
        end_date   = min(end_date,   "2022-12-31")

    ds_cases = (
        xr.open_mfdataset(os.path.join(admin_path, "*.nc"))
        .sel(time=slice(start_date, end_date))
        .chunk(chunks={"time": 1})
    )

    # Optional country filter (e.g. "Brazil,Peru" to hold out Colombia/Argentina
    # entirely). A bbox restriction alone does NOT work here — Colombia's
    # territory falls almost entirely inside a Brazil+Peru bounding box, so
    # this masks by FAO_GAUL_code identity instead. The dengue_admin2_cases_*.nc
    # rasters' FAO_GAUL_code values do NOT match data/shapefiles/GAUL_2024.zip's
    # gaul2_code scheme (different GAUL vintage, verified 0% overlap) — the
    # correct source is data/Spatial_extract_V1_3.csv, which carries
    # FAO_GAUL_code directly alongside adm_0_name (verified ~4056/4057 zones
    # match). Masking sets FAO_GAUL_code to -1 (the existing "out-of-zone"
    # sentinel, see DengueDataset.__getitem__'s `pos = zm >= 0` filtering) so
    # excluded pixels are treated exactly like ocean/no-data everywhere
    # downstream (zone conditioning, zone counting, loss masking) — not just
    # dengue_total masked to NaN, which alone would leave the model still
    # forming zone-embeddings for the excluded countries' admin2 units.
    # Country of every zone code, from the cube's own GAUL codes (zone_country.csv, written
    # next to the cube). OpenDengue's code list matched only ~97% of the rebuilt cube's codes.
    zone_country = None
    countries_filter = cfg.get("countries")
    records_only = [c.strip().upper() for c in (cfg.get("records_only_countries") or "").split(",") if c.strip()]
    if countries_filter or records_only:
        zc_path = Path(cfg.get("zone_country_csv") or admin_path / "zone_country.csv")
        zone_country = pd.read_csv(zc_path)
        zone_country["country_name"] = zone_country["country_name"].str.upper()

    if countries_filter:
        countries_filter = [c.strip().upper() for c in countries_filter.split(",") if c.strip()]
        allowed_codes = set(zone_country.loc[zone_country["country_name"].isin(countries_filter), "zone"].astype(int))
        if not allowed_codes:
            raise ValueError(f"No zone codes for countries={countries_filter} in zone_country.csv")
        gaul_vals = ds_cases["FAO_GAUL_code"]
        keep_mask = gaul_vals.isin(list(allowed_codes))
        n_before = int((gaul_vals.isel(time=0).values >= 0).sum())
        ds_cases["FAO_GAUL_code"] = gaul_vals.where(keep_mask, -1)
        ds_cases["dengue_total"] = ds_cases["dengue_total"].where(keep_mask)
        n_after = int((ds_cases["FAO_GAUL_code"].isel(time=0).values >= 0).sum())
        if rank == 0:
            logger.info(
                f"Country filter {countries_filter}: {len(allowed_codes)} allowed zone codes, "
                f"{n_after}/{n_before} zone pixels retained (rest set to -1/NaN, i.e. out-of-zone)"
            )

    # Countries whose source lists only weeks with cases (Argentina's national file): their zeros
    # were imputed when the cube was built, so they are set back to missing (NaN) here.
    if records_only:
        codes = zone_country.loc[zone_country["country_name"].isin(records_only), "zone"].astype(int).tolist()
        imputed = ds_cases["FAO_GAUL_code"].isin(codes) & (ds_cases["dengue_total"] == 0)
        ds_cases["dengue_total"] = ds_cases["dengue_total"].where(~imputed)
        if rank == 0:
            logger.info(f"Records-only countries {records_only}: zero labels set to NaN "
                        f"({len(codes)} zone codes)")

    # Pseudo-negatives: (zone, month) pairs flagged as climatically/structurally implausible for
    # dengue get label 0 where no report exists (NaN). Real reports are never touched. Applied
    # after the records-only step (so Argentina's imputed zeros stay removed) and only up to
    # --pseudo_neg_until (default --train_end), so validation and test keep reported data only.
    pn_csvs = [p.strip() for p in (cfg.get("pseudo_neg_csvs") or "").split(",") if p.strip()]
    if pn_csvs:
        pn = pd.concat([pd.read_csv(p) for p in pn_csvs], ignore_index=True)
        pn = pn[pn["pseudo_neg_confidence"] >= cfg.get("pseudo_neg_min_conf", 0.5)]
        until = np.datetime64(cfg.get("pseudo_neg_until") or cfg.get("train_end") or "2262-01-01")
        times = pd.DatetimeIndex(ds_cases["time"].values)
        codes = np.asarray(ds_cases["FAO_GAUL_code"].values)
        labels = np.array(ds_cases["dengue_total"].values, copy=True)
        # Lookup table flagged[year-month row, zone column]. Row 0 = "no month" (times after
        # --pseudo_neg_until); row 1 + 12*(year - y0) + (month - 1) otherwise. Tables with a "year"
        # column flag that year-month only; tables without one flag the calendar month in every year
        # (the original behaviour). Zone codes are compacted; column -1 is a never-flagged dummy.
        y0, y1 = int(times.year.min()), int(times.year.max())
        if "year" not in pn.columns:
            pn = pn.assign(year=np.nan)
        calendar = pn["year"].isna()
        pn = pd.concat([pn[~calendar]] + [pn[calendar].assign(year=y) for y in range(y0, y1 + 1)],
                       ignore_index=True)
        pn = pn[pn["year"].between(y0, y1)]
        zone_ids = np.unique(np.concatenate([codes[codes >= 0].ravel(), pn["zone_code"].astype(np.int64).values]))
        flagged = np.zeros((1 + 12 * (y1 - y0 + 1), zone_ids.size + 1), dtype=bool)
        pn_rows = 1 + 12 * (pn["year"].astype(int).values - y0) + pn["month"].astype(int).values - 1
        flagged[pn_rows, np.searchsorted(zone_ids, pn["zone_code"].astype(np.int64).values)] = True
        month_idx = np.where(times.values <= until, 1 + 12 * (times.year - y0) + times.month - 1, 0)
        code_col = np.where(codes >= 0, np.searchsorted(zone_ids, np.clip(codes, 0, None)), zone_ids.size)
        inject = flagged[month_idx[:, None, None], code_col] & (codes >= 0) & np.isnan(labels)
        labels[inject] = 0.0
        ds_cases["dengue_total"] = (ds_cases["dengue_total"].dims, labels)
        if rank == 0:
            logger.info(f"Pseudo-negatives from {len(pn_csvs)} file(s): {len(pn)} (zone, month) pairs "
                        f"with confidence >= {cfg.get('pseudo_neg_min_conf', 0.5)}, up to {until}; "
                        f"{int(inject.sum())} NaN label pixels set to 0")

    # Positive-only reporting: these observations exist only because cases were > 0, so they get
    # a zero-truncated Poisson likelihood. The flag travels with the label as a negative sign
    # (counts are >= 0, zeros are never flagged); compute_loss_fn restores |y|.
    trunc_countries = [c.strip().upper() for c in (cfg.get("truncated_countries") or "").split(",") if c.strip()]
    trunc_from = [t.strip() for t in (cfg.get("truncated_from") or "").split(",") if t.strip()]
    if trunc_countries or trunc_from:
        if zone_country is None:
            zc_path = Path(cfg.get("zone_country_csv") or admin_path / "zone_country.csv")
            zone_country = pd.read_csv(zc_path)
            zone_country["country_name"] = zone_country["country_name"].str.upper()
        def _codes(names):
            return zone_country.loc[zone_country["country_name"].isin(names), "zone"].astype(int).tolist()
        flag = ds_cases["FAO_GAUL_code"].isin(_codes(trunc_countries)) if trunc_countries else False
        for item in trunc_from:
            country, date = item.split(":")
            flag = flag | (ds_cases["FAO_GAUL_code"].isin(_codes([country.upper()]))
                           & (ds_cases["time"] >= np.datetime64(date)))
        ds_cases["dengue_total"] = xr.where(flag & (ds_cases["dengue_total"] > 0),
                                            -ds_cases["dengue_total"], ds_cases["dengue_total"])
        if rank == 0:
            logger.info(f"Zero-truncated likelihood for {trunc_countries} and {trunc_from}")
        if cfg.get("drop_truncated_until") and not cfg.get("test_only", False):
            # V1.4 ladder step 2 (real zeros only): positive-only labels up to this date (training and
            # validation) are removed, so the run learns from complete weekly panels only. Test untouched.
            until = np.datetime64(cfg["drop_truncated_until"])
            drop = (ds_cases["dengue_total"] < 0) & (ds_cases["time"] <= until)
            ds_cases["dengue_total"] = ds_cases["dengue_total"].where(~drop)
            if rank == 0:
                logger.info(f"Positive-only labels up to {until} removed: {int(drop.sum())} label pixels")

    # E2 region hold-out (docs/next_steps.md): districts listed in --exclude_zones_csv leave training and
    # validation exactly like countries outside --countries (code -1, label NaN). Not applied with
    # --test_only, where the same file instead marks them as unseen in the hold-out LUT below.
    exclude_codes = None
    if cfg.get("exclude_zones_csv"):
        exclude_codes = pd.read_csv(cfg["exclude_zones_csv"])["zone"].astype(np.int64).values
        if not cfg.get("test_only", False):
            drop = ds_cases["FAO_GAUL_code"].isin(exclude_codes)
            ds_cases["FAO_GAUL_code"] = ds_cases["FAO_GAUL_code"].where(~drop, -1)
            ds_cases["dengue_total"] = ds_cases["dengue_total"].where(~drop)
            if rank == 0:
                logger.info(f"Excluded {len(exclude_codes)} zone codes from {cfg['exclude_zones_csv']} "
                            f"(set to -1/NaN for training and validation)")

    # E1 censoring (docs/next_steps.md): positive-only reporting imposed on district-year blocks that do
    # report zeros, up to --censor_until (default --val_end), so test labels keep their zeros.
    if cfg.get("censor_zero_share") is not None and not cfg.get("test_only", False):
        if zone_country is None:
            zone_country = pd.read_csv(Path(cfg.get("zone_country_csv") or admin_path / "zone_country.csv"))
            zone_country["country_name"] = zone_country["country_name"].str.upper()
        cnames = [c.strip().upper() for c in (cfg.get("censor_countries") or "BRAZIL").split(",") if c.strip()]
        ccodes = zone_country.loc[zone_country["country_name"].isin(cnames), "zone"].astype(np.int64).values
        until = cfg.get("censor_until") or cfg.get("val_end")
        new_labels, counts = censor_zero_blocks(np.asarray(ds_cases["FAO_GAUL_code"].values),
                                                np.asarray(ds_cases["dengue_total"].values, dtype=np.float32),
                                                np.asarray(ds_cases["time"].values), ccodes,
                                                float(cfg["censor_zero_share"]), int(cfg.get("censor_seed", 0)), until)
        ds_cases["dengue_total"] = (ds_cases["dengue_total"].dims, new_labels)
        if rank == 0:
            logger.info(f"Censoring {cnames} share={cfg['censor_zero_share']} seed={cfg.get('censor_seed', 0)} "
                        f"until={until}: {counts}")

    num_zones = len(np.unique(ds_cases["FAO_GAUL_code"].values))

    # Materialise to pure-numpy before any fork() to avoid dask/HDF5 deadlocks.
    ds_cases.load()
    _dc_vars = {v: (ds_cases[v].dims, np.asarray(ds_cases[v].values)) for v in ds_cases.data_vars}
    _dc_coords = {c: np.asarray(ds_cases.coords[c].values) for c in ds_cases.coords}
    ds_cases = xr.Dataset(_dc_vars, _dc_coords)

    y = XarraySpatioTemporalDataset(ds_cases, variables=["dengue_total"], T_max=1)
    x_spatial = XarraySpatioTemporalDataset(ds_cases, variables=["FAO_GAUL_code"], T_max=1)

    coverage_pop, zone_pop_total = None, None
    coverage_min = cfg.get("coverage_min", 0.5)
    if cfg.get("coverage_gpw_file"):
        pop2d = _population_on_label_grid(cfg["coverage_gpw_file"],
                                          ds_cases["lat"].values, ds_cases["lon"].values)
        zones_t0 = np.asarray(x_spatial.ds["FAO_GAUL_code"].isel(time=0).values)
        inside = zones_t0 >= 0
        zone_pop_total = np.bincount(zones_t0[inside], weights=pop2d[inside],
                                     minlength=x_spatial.num_zones).astype(np.float32)
        # Static grid broadcast over time without copying, so it slices exactly like the labels.
        pop_t = np.broadcast_to(pop2d.astype(np.float32), ds_cases["dengue_total"].shape)
        coverage_pop = XarraySpatioTemporalDataset(
            xr.Dataset({"pop": (ds_cases["dengue_total"].dims, pop_t)},
                       coords={c: ds_cases.coords[c] for c in ds_cases["dengue_total"].dims}),
            variables=["pop"], T_max=1)
        if cfg.get("coverage_min_admin1") is not None:
            # Admin1 zones (departments/states, zone_country.csv level == Admin1) span several patches,
            # so few patches hold half of their population: they get their own threshold.
            cfg["zone_country_path"] = str(Path(cfg.get("zone_country_csv") or admin_path / "zone_country.csv"))
            zc_lvl = pd.read_csv(cfg["zone_country_path"])
            if "level" not in zc_lvl.columns:
                raise ValueError("--coverage_min_admin1 needs a 'level' column in zone_country.csv")
            a1 = zc_lvl.loc[zc_lvl["level"] == "Admin1", "zone"].astype(np.int64).values
            lut = np.asarray(x_spatial.zone_remap)
            a1 = a1[(a1 >= 0) & (a1 < lut.size)]
            ids = lut[a1]
            ids = ids[ids >= 0]
            coverage_min = np.full(x_spatial.num_zones, float(cfg.get("coverage_min", 0.5)), np.float32)
            coverage_min[ids] = float(cfg["coverage_min_admin1"])
            coverage_min = torch.from_numpy(coverage_min)
            if rank == 0:
                logger.info(f"Admin1 zones: {ids.size}, coverage_min {cfg['coverage_min_admin1']} "
                            f"(Admin2 {cfg.get('coverage_min', 0.5)})")
        if rank == 0:
            logger.info(f"Partial-district correction from {cfg['coverage_gpw_file']}: "
                        f"population share in patch >= {cfg.get('coverage_min', 0.5)}, "
                        f"{int((zone_pop_total > 1).sum())}/{x_spatial.num_zones} zones populated")
    shared_cache_dir = base_dir / "dataset_cache"
    shared_cache_dir.mkdir(parents=True, exist_ok=True)

    # ERA5 weekly cache — rank 0 precomputes, others wait.
    if is_ddp and rank != 0:
        dist.barrier()

    # The weekly cache belongs to one ERA5 folder: another --era5_path gets its own cache directory.
    era5_cache_dir = (shared_cache_dir / f"era5_{hashlib.md5(str(era5_path).encode()).hexdigest()[:8]}"
                      if cfg.get("era5_path") else shared_cache_dir)
    era5_cache_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        weekly_zarr = era5_cache_dir / "era5_weekly.zarr"
        if not weekly_zarr.exists():
            logger.info("ERA5 weekly cache not found — precomputing (runs once, ~20–40 min)...")
            _era5_tmp = ERA5Daily(era5_path, T_max=63, min_date=start_date, max_date=end_date)
            _era5_tmp.precompute_weekly_cache(era5_cache_dir)

    if is_ddp and rank == 0:
        dist.barrier()

    era5 = ERA5Daily(
        era5_path, T_max=63, min_date=start_date, max_date=end_date,
        weekly_cache_dir=era5_cache_dir,
        complete_weeks=cfg["era5_complete_weeks"] or (
            cfg["model"] == "transformer" and cfg["era5_temporal_encoder"] == "mamba2"
        ),
    )

    viirs = VIIRSData(viirs_data_path, min_date=start_date, max_date=end_date)
    risk_layer = StaticLayer(risk_raster_path, nodata=-3.3999999521443642e+38)
    fao_path = cfg.get("fao_path", None)
    if fao_path in (None, "", "none", "None"):
        fao_path = None
    if fao_path is not None:
        from pathlib import Path as _Path
        _fao = _Path(fao_path)
        elev_layer  = TerrainLayer(_fao / "elevation.tif")
        slope_layer = TerrainLayer(_fao / "slope_mean.tif")
        static = MultiStaticLayer([risk_layer, elev_layer, slope_layer])
        cfg["static_in_ch"] = 3
        if rank == 0:
            logger.info(f"FAO terrain loaded from {fao_path} (elevation + slope_mean, static_in_ch=3)")
    else:
        static = risk_layer
        cfg["static_in_ch"] = 1
    if cfg.get("travel_time_path"):
        raise ValueError(
            "--travel_time_path (dedicated 1km branch) is not wired into training.py; "
            "use --travel_time_static_path to add travel time as a static channel instead."
        )
    travel_time_static_path = cfg.get("travel_time_static_path")
    if travel_time_static_path:
        if fao_path is None:
            raise ValueError("--travel_time_static_path requires --fao_path (channel order risk, elev, slope, travel)")
        static = MultiStaticLayer(static.layers + [TerrainLayer(travel_time_static_path)])
        cfg["static_in_ch"] += 1
        if rank == 0:
            logger.info(f"Travel time (log1p min) appended as static channel from {travel_time_static_path} "
                        f"(static_in_ch={cfg['static_in_ch']})")
    surveillance_static_path = cfg.get("surveillance_static_path")
    if surveillance_static_path:
        if fao_path is None:
            raise ValueError("--surveillance_static_path requires --fao_path "
                             "(channel order risk, elev, slope[, travel], surveillance)")
        static = MultiStaticLayer(static.layers + [TerrainLayer(surveillance_static_path)])
        cfg["static_in_ch"] += 1
        if rank == 0:
            logger.info(f"Surveillance capacity appended as static channel from {surveillance_static_path} "
                        f"(static_in_ch={cfg['static_in_ch']})")
    if cfg.get("use_gpw_static", False):
        cfg["static_in_ch"] += 1
        if rank == 0:
            logger.info(f"use_gpw_static: GPW log-population appended as extra static channel (static_in_ch={cfg['static_in_ch']})")

    soil_moisture = None
    if cfg.get("add_sm", False):
        sm_path = cfg.get("sm_data_path")
        if not sm_path:
            raise ValueError("--sm_data_path is required when --add_sm is set")
        soil_moisture = SoilMoistureData(
            sm_path, min_date=start_date, max_date=end_date,
            cache_dir=shared_cache_dir,
        )
        if rank == 0:
            logger.info(f"SoilMoistureData loaded from {sm_path}")

    land_cover = None
    if cfg.get("add_lc", False):
        lc_path = cfg.get("lc_data_path")
        if not lc_path:
            raise ValueError("--lc_data_path is required when --add_lc is set")
        land_cover = LandCoverData(lc_path, north_up=bool(cfg.get("lc_north_up", False)),
                                   causal_years=lc_lag_years > 0)
        if rank == 0:
            logger.info(f"LandCoverData loaded from {lc_path}")

    population = None
    gpw_path = cfg.get("gpw_path", None)
    if gpw_path is not None and cfg.get("loss_fn", "mse") == "poisson":
        L = int(cfg.get("label_cells") or 86)
        population = GPWv4Population(gpw_path, target_size=(L, L))
        cfg["add_pop"] = True
        if rank == 0:
            logger.info(f"GPWv4Population loaded from {gpw_path} (exposure-only, not a model input)")

    global _STATIC_NORM
    _STATIC_NORM = None
    if cfg.get("normalize_static", False):
        # Channel order as built above: risk, [elevation, slope], [travel], [surveillance].
        paths = []
        if fao_path is not None:
            paths += [Path(fao_path) / "elevation.tif", Path(fao_path) / "slope_mean.tif"]
        if cfg.get("travel_time_static_path"):
            paths.append(cfg["travel_time_static_path"])
        if cfg.get("surveillance_static_path"):
            paths.append(cfg["surveillance_static_path"])
        south, west, north, east = _study_box(cfg)
        stats = [_raster_stats(p, (west, south, east, north)) for p in paths]
        names = [Path(str(p)).stem for p in paths]
        only = cfg.get("normalize_static_only")
        keep = set(c.strip() for c in only.split(",")) if only else set(names)
        unknown = keep - set(names)
        if unknown:
            raise ValueError(f"--normalize_static_only: unknown channels {sorted(unknown)}; available {names}")
        # Channels outside --normalize_static_only get mean 0 / SD 1, i.e. stay raw.
        norm = {"mean": [0.0] + [m if n in keep else 0.0 for n, (m, _) in zip(names, stats)],
                "sd": [1.0] + [max(s, 1e-6) if n in keep else 1.0 for n, (_, s) in zip(names, stats)],
                "channels": ["risk"] + names, "standardised": sorted(keep), "gpw": None}
        if cfg.get("use_gpw_static", False):
            if population is None:
                raise ValueError("--use_gpw_static needs --gpw_path (and --loss_fn poisson/negbin)")
            ref = population._cache[population._available_epochs[-1]]["arr"]
            lp = np.log1p(np.clip(ref, 0, None).astype(np.float64))
            norm["gpw"] = {"mean": float(lp.mean()), "sd": float(max(lp.std(), 1e-6)),
                           "log_mean_pop": float(population._log_mean_pop)}
        if len(norm["mean"]) + int(norm["gpw"] is not None) != cfg["static_in_ch"]:
            raise RuntimeError(f"--normalize_static: {norm['channels']} (+gpw) does not match "
                               f"static_in_ch={cfg['static_in_ch']}")
        _STATIC_NORM = norm
        cfg["static_norm"] = norm
        if rank == 0:
            logger.info(f"--normalize_static: {json.dumps(norm)}")

    # Aedes suitability branch (mandatory in DenguePredictor, but previously fed
    # constant zeros — main() never built a `suitability=` object for DengueDataset).
    # Computed once from raw ERA5 (t2m, d2m, tp, swvl1) into a small monthly cache,
    # same rank-0-computes/others-wait pattern as the ERA5 weekly cache above.
    suitability_nc = shared_cache_dir / "aedes_suitability_monthly.nc"
    if not cfg.get("disable_suitability", False):
        if is_ddp and rank != 0:
            dist.barrier()

        if rank == 0 and not suitability_nc.exists():
            logger.info("Aedes suitability cache not found — computing (monthly, runs once)...")
            _suit_files = sorted(Path(era5_path).glob("era5land_latin_america*.nc"))
            if not _suit_files:
                raise RuntimeError(f"No ERA5 files found at {era5_path} for suitability computation")
            _ds_suit_raw = xr.open_mfdataset([str(f) for f in _suit_files], combine="by_coords")
            # Raw ERA5-Land files use 'valid_time', not 'time' — normalise before slicing
            # (matches ERA5Daily._normalize_coords, which can't be reused here directly
            # since it's an instance method tied to the weekly-cache-loading code path).
            _time_dim = next((c for c in ("time", "valid_time", "date") if c in _ds_suit_raw.coords), None)
            if _time_dim is None:
                raise RuntimeError(f"No recognised time coordinate in ERA5 files at {era5_path}")
            if _time_dim != "time":
                _ds_suit_raw = _ds_suit_raw.rename({_time_dim: "time"})
            _ds_suit_raw = _ds_suit_raw.chunk({"time": 63}).sel(time=slice(start_date, end_date))
            _suit_da = from_era5_dataset(_ds_suit_raw, lag_months=cfg.get("suitability_lag_months", 0))
            _suit_da.load()
            _suit_da.to_dataset(name="aedes_suitability").to_netcdf(suitability_nc)
            logger.info(
                f"Aedes suitability cache written to {suitability_nc} "
                f"(formulation={_suit_da.attrs.get('formulation')})"
            )

        if is_ddp and rank == 0:
            dist.barrier()

        _ds_suit = xr.open_dataset(suitability_nc).sel(time=slice(start_date, end_date))
        _ds_suit.load()
        suitability_ds = xr.Dataset(
            {v: (_ds_suit[v].dims, np.asarray(_ds_suit[v].values)) for v in _ds_suit.data_vars},
            coords={c: np.asarray(_ds_suit.coords[c].values) for c in _ds_suit.coords},
        )
        suitability = XarraySpatioTemporalDataset(suitability_ds, variables=["aedes_suitability"], T_max=1)
        if rank == 0:
            logger.info(f"Aedes suitability wired in from cache {suitability_nc}")
    else:
        suitability = None
        if rank == 0:
            logger.info("Aedes suitability disabled via cfg['disable_suitability'] — suit branch gets zeros")

    # DengueDataset patch cache — rank 0 computes, others wait.
    if is_ddp and rank != 0:
        dist.barrier()

    full_dataset = DengueDataset(
        viirs, era5, static, x_spatial, y,
        bbox=_study_box(cfg),
        skip_era5_bounds=True,
        cache_dir=shared_cache_dir,
        cache_tag=hashlib.md5(json.dumps([str(admin_path), cfg.get("countries"),
                                          cfg.get("records_only_countries"),
                                          cfg.get("patch_selection", "labels")]
                                         + ([cfg["sampler_stride"]] if cfg.get("sampler_stride") else [])
                                         + ([cfg["label_cells"]] if (cfg.get("label_cells") or 86) != 86 else [])
                                         + ([cfg["coverage_threshold"]] if cfg.get("coverage_threshold") is not None else [])
                                         + ([cfg["bbox"]] if cfg.get("bbox") else [])
                                         + ([cfg["drop_truncated_until"]]
                                            if cfg.get("drop_truncated_until") and not cfg.get("test_only") else [])
                                         + ([cfg.get("pseudo_neg_csvs"), cfg.get("pseudo_neg_min_conf"),
                                             cfg.get("pseudo_neg_until") or cfg.get("train_end")]
                                            if cfg.get("pseudo_neg_csvs") else [])
                                         # E1/E2 change which labels exist, hence patch selection.
                                         + ([cfg.get("exclude_zones_csv")]
                                            if cfg.get("exclude_zones_csv") and not cfg.get("test_only") else [])
                                         + ([cfg.get("censor_zero_share"), cfg.get("censor_seed", 0),
                                             cfg.get("censor_countries"), cfg.get("censor_until") or cfg.get("val_end")]
                                            if cfg.get("censor_zero_share") is not None
                                            and not cfg.get("test_only") else [])
                                         ).encode()).hexdigest()[:8],
        patch_selection=cfg.get("patch_selection", "labels"),
        # 2026-12-15: --coverage_threshold lowers the 30% study-district share for coverage dumps only,
        # so mostly-sea coastal tiles (Sao Paulo: 0.30) are not dropped. Training keeps 0.3.
        **({"y_valid_threshold": cfg["coverage_threshold"]}
           if cfg.get("coverage_threshold") is not None and cfg.get("patch_selection") == "coverage" else {}),
        sampler_stride=cfg.get("sampler_stride"),
        label_cells=int(cfg.get("label_cells") or 86),
        coverage_pop=coverage_pop,
        zone_pop_total=zone_pop_total,
        coverage_min=coverage_min,
        num_zones=num_zones,
        loss_fn=cfg.get("loss_fn", "mse"),
        soil_moisture=soil_moisture,
        land_cover=land_cover,
        population=population,
        suitability=suitability,
        zero_viirs=cfg.get("zero_viirs", False),
        viirs_lag_months=viirs_lag_months,
        lc_lag_years=lc_lag_years,
    )

    if is_ddp and rank == 0:
        dist.barrier()

    if rank == 0:
        logger.info(f"Full dataset size: {len(full_dataset)}")
        logger.info(f"Input lags: VIIRS {viirs_lag_months} month(s), land cover {lc_lag_years} year(s)")

    train_end = cfg.get("train_end")
    val_end   = cfg.get("val_end")

    if train_end and val_end:
        train_dataset, val_dataset, test_dataset = temporal_split(
            full_dataset,
            pd.Timestamp(train_end),
            pd.Timestamp(val_end),
        )
        if rank == 0:
            logger.info(
                f"Temporal split: train≤{train_end} ({len(train_dataset)} samples), "
                f"val {train_end}–{val_end} ({len(val_dataset)} samples), "
                f"test>{val_end} ({len(test_dataset)} samples)"
            )
    else:
        train_size = int(cfg["train_split"] * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        test_dataset = None
        if rank == 0:
            logger.info(f"Random split: train={train_size}, val={val_size}")

    def _worker_init_fn(worker_id):
        torch.set_num_threads(1)
        os.environ['GDAL_CACHEMAX'] = '256'
        try:
            from osgeo import gdal
            gdal.SetCacheMax(256 * 1024 * 1024)
        except Exception:
            pass
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return
        ds = worker_info.dataset
        if hasattr(ds, 'dataset'):
            ds = ds.dataset
        for attr in ('viirs', 'static'):
            old = getattr(ds, attr, None)
            if old is None or not hasattr(old, 'paths'):
                continue
            try:
                setattr(ds, attr, old.__class__(paths=old.paths, crs=old.crs, res=old.res))
            except Exception:
                pass

    train_loader_kwargs = dict(
        dataset=train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=(not is_ddp),
        collate_fn=collate_skip_none,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init_fn if cfg["num_workers"] > 0 else None,
    )
    val_loader_kwargs = dict(
        dataset=val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collate_skip_none,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init_fn if cfg["num_workers"] > 0 else None,
    )
    if cfg["num_workers"] > 0:
        train_loader_kwargs["persistent_workers"] = False
        val_loader_kwargs["persistent_workers"] = False

    if is_ddp:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True,
            # --seed also varies the data order; without it the sampler's default seed 0 is kept,
            # so every unseeded run so far saw the same order and differed only in initialisation.
            seed=int(cfg["seed"]) if cfg.get("seed") is not None else 0,
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
        )
        train_loader_kwargs["sampler"] = train_sampler
        val_loader_kwargs["sampler"] = val_sampler
        del train_loader_kwargs["shuffle"]

    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)

    if rank == 0:
        logger.info(f"DataLoader: num_workers={cfg['num_workers']}, batch_size={cfg['batch_size']}")

    data_min = float(np.abs(ds_cases['dengue_total']).min())
    data_max = float(np.abs(ds_cases['dengue_total']).max())
    if rank == 0:
        logger.info(f"Global min: {data_min:.6f}, max: {data_max:.6f}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    log_zone_pop = None
    if cfg.get("normalize_gpw_exposure", False) and population is not None:
        if rank == 0:
            logger.info("normalize_gpw_exposure: precomputing full zone populations from GPWv4 ...")
        log_zone_pop = _compute_zone_populations(x_spatial, population)
        if rank == 0:
            logger.info(f"Zone populations precomputed: {log_zone_pop.shape}, "
                        f"mean log(E_z/mean_pop)={log_zone_pop.mean():.3f}, "
                        f"min={log_zone_pop.min():.3f}, max={log_zone_pop.max():.3f}")

    global _ZONE_CODES
    # Zone index k in zone_map is the k-th sorted FAO_GAUL_code; kept for --dump_test_predictions.
    _ZONE_CODES = np.flatnonzero(np.asarray(x_spatial.zone_remap) >= 0)

    if cfg.get("holdout_train_countries"):
        global _ZONE_INPUT_LUT
        if not cfg.get("test_only", False) or cfg.get("countries"):
            raise ValueError("--holdout_train_countries needs --test_only and the full cube (no --countries)")
        names = [c.strip().upper() for c in cfg["holdout_train_countries"].split(",") if c.strip()]
        zc_all = zone_country if zone_country is not None else pd.read_csv(
            Path(cfg.get("zone_country_csv") or admin_path / "zone_country.csv"))
        train_codes = zc_all.loc[zc_all["country_name"].str.upper().isin(names), "zone"].astype(np.int64).values
        # Training with --countries set other codes to -1 before remap_zone_ids, which ranks the unique
        # values including -1: training-country district j (sorted) got index j + 1, everything else -1.
        # Here the full cube gives district k (1..N) the code _ZONE_CODES[k - 1].
        in_train = np.isin(_ZONE_CODES, train_codes)
        if exclude_codes is not None:
            # E2: districts excluded from the training run (--exclude_zones_csv) are unseen as well.
            in_train &= ~np.isin(_ZONE_CODES, exclude_codes)
        table = np.full(_ZONE_CODES.size + 2, -1, dtype=np.int64)   # table[v + 1] for v in -1..N
        table[2:] = np.where(in_train, np.cumsum(in_train), -1)
        if cfg.get("holdout_unseen_countries"):
            # 2026-12-20: districts of these training-list countries keep their embedding slot (indices stay
            # aligned with the checkpoint) but enter the model as -1, like unseen districts. For countries
            # listed in --countries whose labels never reached the loss (Dominican Republic in V15 S2/S4:
            # no tile passed patch selection), so their embeddings are untrained.
            unseen = [c.strip().upper() for c in cfg["holdout_unseen_countries"].split(",") if c.strip()]
            unseen_codes = zc_all.loc[zc_all["country_name"].str.upper().isin(unseen), "zone"].astype(np.int64).values
            table[2:][np.isin(_ZONE_CODES, unseen_codes)] = -1
            if rank == 0:
                logger.info(f"Hold-out scoring: {unseen} districts enter the model as -1 (embedding slots kept)")
        _ZONE_INPUT_LUT = torch.from_numpy(table)
        cfg["model_num_zones"] = int(in_train.sum()) + 1
        if rank == 0:
            logger.info(f"Hold-out scoring: checkpoint trained on {names} ({int(in_train.sum())} districts, "
                        f"embedding size {cfg['model_num_zones']}); {int((~in_train).sum())} other districts "
                        f"enter the model as -1 and are scored against their own labels")

    zone_conf_tensor = None
    if cfg.get("use_zone_confidence", False) and (
        cfg.get("suppression_weight", 0.0) > 0.0 or cfg.get("pseudo_neg_weight", 0.0) > 0.0
    ):
        if rank == 0:
            logger.info("use_zone_confidence: computing per-zone zero-fraction confidence scores ...")
        zone_conf_tensor = _compute_zone_confidence(ds_cases, x_spatial.zone_remap, num_zones)
        if rank == 0:
            logger.info(f"Zone confidence: mean={zone_conf_tensor.mean():.3f}, "
                        f"min={zone_conf_tensor.min():.3f}, max={zone_conf_tensor.max():.3f}, "
                        f"n_zero_conf={(zone_conf_tensor == 0).sum().item()}/{num_zones}")

    model, compute_loss_fn = build_model(cfg, num_zones, log_zone_pop=log_zone_pop,
                                         zone_conf_tensor=zone_conf_tensor)

    # Initialise the decoder output bias to the global log-incidence rate when
    # using population-weighted Poisson loss. Without this, the model starts with
    # ŷ_i ≈ 0, which implies λ_z ≈ total_zone_population (orders of magnitude above
    # observed cases), causing large gradient oscillations in early epochs.
    # Setting bias = log(total_cases / total_population) means the model's initial
    # prediction of log per-capita risk is already in the right ballpark; learning
    # then focuses on spatial/temporal variation rather than recovering the global scale.
    # The bias remains fully learnable after this initialisation.
    if population is not None:
        # Training weeks only (<= --train_end), one value per zone-week, |y|: validation/test labels
        # and the negative sign of positive-only rows cannot affect the initialisation.
        # Rate = cases / person-weeks over the observed training zone-weeks.
        # ds_cases holds original GAUL codes; zone_pop_total is indexed by remapped ids (x_spatial.zone_remap).
        total_cases, exposure, n_zw = _training_base_rate(
            ds_cases["dengue_total"].values,
            _remap_zone_codes(ds_cases["FAO_GAUL_code"].values, x_spatial.zone_remap),
            ds_cases["time"].values, cfg.get("train_end"), zone_pop_total)
        if zone_pop_total is None:
            # No zone populations: average zone population taken as domain population / zones.
            exposure *= population.total_population / max(num_zones, 1)
        log_base_rate = math.log(max(total_cases, 1.0)) - math.log(max(exposure, 1.0))
        if rank == 0:
            logger.info(f"Decoder bias from {n_zw} training zone-weeks up to {cfg.get('train_end')}")
        # Note: when normalize_gpw_exposure=True, the optimal decoder bias equals
        # the unnormalized case (the log_mean_pop factors cancel in the derivation
        # because they appear symmetrically in zone_preds and log_E_z_full).
        with torch.no_grad():
            model.decoder[-1].bias.data.fill_(log_base_rate)
        if rank == 0:
            logger.info(
                f"Decoder bias initialised to log-base-rate: {log_base_rate:.4f} "
                f"(total_cases={total_cases:.0f}, total_pop={population.total_population:.0f})"
            )

    if is_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model.to(device), device_ids=[local_rank])
    else:
        model = model.to(device)

    # Give the zone embedding table its own, stronger L2 to prevent geographic memorisation.
    _zone_emb_params  = [p for n, p in model.named_parameters() if "zone_branch.embedding" in n]
    # The NB dispersion (--loss_fn negbin) gets no weight decay: decay would pull log(alpha) to 0.
    _nb_params        = [p for n, p in model.named_parameters() if n.endswith("nb_log_alpha")]
    _other_params     = [p for n, p in model.named_parameters()
                         if "zone_branch.embedding" not in n and not n.endswith("nb_log_alpha")]
    _groups = [
        {"params": _other_params,    "weight_decay": cfg.get("weight_decay", 0.0)},
        {"params": _zone_emb_params, "weight_decay": cfg.get("zone_weight_decay", 1e-2)},
    ]
    if _nb_params:
        _groups.append({"params": _nb_params, "weight_decay": 0.0})
    optimizer = AdamW(
        _groups,
        lr=cfg["learning_rate"],
    )
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])

    es_config = SimpleNamespace(patience=cfg["patience"], min_patience=cfg.get("min_epochs_before_early_stop", 0))
    early_stopper = EarlyStopping(es_config, verbose=True)

    # ------------------------------------------------------------------
    # Optional checkpoint resume
    # ------------------------------------------------------------------
    start_epoch = 1
    ckpt_epoch = cfg.get("checkpoint", 0)
    if ckpt_epoch > 0:
        # If an explicit run dir was given, use it; otherwise scan save_dir for the
        # most recent run that contains checkpoint_epoch_{ckpt_epoch}.
        ckpt_run = cfg.get("checkpoint_run")
        if ckpt_run:
            ckpt_run = Path(ckpt_run)
        else:
            base_dir = Path(cfg.get("save_dir", ROOT_DIR / "checkpoints"))
            candidates = sorted(
                [
                    d for d in base_dir.iterdir()
                    if d.is_dir() and d.name.startswith("run_")
                    and (d / "checkpoints" / f"checkpoint_epoch_{ckpt_epoch}").exists()
                ],
                key=lambda d: d.name,
                reverse=True,   # most recent first (timestamp in name)
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No run in {base_dir} contains checkpoint_epoch_{ckpt_epoch}"
                )
            ckpt_run = candidates[0]
            if rank == 0:
                logger.info(f"Auto-selected checkpoint run: {ckpt_run}")

        ckpt_dir = ckpt_run / "checkpoints" / f"checkpoint_epoch_{ckpt_epoch}"
        metadata_path = ckpt_dir / f"metadata_epoch_{ckpt_epoch}.pth"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        raw_model = model.module if hasattr(model, "module") else model
        _sd = torch.load(metadata["components"]["model_state"], map_location="cpu", weights_only=True)
        if all(k.startswith("module.") for k in _sd):
            _sd = {k[len("module."):]: v for k, v in _sd.items()}
        raw_model.load_state_dict(_sd)
        optimizer.load_state_dict(
            torch.load(metadata["components"]["optimizer_state"], map_location=device, weights_only=True)
        )
        start_epoch = ckpt_epoch + 1
        if rank == 0:
            logger.info(f"Resumed from {ckpt_dir} — starting at epoch {start_epoch}")

    train_losses = []
    val_losses = []

    # Grab one fixed val batch for periodic prediction snapshots (rank 0 only).
    # Also saved to disk so visualize_predictions.py can run without reloading the dataset.
    snapshot_batch = None
    if rank == 0 and cfg.get("snapshot_every", 0) > 0:
        for _b in val_loader:
            if _b is not None:
                snapshot_batch = [t.cpu() for t in _b]
                torch.save(snapshot_batch, run_dir / "reference_batch.pt")
                break

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    if rank == 0:
        logger.info(f"Starting training for {cfg['num_epochs']} epochs...")
        if cfg.get("risk_prior_weight", 0.0) > 0.0:
            logger.info(
                f"Risk raster Pearson prior enabled: weight={cfg['risk_prior_weight']} "
                f"(raster excluded from model input; Pearson-correlation regulariser)"
            )
        if cfg.get("risk_kl_weight", 0.0) > 0.0:
            logger.info(
                f"Risk raster KL prior enabled: weight={cfg['risk_kl_weight']} "
                f"(raster excluded from model input; KL(P(ŷ)‖P(r)) regulariser)"
            )
        if cfg.get("suppression_weight", 0.0) > 0.0:
            logger.info(
                f"Ecological suppression loss enabled: weight={cfg['suppression_weight']} "
                f"gamma={cfg.get('suppression_gamma', 2.0)} "
                f"(penalises exp(pred) in low-risk pixels via (1-r)^gamma weighting)"
            )
        if cfg.get("pseudo_neg_weight", 0.0) > 0.0:
            logger.info(
                f"Pseudo-negative loss enabled: weight={cfg['pseudo_neg_weight']} "
                f"conf_threshold={cfg.get('pseudo_neg_conf_threshold', 0.5)} "
                f"gamma={cfg.get('pseudo_neg_gamma', 2.0)} "
                f"(penalises λ_z for zones with c_z^gamma weighting; "
                f"requires --use_zone_confidence)"
            )

    last_epoch = start_epoch - 1 if cfg.get("test_only", False) else cfg["num_epochs"]
    if cfg.get("test_only", False) and ckpt_epoch <= 0:
        raise ValueError("--test_only needs --checkpoint and --checkpoint_run")
    for epoch in range(start_epoch, last_epoch + 1):
        if is_ddp:
            train_loader.sampler.set_epoch(epoch)

        # Update zone embedding regularisation state for this epoch.
        _raw_model = model.module if hasattr(model, "module") else model
        _raw_model.zone_branch.mask_prob = cfg.get("zone_mask_prob", 0.0)
        _anneal_epochs = cfg.get("embed_anneal_epochs", 0)
        if _anneal_epochs > 0:
            _frac = min(1.0, (epoch - 1) / _anneal_epochs)
            _embed_scale = 1.0 - _frac * (1.0 - cfg.get("embed_anneal_min", 0.1))
        else:
            _embed_scale = 1.0
        _raw_model.zone_branch.embed_scale = _embed_scale
        if rank == 0 and (_anneal_epochs > 0 or cfg.get("zone_mask_prob", 0.0) > 0):
            logger.info(
                f"Epoch {epoch:03d} | embed_scale={_embed_scale:.3f}  "
                f"mask_prob={cfg.get('zone_mask_prob', 0.0):.2f}"
            )

        train_metrics = train_one_epoch(
            model=model,
            compute_loss_fn=compute_loss_fn,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            data_min=data_min,
            data_max=data_max,
            scaler=scaler,
            cfg=cfg,
            logger=logger,
            is_ddp=is_ddp,
        )

        val_metrics = evaluate_one_epoch(
            model=model,
            compute_loss_fn=compute_loss_fn,
            loader=val_loader,
            device=device,
            data_min=data_min,
            data_max=data_max,
            desc="Validation",
            cfg=cfg,
            logger=logger,
            is_ddp=is_ddp,
        )

        scheduler.step(val_metrics["loss"])

        if rank == 0:
            logger.info(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_metrics['loss']:.6f} "
                f"(Recon: {train_metrics['recon']:.6f}, KL: {train_metrics['kl']:.6f}) | "
                f"Val Loss: {val_metrics['loss']:.6f} "
                f"(Recon: {val_metrics['recon']:.6f}, KL: {val_metrics['kl']:.6f})"
            )
            if cfg.get("loss_fn", "mse") == "poisson":
                _fmt = [
                    ("mae",       ".2f",  "MAE"),
                    ("bias",      "+.2f", "Bias"),
                    ("rmse",      ".2f",  "RMSE"),
                    ("rmsle",     ".4f",  "RMSLE"),
                    ("deviance",  ".4f",  "Deviance"),
                    ("log_ratio", ".4f",  "LogRatio"),
                    ("nb_alpha",  ".4f",  "NB_alpha"),
                ]
                tr_parts, val_parts = [], []
                for k, fmt, lbl in _fmt:
                    tv = train_metrics.get(k, float("nan"))
                    vv = val_metrics.get(k,   float("nan"))
                    if not math.isnan(tv):
                        tr_parts.append(f"{lbl}={tv:{fmt}}")
                    if not math.isnan(vv):
                        val_parts.append(f"{lbl}={vv:{fmt}}")
                if tr_parts:
                    logger.info(f"  Train: {', '.join(tr_parts)}")
                if val_parts:
                    logger.info(f"  Val:   {', '.join(val_parts)}")

                # Per-component loss breakdown (shown whenever any aux term is active)
                _use_prior = (
                    cfg.get("risk_prior_weight", 0.0) > 0.0
                    or cfg.get("suppression_weight", 0.0) > 0.0
                    or cfg.get("risk_kl_weight", 0.0) > 0.0
                    or cfg.get("pseudo_neg_weight", 0.0) > 0.0
                )
                if _use_prior:
                    def _g(m, k): return m.get(k, 0.0)
                    logger.info(
                        f"  Loss breakdown (train) | "
                        f"Poisson={_g(train_metrics,'poisson_loss'):.6f}  "
                        f"Pearson_raw={_g(train_metrics,'pearson_raw'):.6f}  "
                        f"Suppression_raw={_g(train_metrics,'suppression_raw'):.6f}  "
                        f"Suppression_weighted={_g(train_metrics,'suppression_weighted'):.6f}  "
                        f"PseudoNeg_raw={_g(train_metrics,'pseudo_neg_raw'):.6f}  "
                        f"PseudoNeg_weighted={_g(train_metrics,'pseudo_neg_weighted'):.6f}  "
                        f"mean_pred(r<0.1)={_g(train_metrics,'mean_pred_low_risk'):.4f}  "
                        f"mean_pred(r>0.5)={_g(train_metrics,'mean_pred_high_risk'):.4f}"
                    )

            train_losses.append(train_metrics["loss"])
            val_losses.append(val_metrics["loss"])
            plot_learning_curves(train_losses, val_losses, plot_dir, logger)

            snapshot_every = cfg.get("snapshot_every", 0)
            if snapshot_every > 0 and epoch % snapshot_every == 0 and snapshot_batch is not None:
                save_prediction_snapshot(
                    model, snapshot_batch, device, num_zones,
                    plot_dir, epoch, cfg, logger,
                )

            _raw_m = model.module if hasattr(model, "module") else model
            model_dict = {
                "epoch": epoch,
                "model_state": _raw_m.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            early_stopper(val_metrics["rmsle"], model_dict, epoch, str(checkpoint_dir))

            if early_stopper.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}")

        # The stop decision is made on rank 0 only; every rank must leave the loop together,
        # otherwise the others start a new epoch and the next collective deadlocks.
        stop = early_stopper.early_stop if rank == 0 else False
        if is_ddp:
            stop_t = torch.tensor([int(stop)], device=device)
            dist.broadcast(stop_t, src=0)
            stop = bool(stop_t.item())
        if stop:
            break

    if cfg.get("test_only", False) and cfg.get("dump_weekly_dir"):
        # Weekly dump with target week and partial-district share (models/test_dump_weekly.py),
        # written to its own directory (never into the checkpoint run dir).
        if is_ddp:
            raise ValueError("--dump_weekly_dir runs on one process; drop --ddp/torchrun")
        from models.test_dump_weekly import run as run_weekly_dump
        # --dump_weekly_split (2026-12-13, E4 hybrid): val / train splits too; file <split>_predictions_weekly.parquet
        split = cfg.get("dump_weekly_split") or "test"
        dump_ds = {"test": test_dataset, "val": val_dataset, "train": train_dataset}[split]
        run_weekly_dump(model, compute_loss_fn, dump_ds, device, cfg, logger, Path(cfg["dump_weekly_dir"]),
                        _ZONE_CODES, _PRED_BUFFER, batch_size=int(cfg.get("batch_size", 8)),
                        file_name=f"{split}_predictions_weekly.parquet")
    elif cfg.get("test_only", False) and cfg.get("permutation_importance"):
        # The checkpoint was loaded above (ckpt_epoch); score the validation split instead of test.
        if is_ddp:
            raise ValueError("--permutation_importance runs on one process; drop --ddp/torchrun")
        from models.permutation_importance import run as run_permutation_importance
        run_permutation_importance(model, compute_loss_fn, val_dataset, val_loader_kwargs, device, cfg,
                                   logger, ckpt_run,
                                   branches=[b.strip() for b in cfg["permutation_importance"].split(",")],
                                   pool_size=int(cfg.get("perm_pool_size", 512)),
                                   n_perm=int(cfg.get("perm_n", 20)), seed=int(cfg.get("seed", 0) or 0))
    elif test_dataset is not None and len(test_dataset) > 0:
        if cfg.get("test_only", False):
            best_meta = str(ckpt_dir / f"metadata_epoch_{ckpt_epoch}.pth")
            test_out = ckpt_run
        else:
            best_meta = getattr(early_stopper, "current_checkpoint", None) if rank == 0 else None
            test_out = checkpoint_dir.parent
        if is_ddp:
            holder = [best_meta]
            dist.broadcast_object_list(holder, src=0)
            best_meta = holder[0]
        if best_meta:
            if rank == 0:
                logger.info(f"Scoring {best_meta} on the held-out test period (after {cfg.get('val_end')})")
            evaluate_test_period(model, compute_loss_fn, test_dataset, val_loader_kwargs, best_meta,
                                 device, data_min, data_max, cfg, logger, is_ddp, rank,
                                 world_size if is_ddp else 1, test_out)

    if is_ddp:
        dist.destroy_process_group()
        if rank == 0:
            logger.info("DDP process group destroyed")

    if rank == 0:
        logger.info("Training finished.")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Train dengue model (VAE or Transformer).")

    # --- shared ---
    parser.add_argument("--model", type=str, choices=["vae", "transformer"], default="vae")
    parser.add_argument(
        "--era5_temporal_encoder", choices=["transformer", "mamba2"],
        default=DEFAULT_ERA5_TEMPORAL_ENCODER,
    )
    parser.add_argument(
        "--era5_complete_weeks", action="store_true",
        help="Exclude cached ERA5 bins that cross the cutoff. Enabled automatically for Mamba-2.",
    )
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--train_split", type=float, default=0.8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min_epochs_before_early_stop", type=int, default=0,
                        help="Early stopping cannot trigger before this many epochs.")
    parser.add_argument("--max_grad_norm", type=float, default=0.0,
                        help="Gradient clipping max norm. 0 disables clipping.")
    parser.add_argument("--cleanup_every", type=int, default=100)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--loss_fn", type=str, choices=["mse", "poisson", "negbin"], default="mse",
                        help="negbin: same count pipeline as poisson (zone aggregation, truncation, metrics) "
                             "with a negative-binomial (NB2) likelihood and one learned dispersion alpha.")
    parser.add_argument("--nb_log_alpha_init", type=float, default=0.0,
                        help="Initial log(alpha) for --loss_fn negbin (0 -> alpha = 1).")

    # --- VAE-specific ---
    parser.add_argument("--beta_kl", type=float, default=0.01)
    parser.add_argument("--use_kl", action="store_true")
    parser.add_argument("--latent_channels", type=int, default=4)
    parser.add_argument("--layers_per_block", type=int, default=2)
    parser.add_argument("--norm_num_groups", type=int, default=32)

    # --- transformer-specific ---
    parser.add_argument("--med_in_ch", type=int, default=24,
                        help="ERA5 channel count after weekly aggregation")
    parser.add_argument("--swin_model", type=str, default="swin_tiny_patch4_window7_224.ms_in1k")
    parser.add_argument("--use_titok", action="store_true")
    parser.add_argument("--titok_backbone", type=str, default="vit_base_patch16_224.mae")
    parser.add_argument("--titok_num_latent_tokens", type=int, default=32)

    # --- Admin2 embedding regularisation ---
    parser.add_argument("--zone_embed_dim", type=int, default=64,
                        help="Embedding table width. Smaller → less geographic memorisation "
                             "(default: 64; old runs used 128).")
    parser.add_argument("--zone_dropout", type=float, default=0.3,
                        help="Feature dropout inside ZoneEmbeddingBlock (default: 0.3).")
    parser.add_argument("--zone_mask_prob", type=float, default=0.0,
                        help="Fraction of batch samples whose zone embedding is zeroed "
                             "during training, forcing EO-only prediction (default: 0 = off).")
    parser.add_argument("--zone_weight_decay", type=float, default=1e-2,
                        help="L2 weight decay applied exclusively to the zone embedding "
                             "table (default: 1e-2; the rest of the model uses --weight_decay).")
    parser.add_argument("--embed_anneal_epochs", type=int, default=0,
                        help="Linearly anneal embed_scale from 1→embed_anneal_min over "
                             "this many epochs. 0 = no annealing (default).")
    parser.add_argument("--embed_anneal_min", type=float, default=0.1,
                        help="Minimum embed_scale reached at the end of annealing (default: 0.1).")

    # --- VIIRS ablation ---
    parser.add_argument("--zero_viirs", action="store_true",
                        help="Zero the VIIRS high-res input before every forward pass (ablation study).")
    parser.add_argument("--use_gpw_static", action="store_true",
                        help="Append GPW log-population as an extra static channel (requires --gpw_path). "
                             "Increments static_in_ch by 1. Combine with --zero_viirs to replace VIIRS.")

    # --- Aedes suitability ablation ---
    parser.add_argument("--disable_suitability", action="store_true",
                        help="Feed the (mandatory) suitability branch constant zeros instead of the "
                             "computed monthly ERA5-derived index (ablation study / old behaviour).")
    parser.add_argument("--suitability_lag_months", type=int, default=0,
                        help="Months of precipitation lag used in the suitability rainfall term (SR).")

    # --- soil moisture ---
    parser.add_argument("--add_sm", action="store_true",
                        help="Add soil moisture branch; restricts training data to 2016-2022")
    parser.add_argument("--sm_data_path", type=str, default=SM_DATA_PATH,
                        help="Root directory of SM_[A|D]_YYYYMMDD.tif files (required with --add_sm)")

    # --- land cover ---
    parser.add_argument("--add_lc", action="store_true", default=True,
                        help="Add MODIS MCD12Q1 land cover as extra static channel (default: True)")
    parser.add_argument("--disable_lc", action="store_true",
                        help="Overrides --add_lc's default-True: trains WITHOUT the land-cover "
                             "branch entirely (ablation, e.g. testing whether land-cover reliance "
                             "explains geographic transfer failure).")
    parser.add_argument("--lc_data_path", type=str, default=LC_DATA_PATH,
                        help="Root directory of annual MCD12Q1 GeoTIFF files (required with --add_lc)")

    # --- GPWv4 population exposure (Poisson loss only) ---
    parser.add_argument("--gpw_path", type=str, default=None,
                        help="Directory containing GPWv4 NetCDF files "
                             "(GPWv4_latin_america_YYYY.nc). "
                             "Only used with --loss_fn poisson; ignored otherwise.")
    parser.add_argument("--normalize_gpw_exposure", action="store_true",
                        help="Normalise GPW Poisson loss by per-zone population E_z, "
                             "making gradient magnitude invariant to zone exposure scale. "
                             "Only effective with --gpw_path and --loss_fn poisson.")
    parser.add_argument("--risk_prior_weight", type=float, default=0.0,
                        help="Weight for Pearson-correlation spatial prior (default 0 = disabled). "
                             "When > 0, risk raster ch0 is zeroed from model input; adds "
                             "weight * (-Pearson_corr(exp(pred), risk)) to the loss. "
                             "Only effective with --loss_fn poisson.")
    parser.add_argument("--risk_kl_weight", type=float, default=0.0,
                        help="Weight for KL-divergence spatial prior (default 0 = disabled). "
                             "When > 0, risk raster ch0 is zeroed from model input; adds "
                             "weight * KL(P(ŷ) || P(r)) where P(ŷ) and P(r) are spatial "
                             "probability distributions over the tile. "
                             "Only effective with --loss_fn poisson.")
    parser.add_argument("--suppression_weight", type=float, default=0.0,
                        help="Weight for ecological suppression loss (default 0 = disabled). "
                             "Adds weight * mean[(1-r)^gamma * exp(pred)] to the loss, penalizing "
                             "predicted intensity in low-risk pixels. risk=1 → no penalty; "
                             "risk=0 → full penalty. Requires --loss_fn poisson.")
    parser.add_argument("--suppression_gamma", type=float, default=2.0,
                        help="Exponent for suppression loss weight (1-r)^gamma (default 2). "
                             "Higher values concentrate the penalty near risk=0.")
    parser.add_argument("--use_zone_confidence", action="store_true",
                        help="Weight suppression loss by per-zone zero-fraction confidence c_z. "
                             "c_z = (#zero-report weeks) / (#observed weeks) per Admin2 zone. "
                             "Zones that reliably report zeros get full suppression; "
                             "zones that always report positive cases are not suppressed. "
                             "Also required for --pseudo_neg_weight to take effect.")
    parser.add_argument("--pseudo_neg_weight", type=float, default=0.0,
                        help="Weight for pseudo-negative loss (default 0 = disabled). "
                             "Adds weight * mean[c_z^gamma * λ_z] over high-confidence zero "
                             "zones (c_z >= conf_threshold) present in each patch. "
                             "Requires --use_zone_confidence and --loss_fn poisson.")
    parser.add_argument("--pseudo_neg_conf_threshold", type=float, default=0.5,
                        help="Minimum historical zero fraction c_z to include a zone in the "
                             "pseudo-negative loss (default 0.5). Colombia (c_z≈0) is always "
                             "excluded; unobserved zones default to c_z=0.5.")
    parser.add_argument("--pseudo_neg_gamma", type=float, default=2.0,
                        help="Exponent applied to c_z in the pseudo-negative loss: "
                             "weight = c_z^gamma (default 2). gamma=1 → linear; "
                             "gamma>1 → focuses penalty on reliably-zero zones.")
    parser.add_argument("--fao_path", type=str,
                        default="/lustre/projects/1001/rdercole/dengue-africa/data/FAO",
                        help="Directory containing FAO terrain GeoTIFFs "
                             "(elevation.tif, slope_mean.tif). "
                             "Adds elevation and slope as static input channels (static_in_ch → 3).")
    parser.add_argument("--travel_time_path", type=str, default=None,
                        help="Path to travel-time-to-cities GeoTIFF at native resolution "
                             "(e.g. data/FAO/travel_time_to_cities.tif). "
                             "NOT wired into training.py (raises); use --travel_time_static_path.")
    parser.add_argument("--travel_time_static_path", type=str,
                        default="/lustre/projects/1001/rdercole/dengue-africa/data/FAO/travel_time_log1p.tif",
                        help="Path to travel-time GeoTIFF already on the risk-raster grid, as "
                             "log1p(minutes) (see scripts/preprocess_travel_time.py). Appended as "
                             "static channel 3 after risk/elevation/slope (static_in_ch += 1). "
                             "On by default since 2026-11-12; requires --fao_path.")
    parser.add_argument("--disable_travel_time", action="store_true",
                        help="Train without the travel-time static channel (ablation only).")
    parser.add_argument("--surveillance_static_path", type=str,
                        default="/lustre/projects/1001/rdercole/dengue-africa/data/riskmaps/Surveillance_map_wmean_4326.tif",
                        help="Surveillance-capacity raster on the risk-raster grid (0-1; georeferenced "
                             "copy of Surveillance_map_wmean.tif). Appended as the last static channel "
                             "so the model can separate reporting intensity from transmission. "
                             "On by default since 2026-11-12; requires --fao_path.")
    parser.add_argument("--disable_surveillance", action="store_true",
                        help="Train without the surveillance static channel (ablation only).")

    # --- date range ---
    parser.add_argument("--start_date", type=str, default=None,
                        help="Override training start date (YYYY-MM-DD). Default: 2012-01-01.")
    parser.add_argument("--end_date", type=str, default=None,
                        help="Override training end date (YYYY-MM-DD). Default: 2023-12-31.")
    parser.add_argument("--countries", type=str, default=None,
                        help="Comma-separated ADM0 country names (as in Spatial_extract_V1_3.csv's "
                             "adm_0_name, e.g. 'BRAZIL,PERU') to restrict training zones to. Masks "
                             "FAO_GAUL_code/dengue_total for all other countries to -1/NaN. Default: "
                             "all 4 countries in the dengue_admin2_cases_*.nc files (unrestricted).")
    parser.add_argument("--admin_path", type=str, default=None,
                        help="Override the directory of dengue_admin2_cases_*.nc files (default: "
                             "DATA_PATH/dengue_cases). Used to point training at a pseudo-negative-"
                             "augmented copy of the admin2 case rasters (see "
                             "scripts/augment_dengue_with_pseudo_negatives.py) without touching the "
                             "original data.")

    # --- temporal split (comparable cross-run evaluation) ---
    parser.add_argument("--train_end", type=str, default=None,
                        help="Last date (inclusive) for training set (YYYY-MM-DD). "
                             "When set together with --val_end, uses temporal_split "
                             "instead of random_split.")
    parser.add_argument("--val_end", type=str, default=None,
                        help="Last date (inclusive) for validation set (YYYY-MM-DD). "
                             "Samples after this date form the held-out test set.")

    # --- resume ---
    parser.add_argument("--checkpoint", type=int, default=0,
                        help="Epoch to resume from (0 = start fresh). "
                             "Requires --checkpoint_run.")
    parser.add_argument("--checkpoint_run", type=str, default=None,
                        help="Path to the run directory to resume from, e.g. "
                             "checkpoints/run_20260613_150752. "
                             "Required when --checkpoint > 0.")
    parser.add_argument("--zone_country_csv", type=str, default=None,
                        help="CSV with columns zone,country_name for the cube's zone codes "
                             "(default: <admin_path>/zone_country.csv). Used by --countries and "
                             "--records_only_countries.")
    parser.add_argument("--records_only_countries", type=str, default="ARGENTINA",
                        help="Countries whose zero labels are imputed (source lists only weeks with "
                             "cases); their zeros are set to NaN. Default ARGENTINA; '' keeps them.")
    parser.add_argument("--pseudo_neg_csvs", type=str, default="",
                        help="Comma-separated pseudo-negative tables (zone_code, month, "
                             "pseudo_neg_confidence, optional year). Flagged zone-months with no report "
                             "get label 0; without a year column the calendar month is flagged every year.")
    parser.add_argument("--pseudo_neg_min_conf", type=float, default=0.5,
                        help="Minimum pseudo_neg_confidence for a zone-month to be used.")
    parser.add_argument("--pseudo_neg_until", type=str, default=None,
                        help="Last date that receives pseudo-negatives (default --train_end, so "
                             "validation and test keep reported data only).")
    parser.add_argument("--patch_selection", choices=("geography", "labels", "coverage"), default="geography",
                        help="geography (default): keep a patch-week if >= 30%% of its pixels are in "
                             "study districts and one has a label; labels: >= 30%% finite labels.")
    parser.add_argument("--coverage_threshold", type=float, default=None,
                        help="With --patch_selection coverage only: minimum share of a patch's pixels in study "
                             "districts (default 0.3). Lower it (e.g. 0.05) so coastal tiles are not dropped.")
    parser.add_argument("--sampler_stride", type=int, default=None,
                        help="Patch-sampler stride in VIIRS pixels (default: patch size, abutting input tiles). "
                             "860 makes the 86-cell label tiles abut, so dense dumps cover every district.")
    parser.add_argument("--label_cells", type=int, default=86,
                        help="Side of the label/output grid in 1/24 deg cells. 86 (default, all runs before "
                             "2026-12-14) covers only the top-left 3.58 deg of the 4.27 deg input patch while the "
                             "population and risk layers are resized from the whole patch, so they are misregistered "
                             "against the labels. 102 makes labels, district map, population, risk layer and "
                             "output cover the same 4.27 deg (abutting tiles, no gaps).")
    parser.add_argument("--truncated_countries", type=str, default="ARGENTINA,COLOMBIA,PERU",
                        help="Countries that report only positive weeks: zero-truncated Poisson. '' = off.")
    parser.add_argument("--truncated_from", type=str, default="BRAZIL:2022-01-01",
                        help="COUNTRY:YYYY-MM-DD items, positive-only from that date (Brazil has no "
                             "reported zeros from 2022). '' = off.")
    parser.add_argument("--aux_loss_scope", choices=("domain", "all"), default="domain",
                        help="Pixels used by the risk-prior and suppression losses: domain (default) = "
                             "training districts only; all = every pixel (previous behaviour).")
    parser.add_argument("--coverage_gpw_file", type=str,
                        default="/lustre/projects/1001/rdercole/dengue-africa/data/GPWv4_latin_america/"
                                "GPWv4_latin_america_2020_fullextent.nc",
                        help="GPWv4 file for the partial-district correction ('' = off).")
    parser.add_argument("--coverage_min", type=float, default=0.5,
                        help="Minimum population share of a district inside the patch to score it.")
    parser.add_argument("--coverage_min_admin1", type=float, default=None,
                        help="--coverage_min for Admin1 zones (zone_country.csv level == Admin1), which are "
                             "larger than a patch. Default: same as --coverage_min.")
    parser.add_argument("--drop_truncated_until", type=str, default=None,
                        help="Remove positive-only (zero-truncated) labels up to this date, i.e. train and "
                             "validate on complete weekly panels only. Ignored with --test_only.")
    parser.add_argument("--viirs_lag_months", type=int, default=0,
                        help="Read the VIIRS composite this many months before the target week's month. 1 = no "
                             "VIIRS input postdates the target week (2026-12-21); 0 = all earlier runs.")
    parser.add_argument("--lc_lag_years", type=int, default=0,
                        help="Read land cover of this many years before the target year (latest file at or "
                             "before it). 1 = causal (2026-12-21); 0 = nearest year, as all earlier runs.")
    parser.add_argument("--lc_north_up", action="store_true",
                        help="Land cover north-up like the other inputs. Runs before 2026-12-16 had it flipped "
                             "upside down within each patch; leave off when scoring their checkpoints.")
    parser.add_argument("--era5_path", type=str, default=None,
                        help="Folder of era5land_latin_america_<year>.nc files (default data/ERA5/Latin_america).")
    parser.add_argument("--viirs_path", type=str, default=None,
                        help="Comma-separated folders of VNP46A3_<date>.tif (default data/modis/VIIRS_nightlight).")
    parser.add_argument("--bbox", type=str, default=None,
                        help="Study area lat_min,lon_min,lat_max,lon_max for patch sampling and static "
                             "normalisation. Default latin_box() (-35.317366,-86.308594,13.111580,-34.277344), "
                             "which leaves out Argentina south of 35.3 S.")
    parser.add_argument("--test_only", action="store_true",
                        help="Skip training: load --checkpoint from --checkpoint_run and score it on "
                             "the test period (after --val_end), overall and per year.")
    parser.add_argument("--holdout_train_countries", type=str, default=None,
                        help="With --test_only on the full cube: the countries the checkpoint was trained "
                             "on (its --countries). Other countries' districts enter the model as -1, as in "
                             "training, and are scored against their true districts (held-out countries).")
    parser.add_argument("--holdout_unseen_countries", type=str, default=None,
                        help="With --holdout_train_countries: comma-separated countries of the training list whose "
                             "districts enter the model as -1 (unseen) while keeping their embedding slots.")
    parser.add_argument("--dump_test_predictions", action="store_true",
                        help="With test scoring, also write per district-week expected counts and labels "
                             "for each test year to <run>/test_predictions_<year>_rank<r>.npz.")
    parser.add_argument("--permutation_importance", type=str, default=None,
                        help="With --test_only and no --ddp: instead of test scoring, compute input-level "
                             "permutation importance on the validation split for these comma-separated "
                             "branches (high, med, static, static:<k>, lc, sm, suit); see "
                             "models/permutation_importance.py. Writes <run>/permutation_importance.json.")
    parser.add_argument("--normalize_static", action="store_true",
                        help="Standardise the static model input per channel (mean/SD of each raster over "
                             "the training bbox; risk channel unchanged; --use_gpw_static channel = "
                             "standardised log1p(population)). Off by default so existing checkpoints "
                             "score unchanged; a checkpoint trained with it must be scored with it.")
    parser.add_argument("--normalize_static_only", type=str, default=None,
                        help="With --normalize_static: standardise only these static channels "
                             "(comma-separated raster stems, e.g. elevation,slope_mean); the others keep "
                             "raw values. The --use_gpw_static channel is always standardised.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed torch/numpy/random and the training DistributedSampler (data order). "
                             "Default: unseeded init and sampler seed 0, as in all runs before 2026-11-23.")
    parser.add_argument("--dump_weekly_dir", type=str, default=None,
                        help="With --test_only and no --ddp: write per district-week test predictions with "
                             "target week and partial-district share to <dir>/test_predictions_weekly.parquet "
                             "(models/test_dump_weekly.py) instead of the usual test scoring.")
    parser.add_argument("--dump_all_zones", action="store_true",
                        help="--dump_weekly_dir: write every district present in the patch, including weeks "
                             "without a record (y = NaN); use with --patch_selection coverage (E4 hybrid)")
    parser.add_argument("--dump_weekly_split", choices=["test", "val", "train"], default="test",
                        help="Split written by --dump_weekly_dir (default test). val/train are for the E4 hybrid "
                             "forecast model (deep-model environmental signal at forecast origins).")
    parser.add_argument("--exclude_zones_csv", type=str, default=None,
                        help="E2 region hold-out: csv with a 'zone' column of FAO_GAUL codes. Training: "
                             "those districts are removed (code -1, label NaN). With --test_only and "
                             "--holdout_train_countries: they are treated as unseen and scored.")
    parser.add_argument("--censor_zero_share", type=float, default=None,
                        help="E1 censoring: share of (district, year) blocks in --censor_countries, up to "
                             "--censor_until, whose zeros become NaN and positives zero-truncated.")
    parser.add_argument("--censor_seed", type=int, default=0)
    parser.add_argument("--censor_countries", type=str, default="BRAZIL")
    parser.add_argument("--censor_until", type=str, default=None,
                        help="Last date censored (default --val_end, so the test period keeps its zeros).")
    parser.add_argument("--perm_pool_size", type=int, default=512)
    parser.add_argument("--perm_n", type=int, default=20)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = {
        "model": args.model,
        "batch_size": args.batch_size,
        "train_split": args.train_split,
        "num_workers": args.num_workers,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "min_epochs_before_early_stop": args.min_epochs_before_early_stop,
        "max_grad_norm": args.max_grad_norm,
        "beta_kl": args.beta_kl,
        "use_kl": args.use_kl,
        "latent_channels": args.latent_channels,
        "layers_per_block": args.layers_per_block,
        "norm_num_groups": 32,
        "memory_cleanup_interval": args.cleanup_every,
        "grad_accum_steps": args.grad_accum_steps,
        "amp": True,
        "save_dir": ROOT_DIR / "checkpoints",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        # negbin reuses every Poisson code path; only the likelihood differs (count_likelihood).
        "loss_fn": "poisson" if args.loss_fn == "negbin" else args.loss_fn,
        "count_likelihood": "negbin" if args.loss_fn == "negbin" else "poisson",
        "nb_log_alpha_init": args.nb_log_alpha_init,
        "ddp": args.ddp,
        "med_in_ch": args.med_in_ch,
        "era5_temporal_encoder": args.era5_temporal_encoder,
        "era5_complete_weeks": args.era5_complete_weeks,
        "swin_model": args.swin_model,
        "use_titok": args.use_titok,
        "titok_backbone": args.titok_backbone,
        "titok_num_latent_tokens": args.titok_num_latent_tokens,
        "zero_viirs": args.zero_viirs,
        "use_gpw_static": args.use_gpw_static,
        "disable_suitability": args.disable_suitability,
        "suitability_lag_months": args.suitability_lag_months,
        "add_sm": args.add_sm,
        "sm_data_path": args.sm_data_path,
        "add_lc": args.add_lc and not args.disable_lc,
        "lc_data_path": args.lc_data_path,
        "gpw_path": args.gpw_path,
        "normalize_gpw_exposure": args.normalize_gpw_exposure,
        "fao_path": args.fao_path,
        "travel_time_path": args.travel_time_path,
        "travel_time_static_path": None if args.disable_travel_time else args.travel_time_static_path,
        "surveillance_static_path": None if args.disable_surveillance else args.surveillance_static_path,
        "zone_embed_dim": args.zone_embed_dim,
        "zone_dropout": args.zone_dropout,
        "zone_mask_prob": args.zone_mask_prob,
        "zone_weight_decay": args.zone_weight_decay,
        "embed_anneal_epochs": args.embed_anneal_epochs,
        "embed_anneal_min": args.embed_anneal_min,
        "checkpoint": args.checkpoint,
        "checkpoint_run": args.checkpoint_run,
        "countries": args.countries,
        "admin_path": args.admin_path,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "test_only": args.test_only,
        "dump_test_predictions": args.dump_test_predictions,
        "normalize_static": args.normalize_static,
        "normalize_static_only": args.normalize_static_only,
        "exclude_zones_csv": args.exclude_zones_csv,
        "dump_weekly_dir": args.dump_weekly_dir,
        "dump_weekly_split": args.dump_weekly_split,
        "dump_all_zones": args.dump_all_zones,
        "censor_zero_share": args.censor_zero_share,
        "censor_seed": args.censor_seed,
        "censor_countries": args.censor_countries,
        "censor_until": args.censor_until,
        "seed": args.seed,
        "permutation_importance": args.permutation_importance,
        "perm_pool_size": args.perm_pool_size,
        "perm_n": args.perm_n,
        "holdout_train_countries": args.holdout_train_countries,
        "holdout_unseen_countries": args.holdout_unseen_countries,
        "zone_country_csv": args.zone_country_csv,
        "records_only_countries": args.records_only_countries,
        "pseudo_neg_csvs": args.pseudo_neg_csvs,
        "pseudo_neg_min_conf": args.pseudo_neg_min_conf,
        "pseudo_neg_until": args.pseudo_neg_until,
        "patch_selection": args.patch_selection,
        "sampler_stride": args.sampler_stride,
        "coverage_threshold": args.coverage_threshold,
        "label_cells": args.label_cells,
        "truncated_countries": args.truncated_countries,
        "truncated_from": args.truncated_from,
        "aux_loss_scope": args.aux_loss_scope,
        "coverage_gpw_file": args.coverage_gpw_file,
        "coverage_min": args.coverage_min,
        "coverage_min_admin1": args.coverage_min_admin1,
        "bbox": args.bbox,
        "era5_path": args.era5_path,
        "lc_north_up": args.lc_north_up,
        "viirs_lag_months": args.viirs_lag_months,
        "lc_lag_years": args.lc_lag_years,
        "viirs_path": args.viirs_path,
        "drop_truncated_until": args.drop_truncated_until,
        "risk_prior_weight": args.risk_prior_weight,
        "risk_kl_weight": args.risk_kl_weight,
        "suppression_weight": args.suppression_weight,
        "suppression_gamma": args.suppression_gamma,
        "use_zone_confidence": args.use_zone_confidence,
        "pseudo_neg_weight": args.pseudo_neg_weight,
        "pseudo_neg_conf_threshold": args.pseudo_neg_conf_threshold,
        "pseudo_neg_gamma": args.pseudo_neg_gamma,
    }

    main(config=config)
