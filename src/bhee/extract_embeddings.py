"""District embeddings from a frozen V15 checkpoint (GPU job for the HPC; see scripts/submit_bhee_embeddings.pbs).

How it runs: training.main() is called unchanged with the V15 flags plus --test_only --dump_weekly_dir, so the model,
inputs and normalisation are exactly those of the V15 weekly dumps; only the final dump function is replaced by
`extract`. Nothing in src/models is edited.

What is read: the last feature map of each branch BEFORE spatial pooling (the branch outputs are one vector per
4.27-degree tile, shared by all its districts):
    era5    med_branch.cnn            128 ch, 43 x 43, one map per week (the CNN sees one week at a time)
    viirs   high_branch.encoder       768 ch, 32 x 32 (16 crops of 8 x 8)
    lc      lc_branch.conv[:2]         64 ch, 102 x 102
    static  static_branch.encoder[:6]  32 ch, 102 x 102
The model's own inputs are pooled in the same way (raw_lc: class shares; raw_static: standardised layers; raw_viirs:
log radiance), so embeddings can be compared with the covariates they were computed from.
The zone embedding and the fusion layers are never read: they are fitted to district incidence labels.

Static-branch input groups (other channels held at their mean, 0): static_all; static_nosurv (without the
surveillance-capacity layer); terrain (elevation, slope); access (travel time, population). Blanking channels of one
shared encoder only approximates separate encoders.

Checkpoints trained with --era5_pool / --static_pool / --lc_pool district (V15's district attention) also give:
    era5_gated  weekly, 128 ch: CNN output times the spatial weight, averaged over the district. V15's temporal attention
                over 9 such weeks is applied afterwards (bhee.attention --district); med_branch.pt holds the weights.
    era5_vec    the branch's own district output (forward_districts), only at the last week of each window: a check
    static_vec, lc_vec   district outputs of the static and land-cover branches, after attention over the pixels

Encoders: trained; random (all branches re-initialised, batch-norm statistics re-estimated on these inputs).
--zero_location: latitude/longitude channels of the ERA5 input set to 0.

Checks, all fatal: (1) the model's predictions on a sample of an existing weekly dump are reproduced (--check_dump), so
checkpoint, channel order and normalisation are right (--check_npz: the predictions that the training job wrote itself); (2) for ERA5, land cover, static and night lights, the row order
used for pooling fits the label grid better than the flipped one.

Usage (all other flags are training.py's, copied from submit_v15_s1_br_hnd_dom_weekly.pbs):
    python -m bhee.extract_embeddings --bhee_out DIR [--encoder random] [--zero_location] [--check_dump FILE] <V15 flags>
Output DIR/<modality>.npz: x [zones, (weeks,) channels] per pooling ("mean", "pop"), zone codes, weeks; meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bhee.pooling import DistrictAccumulator, TilePooler, tile_axis

POOLS = ("mean", "pop")
# static channel order with the V15 flags: risk, elevation, slope, travel time, surveillance, population
STATIC_GROUPS = {"static_all": (1, 2, 3, 4, 5), "static_nosurv": (1, 2, 3, 5), "terrain": (1, 2), "access": (3, 5)}
STATIC_NAMES = ["risk", "elevation", "slope_mean", "travel_time_log1p", "Surveillance_map_wmean_4326"]
MIN_TILES_CHECK = 20                                      # fewer tiles (debug runs): no orientation check
OPT = argparse.Namespace()


# ---------------------------------------------------------------- feature maps
def era5_map(model, x):                        # [T, C, h, w] -> [T, 128, h, w]
    return model.med_branch.cnn(x)


def lc_map(model, x):                          # [B, 1, H, W] ids -> [B, 64, H, W]
    b = model.lc_branch
    e = b.embedding(x.squeeze(1).long().clamp(0, b.num_classes)).permute(0, 3, 1, 2)
    return b.conv[:2](e)


def static_map(model, x):                      # [B, C, H, W] -> [B, 32, H, W]
    return model.static_branch.encoder[:6](x)


def viirs_map(model, x):                       # [B, 3, H, W] -> [B, 768, 8*nH, 8*nW], crops put back in place
    hb = model.high_branch
    p, (B, C, H, W) = hb.patch_size, x.shape
    nH, nW = H // p, W // p
    crops = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(-1, C, p, p)
    f = hb.encoder.forward_features(crops)     # [B*nH*nW, h, w, D]
    h, w, D = f.shape[1:]
    f = f.reshape(B, nH, nW, h, w, D).permute(0, 5, 1, 3, 2, 4)
    return f.reshape(B, D, nH * h, nW * w)


def randomise(model, seed: int) -> None:
    """Re-initialise every layer that has reset_parameters, and Swin's own init for the night-light encoder."""
    torch.manual_seed(seed)
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
        if isinstance(m, torch.nn.MultiheadAttention):
            m._reset_parameters()
    for b in (model.static_branch, getattr(model, "lc_branch", None)):
        if hasattr(b, "district_pool"):                       # as at the start of training: the plain district mean
            torch.nn.init.zeros_(b.district_pool.score[-1].weight)
            torch.nn.init.zeros_(b.district_pool.score[-1].bias)
    enc = model.high_branch.encoder
    if hasattr(enc, "init_weights"):
        enc.init_weights()


# ---------------------------------------------------------------- inputs of one tile
class Tile:
    """Inputs of one spatial query, loaded with the dataset's own readers and in its own array orientation."""

    def __init__(self, base, q, device):
        self.b, self.q, self.x, self.y, self.dev = base, q, q[0], q[1], device

    def _grid(self, source, t):
        """Label-grid layer with its coordinates [H, W], lat, lon."""
        ds = source.ds
        lat, lon = ds["y"].values, ds["x"].values
        a = source[(self.x, self.y, slice(t, t))]["image"].float()
        a = a.reshape(a.shape[-2:]).numpy()
        la = lat[(lat >= self.y.start) & (lat <= self.y.stop)]
        lo = lon[(lon >= self.x.start) & (lon <= self.x.stop)]
        if a.shape != (len(la), len(lo)):
            raise ValueError(f"label grid {a.shape} does not match its coordinates {(len(la), len(lo))}")
        return a, la, lo

    def pooler(self, t) -> TilePooler | None:
        z, lat, lon = self._grid(self.b.spatial_conditioning, t)
        z = np.where(np.isfinite(z), z, -1).astype(int)
        if not (z >= 0).any():
            return None
        self.zone, self.zlat, self.zlon = z, lat, lon
        w = {"mean": np.repeat(np.cos(np.deg2rad(lat))[:, None], len(lon), 1), "pop": self._grid(self.b.coverage_pop, t)[0]}
        self.pop = np.nan_to_num(w["pop"])
        return TilePooler(z, lat, lon, w)

    def era5(self, t, zero_location: bool):
        """ERA5 window ending before target week t, exactly as DengueDataset.__getitem__ builds it."""
        from utils.seasonal_encoding import append_seasonal_encoding_tensor, weekly_timestamps_for_window
        e = self.b.era5
        q = (self.x, self.y, slice(t - pd.Timedelta(days=e.T_max * 7 + e.T_offset), t - pd.Timedelta(days=e.T_offset)))
        img = e[q]["image"].float()
        if 0 in img.shape:
            return None, None, None
        lat = e.y_coords[(e.y_coords >= self.y.start) & (e.y_coords <= self.y.stop)]
        lon = e.x_coords[(e.x_coords >= self.x.start) & (e.x_coords <= self.x.stop)]
        lat, lon = lat[:43], lon[:43]
        x = self.b._pad_to_size(img, *self.b.patch_size_era5)
        ts = weekly_timestamps_for_window(t, x.shape[0])
        x = append_seasonal_encoding_tensor(x, ts, lat=(self.y.start + self.y.stop) / 2, lon=(self.x.start + self.x.stop) / 2)
        x = torch.nan_to_num(x, nan=0.0)
        if zero_location:
            x[:, -4:] = 0.0
        if getattr(self.b, "era5_cell_coords", False):         # cell locations, as forward_districts expects them
            from models.model_utils import era5_cell_channels
            inside = lambda v, s: v[(v >= s.start) & (v <= s.stop)]
            self.loc = era5_cell_channels(img, inside(e.y_coords, self.y), inside(e.x_coords, self.x), self.zlat,
                                          self.zlon, self.b.patch_size_era5, *self.offset()).to(self.dev)
        return x.to(self.dev), lat, lon

    def offset(self) -> tuple:
        """((rows, columns),) of the tile north and west of the label grid; () for model code older than 2026-12-27,
        which put such labels in the tile's top-left corner."""
        f = getattr(self.b, "_label_offset", None)
        return (f(self.x, self.y),) if f else ()

    def zone_map(self):
        """Label grid as the model sees it: [1, 102, 102], 0 outside every district, and the cell centres of its rows and
        columns up to the last filled one (extrapolated over the padding of a tile that starts outside the grid)."""
        H, W = self.b.patch_size_static
        r, c = (*self.offset(), (0, 0))[0]
        n, m = min(self.zone.shape[0], H - r), min(self.zone.shape[1], W - c)
        z = torch.zeros(1, H, W, dtype=torch.long, device=self.dev)
        z[0, r:r + n, c:c + m] = torch.as_tensor(self.zone[:n, :m].clip(min=0), device=self.dev)
        before = lambda v, k: v[0] - np.arange(k, 0, -1) * (v[1] - v[0])
        return z, np.r_[before(self.zlat, r), self.zlat[:n]], np.r_[before(self.zlon, c), self.zlon[:m]]

    def raster(self, a, size):
        """Pad/crop as the dataset does, and the cell centres of the unpadded part (rasters are north-up)."""
        h, w = a.shape[-2:]
        x = self.b._pad_to_size(a, *size)
        n, m = min(h, size[0]), min(w, size[1])
        lat = tile_axis(self.y.start, self.y.stop, h, descending=True)[:n]
        return x, lat, tile_axis(self.x.start, self.x.stop, w)[:m]

    def viirs(self, month):
        a = self.b.viirs[(self.x, self.y, slice(month, month))]["image"].float()
        return self.raster(a, self.b.patch_size)

    def landcover(self, year: int):
        return self.raster(self.b.land_cover[(self.x, self.y, year)]["image"].float(), self.b.patch_size_static)

    def static(self, year_ts):
        import models.training as tr
        a = self.b.static[(self.x, self.y)]["image"].float()
        x, lat, lon = self.raster(a, self.b.patch_size_static)
        pm = self.b.population[(self.x, self.y, year_ts)]
        x = tr._model_static_input(x[None], pm[None], zero_risk=True)
        return x.to(self.dev), lat, lon


class OrientationCheck:
    """Correlation of a proxy layer with a label-grid layer, as pooled and with its rows flipped."""

    def __init__(self):
        self.rows: dict[str, list] = {}

    def add(self, name, layer, lat, lon, ref, rlat, rlon):
        from bhee.pooling import nearest
        i, j = nearest(lat, rlat), nearest(lon, rlon)
        ok_i, ok_j = i >= 0, j >= 0
        b = ref[np.ix_(ok_i, ok_j)].ravel()
        v = [layer[np.ix_(k[ok_i], j[ok_j])].ravel() for k in (i, len(lat) - 1 - i)]
        if b.std() > 0 and all(x.std() > 0 for x in v):
            self.rows.setdefault(name, []).append([np.corrcoef(x, b)[0, 1] for x in v])

    def report(self) -> dict:
        out = {k: dict(zip(("used", "flipped"), np.abs(np.mean(v, 0)).round(4).tolist()), tiles=len(v))
               for k, v in self.rows.items()}
        bad = [k for k, v in out.items() if v["used"] <= v["flipped"]]
        if bad or len(out) < 4:
            raise RuntimeError(f"row order of {bad or 'missing layers'} does not fit the label grid: {out}")
        return out


# ---------------------------------------------------------------- main routine
@torch.no_grad()
def extract(model, compute_loss_fn, test_dataset, device, cfg, logger, out_dir, zone_codes, pred_buffer,
            batch_size: int = 8, file_name: str = "") -> Path:
    import models.training as tr
    base, out = test_dataset.dataset, Path(OPT.bhee_out)
    out.mkdir(parents=True, exist_ok=True)
    model = getattr(model, "module", model).eval()
    names = tr._STATIC_NORM["channels"]
    if names != STATIC_NAMES or tr._STATIC_NORM.get("gpw") is None:
        raise RuntimeError(f"static channels {names} (+gpw) differ from V15's {STATIC_NAMES} (+gpw)")
    meta = {"argv": sys.argv[1:], "options": vars(OPT) | {"bhee_out": str(out)}, "static_norm": tr._STATIC_NORM}
    if OPT.check_dump:
        meta["reproduced"] = check_dump(model, compute_loss_fn, test_dataset, device, cfg, logger, zone_codes, pred_buffer)
    if OPT.check_npz:
        meta["reproduced"] = check_npz(model, compute_loss_fn, test_dataset, device, cfg, logger, zone_codes, pred_buffer)
    pools = {k: getattr(model, f"{k}_pool", "tile") for k in ("era5", "static", "lc")}
    if len(set(pools.values())) != 1:
        raise RuntimeError(f"mixed poolings are not supported: {pools}")
    district = pools["era5"] == "district"
    if OPT.encoder == "random":
        randomise(model, OPT.random_seed)

    weeks = pd.DatetimeIndex([t for t, _ in base.time_pairs])
    T = base.era5.T_max
    codes = np.r_[-1, np.asarray(zone_codes)]             # district k (1..N) has code zone_codes[k - 1]
    N = len(codes)
    ref = pd.Timestamp(f"{OPT.static_year}-12-01")
    t_ref = weeks[weeks.searchsorted(ref)]
    tiles = [Tile(base, base.spatial_queries[int(s)], device) for s in sorted({int(s) for s, _ in base.valid_indices})]
    tiles = [(t, p) for t in tiles if (p := t.pooler(t_ref)) is not None]
    if OPT.max_tiles:
        tiles = tiles[:OPT.max_tiles]
    logger.info(f"bhee: {len(tiles)} tiles, {N - 1} districts, {len(weeks)} weeks")

    # ERA5 windows of T weeks that tile the calendar without overlap. Row t holds the newest ERA5 week of V15's input
    # for target week t: the bin (t - 7 d, t], i.e. its last day is the first day of week t. A forecast issued at the
    # end of week s may therefore use rows <= s.
    ends = [k for k in range(T, len(weeks), T)]
    if ends[-1] != len(weeks) - 1:
        ends.append(len(weeks) - 1)

    if OPT.encoder == "random":
        calibrate_bn(model, tiles, weeks, ends, t_ref, logger)

    if district:
        torch.save(model.med_branch.state_dict(), out / "med_branch.pt")

    acc = {p: {} for p in POOLS}
    chk = OrientationCheck()

    def add(name, fmap, lat, lon, pooler, shape, at=(), valid=None):
        f = fmap[..., :len(lat), :len(lon)]
        A = f.reshape(f.shape[0], -1).T.float().cpu().numpy()        # [cells, C]
        for p, (W, w) in pooler.cell_weights(lat, lon, valid).items():
            acc[p].setdefault(name, DistrictAccumulator(N, shape)).add(pooler.zones, W @ A, w, at)

    for n, (tile, pooler) in enumerate(tiles):
        land = (tile.zone >= 0).astype(float)
        rlat, rlon = tile.zlat, tile.zlon
        # ERA5: weekly maps
        done = np.zeros(len(weeks), bool)
        for e in ends:
            x, lat, lon = tile.era5(weeks[e], OPT.zero_location)
            if x is None:
                continue
            fm = era5_map(model, x)
            if district:
                gated = fm * model.med_branch.spatial_attn(fm)
                z, zla, zlo = tile.zone_map()
                v = model.med_branch.forward_districts(torch.cat([x, tile.loc.expand(T, -1, -1, -1)], 1)[None], z)[1][0]
                if x[:, :-6].flatten(1).any(1).all():          # complete windows only
                    add("era5_vec", v, zla, zlo, pooler, (len(weeks), v.shape[0]), at=(e,))
            valid = (x[-1, :-6].abs().sum(0) > 0).cpu().numpy()[:len(lat), :len(lon)]
            if e == ends[-2]:
                chk.add("era5", valid.astype(float), lat, lon, land, rlat, rlon)
            for j in range(T):
                k = e - (T - 1 - j)
                if done[k] or not bool(x[j, :-6].any()):
                    continue
                done[k] = True
                add("era5", fm[j], lat, lon, pooler, (len(weeks), fm.shape[1]), at=(k,), valid=valid)
                if district:
                    add("era5_gated", gated[j], lat, lon, pooler, (len(weeks), fm.shape[1]), at=(k,), valid=valid)
        # land cover and static stack
        x, lat, lon = tile.landcover(OPT.static_year)
        raw = torch.nan_to_num(x, nan=0.0)
        a = raw[0, :len(lat), :len(lon)].numpy()
        chk.add("lc", ((a > 0) & (a < 17)).astype(float), lat, lon, land, rlat, rlon)
        ids = raw[0].long().clamp(0, 18)
        add("raw_lc", F.one_hot(ids, 19).permute(2, 0, 1).float(), lat, lon, pooler, (19,))
        add("lc", lc_map(model, raw[None].to(device))[0], lat, lon, pooler, (64,))
        if district:
            z, zla, zlo = tile.zone_map()
            v = model.lc_branch.forward_districts(raw[None].to(device), z)[1][0]
            add("lc_vec", v, zla, zlo, pooler, (v.shape[0],))
        x, lat, lon = tile.static(t_ref)
        if district:
            v = model.static_branch.forward_districts(x, z)[1][0]
            add("static_vec", v, zla, zlo, pooler, (v.shape[0],))
        chk.add("static", x[0, 1, :len(lat), :len(lon)].cpu().numpy(), lat, lon, land, rlat, rlon)
        add("raw_static", x[0, 1:], lat, lon, pooler, (x.shape[1] - 1,))
        for g, ch in STATIC_GROUPS.items():
            m = torch.zeros(x.shape[1], device=device)
            m[list(ch)] = 1
            add(g, static_map(model, x * m[None, :, None, None])[0], lat, lon, pooler, (32,))
        # night lights: mean feature over the 12 months of static_year
        for month in pd.date_range(f"{OPT.static_year}-01-01", periods=12, freq="MS"):
            x, lat, lon = tile.viirs(month)
            x = torch.nan_to_num(x, nan=0.0)
            with torch.amp.autocast(device_type=cfg.get("device", "cuda"), enabled=cfg.get("amp", True)):
                fm = viirs_map(model, x[None].to(device))[0].float()
            step = x.shape[-1] // fm.shape[-1]
            la = tile_axis(tile.y.start, tile.y.stop, fm.shape[-2], descending=True)
            lo = tile_axis(tile.x.start, tile.x.stop, fm.shape[-1])
            add("viirs", fm, la, lo, pooler, (fm.shape[0],))
            add("raw_viirs", torch.log1p(F.avg_pool2d(x.clamp(min=0)[None], step))[0], la, lo, pooler, (x.shape[0],))
            if month.month == 12:
                light = torch.log1p(F.avg_pool2d(x[:1].clamp(min=0)[None], step))[0, 0].numpy()
                chk.add("viirs", light, la, lo, np.log1p(tile.pop), rlat, rlon)
        if n % 10 == 0:
            logger.info(f"bhee: tile {n}/{len(tiles)}")

    for name in acc[POOLS[0]]:
        arr = {p: acc[p][name].result()[1:] for p in POOLS}
        np.savez_compressed(out / f"{name}.npz", zone=codes[1:], week=weeks.values, **arr)
    meta["orientation"] = chk.report() if len(tiles) >= MIN_TILES_CHECK else "too few tiles"
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    logger.info(f"bhee: wrote {sorted(acc[POOLS[0]])} to {out}; orientation {meta['orientation']}")
    return out


def check_dump(model, compute_loss_fn, test_dataset, device, cfg, logger, zone_codes, pred_buffer) -> dict:
    """Re-score 48 samples of the split that made OPT.check_dump, with V15's own inputs (no lags)."""
    from models.test_dump_weekly import _bhee_original_run as run
    base = test_dataset.dataset
    lags = {k: getattr(base, k) for k in ("viirs_lag_months", "lc_lag_years") if hasattr(base, k)}
    for k in lags:
        setattr(base, k, 0)
    idx = np.asarray(test_dataset.indices)
    pick = np.random.default_rng(0).choice(idx, 48, replace=False)
    try:
        run(model, compute_loss_fn, torch.utils.data.Subset(base, pick.tolist()), device, cfg, logger,
            Path(OPT.bhee_out), zone_codes, pred_buffer, batch_size=8, file_name="check_predictions.parquet")
    finally:
        for k, v in lags.items():
            setattr(base, k, v)
    a = pd.read_parquet(Path(OPT.bhee_out) / "check_predictions.parquet")
    b = pd.read_parquet(OPT.check_dump)
    key = ["zone", "week", "share_r"]
    a, b = (d.assign(share_r=d["share"].round(3)).drop_duplicates(key) for d in (a, b))
    m = a.merge(b, on=key, suffixes=("", "_old"))
    err = float(np.median(np.abs(np.log(m["lam"].clip(1e-6)) - np.log(m["lam_old"].clip(1e-6)))))
    res = {"rows": len(m), "median_abs_log_ratio": err}
    logger.info(f"bhee: reproduced dump {res}")
    if len(m) < 50 or err > 0.02:
        raise RuntimeError(f"existing V15 predictions are not reproduced: {res}")
    return res


def check_npz(model, compute_loss_fn, test_dataset, device, cfg, logger, zone_codes, pred_buffer) -> dict:
    """Re-score 300 test samples and compare with test_predictions_<year>_rank*.npz, written by the training job itself.
    Those files have no week: rows are matched on district and scaled count, using only pairs that occur once in both."""
    from models.test_dump_weekly import _bhee_original_run as run
    base, idx = test_dataset.dataset, np.asarray(test_dataset.indices)
    pick = np.random.default_rng(0).choice(idx, min(300, len(idx)), replace=False)
    run(model, compute_loss_fn, torch.utils.data.Subset(base, pick.tolist()), device, cfg, logger,
        Path(OPT.bhee_out), zone_codes, pred_buffer, batch_size=8, file_name="check_predictions.parquet")
    a = pd.read_parquet(Path(OPT.bhee_out) / "check_predictions.parquet")
    a["year"] = pd.to_datetime(a["week"]).dt.year
    b = []
    for f in sorted(Path(OPT.check_npz).glob("test_predictions_20*_rank*.npz")):
        n = np.load(f)
        b.append(pd.DataFrame({"zone": n["zone_codes"][n["zone_idx"] - 1], "y": n["y"], "lam": n["lam"],
                               "year": int(f.stem.split("_")[2])}))
    if not b:
        raise RuntimeError(f"no test_predictions_*.npz in {OPT.check_npz}")
    key = ["zone", "year", "yr"]
    a, b = (d.assign(yr=d["y"].round(4)).drop_duplicates(key, keep=False) for d in (a, pd.concat(b)))
    m = a[a["y"] % 1 != 0].merge(b, on=key, suffixes=("", "_old"))       # fractional counts identify the tile as well
    err = float(np.median(np.abs(np.log(m["lam"].clip(1e-6)) - np.log(m["lam_old"].clip(1e-6))))) if len(m) else np.inf
    res = {"rows": len(m), "median_abs_log_ratio": err}
    logger.info(f"bhee: reproduced the training job's test predictions {res}")
    if len(m) < 50 or err > 0.02:
        raise RuntimeError(f"existing V15 predictions are not reproduced: {res}")
    return res


def calibrate_bn(model, tiles, weeks, ends, t_ref, logger) -> None:
    """Batch-norm running statistics of a random encoder, averaged over real inputs."""
    bn = [m for b in (model.med_branch, model.static_branch) for m in b.modules()
          if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bn:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    rng = np.random.default_rng(0)
    for i in rng.choice(len(tiles), min(60, len(tiles)), replace=False):
        x, _, _ = tiles[i][0].era5(weeks[int(rng.choice(ends))], OPT.zero_location)
        if x is not None:
            era5_map(model, x)
        static_map(model, tiles[i][0].static(t_ref)[0])
    for m in bn:
        m.eval()
    logger.info("bhee: batch-norm statistics of the random encoder estimated")


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--bhee_out", required=True)
    ap.add_argument("--encoder", choices=("trained", "random"), default="trained")
    ap.add_argument("--random_seed", type=int, default=0)
    ap.add_argument("--zero_location", action="store_true")
    ap.add_argument("--static_year", type=int, default=2018, help="land cover and night-light year (<= training end)")
    ap.add_argument("--check_dump", default=None, help="existing test_predictions_weekly.parquet of the same checkpoint")
    ap.add_argument("--check_npz", default=None, help="run folder with the test_predictions_*.npz of the same checkpoint")
    ap.add_argument("--max_tiles", type=int, default=0, help="debug run on the first tiles")
    ns, rest = ap.parse_known_args()
    vars(OPT).update(vars(ns))
    import models.test_dump_weekly as tdw
    import models.training as tr
    tdw._bhee_original_run = tdw.run
    tdw.run = extract
    # training.py builds its config in the __main__ block: run that block against the imported module's functions
    sys.argv = [tr.__file__, *rest, "--test_only", "--dump_weekly_dir", ns.bhee_out, "--dump_weekly_split", "test"]
    run_main_block(tr)


def run_main_block(module) -> None:
    """Execute `if __name__ == "__main__":` of an already imported module inside its own namespace, so that module
    globals (static normalisation, zone table) are the ones extract() reads."""
    import ast
    tree = ast.parse(Path(module.__file__).read_text())
    blocks = [n for n in tree.body if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
              and getattr(n.test.left, "id", "") == "__name__"]
    if len(blocks) != 1:
        raise RuntimeError("training.py: expected one __main__ block")
    exec(compile(ast.Module(body=blocks[0].body, type_ignores=[]), module.__file__, "exec"), module.__dict__)


if __name__ == "__main__":
    main()
