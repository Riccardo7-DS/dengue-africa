import argparse

def tabular_dataset_pipeline(sample=False):
    from definitions import DATA_PATH
    from pathlib import Path
    import xarray as xr
    import pandas as pd
    import numpy as np
    from eo_data import read_predict_arbodata
    from tqdm import tqdm
    from modis_majortom.utils import prepare
    from dask.diagnostics import ProgressBar
    from eo_data import load_nightlights_data
    from modis_majortom.utils import init_logging

    logger = init_logging(log_file="dengue_pipeline.log", verbose=False)

    n_sample_points = 50
    n_sample_times = 10

    # ------------------------------
    # 1. Load dengue risk data
    # ------------------------------
    risk_data_path = Path(DATA_PATH) / "riskmaps/intermediate_datasets/Arbo_model_fit_data.rds"
    df_arbo = read_predict_arbodata(risk_data_path, model="GAM")

    lon_min, lon_max = -83.1, -55.1
    lat_min, lat_max = -28.8, 13.4

    df_filtered = df_arbo[
        (df_arbo["Longitude"].between(lon_min, lon_max)) &
        (df_arbo["Latitude"].between(lat_min, lat_max))
    ].reset_index(drop=True)

    if sample:
        df_filtered = df_filtered.sample(n=min(n_sample_points, len(df_filtered)), random_state=42).reset_index(drop=True)

    df_risk = df_filtered[["pred_dengue_risk", "Latitude", "Longitude"]].copy()
    df_risk["location_id"] = range(len(df_risk))

    tif_dir = DATA_PATH / "modis" / "modis_tiles"
    da = load_nightlights_data(tif_dir, n_sample_times= n_sample_times if sample else 0)

    lat_da = xr.DataArray(df_risk["Latitude"].values, dims="points")
    lon_da = xr.DataArray(df_risk["Longitude"].values, dims="points")

    with ProgressBar():
        da = da.rename({"x": "lon", "y": "lat"})
        ds_values = da.interp(lat=lat_da, lon=lon_da, method="nearest").compute()

    times = ds_values.time.values
    # ------------------------------
    # 4. Convert nightlight to long DataFrame
    # ------------------------------
    df_long = pd.DataFrame({
        "location_id": np.repeat(df_risk["location_id"].values, len(ds_values.time)),
        "Latitude": np.repeat(df_risk["Latitude"].values, len(ds_values.time)),
        "Longitude": np.repeat(df_risk["Longitude"].values, len(ds_values.time)),
        "date": np.tile(pd.to_datetime(times), len(df_risk)),
        "nightlight": ds_values.values.T.flatten()
    })

    df_long = df_long.merge(df_risk[["location_id", "pred_dengue_risk"]], on="location_id")
    df_long["year"] = df_long["date"].dt.year
    df_long["month"] = df_long["date"].dt.month
    df_long["week"] = df_long["date"].dt.isocalendar().week

    # ------------------------------
    # 5. Load ERA5 data
    # ------------------------------
    era5_dir = DATA_PATH / "ERA5"
    years_needed = range(df_long["year"].min(), df_long["year"].max() + 1)
    era5_dfs = []

    for y in tqdm(years_needed, desc="Processing ERA5 years"):
        era5_file = era5_dir / f"era5land_latin_america_{y}.nc"
        if not era5_file.exists():
            logger.warning(f"ERA5 file not found for year {y}")
            continue

        ds_era = xr.open_dataset(era5_file, chunks={"lat":100,"lon":100,"time":30})
        if "valid_time" in ds_era.dims:
            ds_era = ds_era.rename({"valid_time": "time"})
        ds_era = prepare(ds_era)
        ds_era = ds_era.sel(lat=slice(lat_max, lat_min), lon=slice(lon_min, lon_max))

        if sample:
            ds_era = ds_era.isel(time=slice(0, n_sample_times))

        with ProgressBar():
            ds_points = ds_era.interp(lat=lat_da, lon=lon_da, method="nearest").compute()

        if ds_points.time.size == 0:
            continue

        df_vars = pd.DataFrame({
            "location_id": np.repeat(df_risk["location_id"].values, len(ds_points.time)),
            "date": np.tile(pd.to_datetime(ds_points.time.values), len(df_risk)),
        })

        for var in ds_points.data_vars:
            df_vars[var] = ds_points[var].values.T.flatten()

        era5_dfs.append(df_vars)

    if era5_dfs:
        df_era5 = pd.concat(era5_dfs, axis=0, ignore_index=True)
        df_era5 = df_era5.groupby(["location_id", "date"]).first().reset_index()
        df_long = df_long.merge(df_era5, on=["location_id", "date"], how="left")

    # ------------------------------
    # 6. Export
    # ------------------------------
    output_file = DATA_PATH / ("ml_ready_dataframe_sample.parquet" if sample else "ml_ready_dataframe.parquet")
    df_long.to_parquet(output_file, index=False)
    logger.info(f"ML-ready dataframe saved to: {output_file}")
    logger.info(df_long.head())





def load_checkpoint(checkpoint_dir, model, optimizer, scheduler, device):
    """Load checkpoint from specified directory.
    
    Args:
        checkpoint_dir: Path to checkpoint directory (e.g., checkpoints/checkpoint_epoch_5)
        model: Model to load state into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        device: Device to load tensors to
        
    Returns:
        Starting epoch number
    """
    import torch
    import os
    from pathlib import Path
    import logging
    logger = logging.getLogger(__name__)
    
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Find metadata file
    metadata_files = list(checkpoint_dir.glob("metadata_epoch_*.pth"))
    if not metadata_files:
        raise FileNotFoundError(f"No metadata file found in {checkpoint_dir}")
    
    metadata_path = metadata_files[0]
    metadata = torch.load(metadata_path, map_location=device)
    epoch = metadata['epoch']
    
    logger.info(f"Loading checkpoint from epoch {epoch}...")
    
    # Load each component
    for key, path in metadata['components'].items():
        if not os.path.exists(path):
            logger.warning(f"Component file not found: {path}")
            continue
            
        state_dict = torch.load(path, map_location=device)
        
        if 'model_state' in key:
            model.load_state_dict(state_dict)
            logger.info("Loaded model state")
        elif 'optimizer_state' in key:
            optimizer.load_state_dict(state_dict)
            logger.info("Loaded optimizer state")
        elif 'scheduler_state' in key:
            scheduler.load_state_dict(state_dict)
            logger.info("Loaded scheduler state")
    
    return epoch


def main(config: dict | None = None, checkpoint_epoch: int | None = None, sample: bool = False, fillna: bool = False):
    
    import logging
    import re
    import gc
    from pathlib import Path
    from types import SimpleNamespace
    from datetime import datetime
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch.utils.data import DataLoader, random_split
    import xarray as xr

    from models import (
        VIIRSData,
        ERA5Daily,
        StaticLayer,
        XarraySpatioTemporalDataset,
        DengueDataset,
        DenguePredictor,
        collate_skip_none,
    )
    from models.model_utils import (
        masked_custom_loss,
        EarlyStopping,
        nan_checks_replace,
        debug_nan,
        standardize_tensor,
        export_batches,
        TerrainLayer,
        MultiStaticLayer,
    )
    from definitions import DATA_PATH
    from modis_majortom.utils import latin_box, init_logging

    # Create a simple namespace to mimic args for backward compatibility
    from types import SimpleNamespace
    args = SimpleNamespace(sample=sample, fillna=fillna)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    default_config = {
        "batch_size": 32,
        "grad_accum_steps": 1,
        "num_epochs": 20,
        "learning_rate": 1e-4,
        "train_split": 0.8,
        "patience": 5,
        "num_workers": 4,
        "prefetch_factor": 1,
        "persistent_workers": False,
        "pin_memory": True,
        "amp": True,
        "grad_clip": 1.0,
        "memory_cleanup_interval": 100,
        "save_dir": "./checkpoints",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    if config is not None:
        default_config.update(config)
    cfg = default_config

    device = torch.device(cfg["device"])
    
    # Handle DDP setup
    is_ddp = cfg.get("ddp", False)
    world_size = None
    
    if is_ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        from models.model_utils import worker
        
        if dist.is_available() and dist.is_initialized():
            device = torch.device(f'cuda:{cfg["local_rank"]}')
            world_size = dist.get_world_size()
        else:
            # Use worker function from model_utils
            class DDPArgs:
                num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
                num_nodes = 1
                node_id = 0
                local_rank = cfg.get("local_rank", 0)
            ddp_args = DDPArgs()
            device, world_size = worker(ddp_args)
        
        torch.cuda.set_device(device)
        logger.info(f"Using DDP: device={device}, world_size={world_size}, local_rank={cfg['local_rank']}")
    else:
        logger.info(f"Using single GPU/CPU: device={device}")
    
    # Handle checkpoint loading or create new run directory
    base_dir = Path(cfg["save_dir"])
    start_epoch = 0
    
    if checkpoint_epoch is not None:
        # Find the most recent run directory
        run_dirs = sorted([d for d in base_dir.glob("run_*") if d.is_dir()])
        if not run_dirs:
            raise FileNotFoundError(f"No previous runs found in {base_dir}")
        
        run_dir = run_dirs[-1]  # Use most recent run
        
        logger_temp = logging.getLogger(__name__)
        logger_temp.info(f"Resuming from run: {run_dir}")
        timestamp = re.search(r"\d{8}_\d{6}", str(run_dir / "logs" / "training.log")).group()
    else:
        # Create unique run directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = base_dir / f"run_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        

    checkpoint_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    plot_dir = run_dir / "plots"
    checkpoint_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    plot_dir.mkdir(exist_ok=True)

    logger = init_logging(log_file=log_dir / "training.log", verbose=False)
    logger.info(f"Starting training run at {timestamp}")
    logger.info(f"Run directory: {run_dir}")

    # ------------------------------------------------------------------
    # Dataset construction
    # ------------------------------------------------------------------
    viirs_data_path = DATA_PATH / "modis" / "VIIRS_nightlight"
    era5_path = DATA_PATH / "ERA5" / "Latin_america"
    risk_raster_path = DATA_PATH / "riskmaps" / "DEN_riskmap_wmean_masked.tif"
    admin_path = DATA_PATH / "dengue_cases" #"weekly_admin2_cases.nc"

    start_date = "2012-01-01"
    end_date = "2023-12-31"

    ds_cases = xr.open_mfdataset(os.path.join(admin_path, "*.nc")).sel(time=slice(start_date, end_date))
    num_zones = len(np.unique(ds_cases["FAO_GAUL_code"].values))

    # if args.sample:
    #     sample_dates = 20
    #     ds_cases = ds_cases.isel(time=slice(0, sample_dates))
        # first_date = ds_cases.isel(time=0)["time"].values
        # last_date = ds_cases.isel(time=-1)["time"].values
    # else:
    #     first_date, last_date = None, None

    y = XarraySpatioTemporalDataset(ds_cases, variables=["dengue_total"], T_max=1)
    x_spatial = XarraySpatioTemporalDataset(ds_cases, variables=["FAO_GAUL_code"], T_max=1)
    era5 = ERA5Daily(era5_path, T_max=63, T_offset=1, min_date=start_date, max_date=end_date)
    viirs = VIIRSData(viirs_data_path, min_date=start_date, max_date=end_date, n_bands=2)
    risk_layer = StaticLayer(risk_raster_path, nodata=-3.3999999521443642e+38)
    static_in_ch = 1
    fao_path = cfg.get("fao_path", None)
    if fao_path in (None, "", "none", "None"):
        fao_path = None
    if fao_path is not None:
        from pathlib import Path as _Path
        _fao = _Path(fao_path)
        elev_layer   = TerrainLayer(_fao / "elevation.tif")
        slope_layer  = TerrainLayer(_fao / "slope_mean.tif")
        static       = MultiStaticLayer([risk_layer, elev_layer, slope_layer])
        static_in_ch = 3
        logger.info(f"FAO terrain loaded from {fao_path} (elevation + slope_mean, static_in_ch=3)")
    else:
        static = risk_layer

    add_static_1km = False
    static_1km = None
    travel_time_path = cfg.get("travel_time_path", None)
    if travel_time_path is not None:
        from pathlib import Path as _Path
        static_1km = TerrainLayer(_Path(travel_time_path))
        add_static_1km = True
        cfg["add_static_1km"] = True
        logger.info(f"Travel-time-to-cities loaded from {travel_time_path} (native resolution, new branch)")

    # Use shared cache directory that persists across runs (not inside run-specific directory)
    shared_cache_dir = base_dir / "dataset_cache"
    full_dataset = DengueDataset(viirs, era5, static, x_spatial, y, bbox=latin_box(),
                                 skip_era5_bounds=True, cache_dir=shared_cache_dir,
                                 num_zones=num_zones, loss_fn=cfg["loss_fn"],
                                 static_1km=static_1km)


    logger.info(f"Dataset bbox clipped to ERA5 valid extent: {full_dataset.bbox}")
    logger.info(f"Full dataset size: {len(full_dataset)}")


    # Train/val split
    train_size = int(cfg["train_split"] * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    def _worker_init_fn(_):
        # Prevent each worker from spawning many OpenMP threads.
        torch.set_num_threads(1)

    train_loader_kwargs = dict(
        dataset=train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=(not is_ddp),  # Use sampler for DDP
        collate_fn=collate_skip_none,
        num_workers=cfg["num_workers"],
        pin_memory=cfg["pin_memory"],
        worker_init_fn=_worker_init_fn if cfg["num_workers"] > 0 else None,
    )
    val_loader_kwargs = dict(
        dataset=val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collate_skip_none,
        num_workers=cfg["num_workers"],
        pin_memory=cfg["pin_memory"],
        worker_init_fn=_worker_init_fn if cfg["num_workers"] > 0 else None,
    )

    if cfg["num_workers"] > 0:
        train_loader_kwargs["persistent_workers"] = cfg["persistent_workers"]
        val_loader_kwargs["persistent_workers"] = cfg["persistent_workers"]
        train_loader_kwargs["prefetch_factor"] = cfg["prefetch_factor"]
        val_loader_kwargs["prefetch_factor"] = cfg["prefetch_factor"]

    # Add DistributedSampler for DDP
    if is_ddp:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=cfg["local_rank"],
            shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=cfg["local_rank"],
            shuffle=False,
        )
        train_loader_kwargs["sampler"] = train_sampler
        val_loader_kwargs["sampler"] = val_sampler
        del train_loader_kwargs["shuffle"]  # Can't use shuffle with sampler

    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)

    # Log DataLoader configuration
    logger.info(
        f"DataLoader config: num_workers={cfg['num_workers']}, "
        f"prefetch_factor={cfg['prefetch_factor']}, "
        f"batch_size={cfg['batch_size']}, "
        f"pin_memory={cfg['pin_memory']}, "
        f"persistent_workers={cfg['persistent_workers']}"
    )

    # ------------------------------------------------------------------
    # Model, optimizer, loss
    # ------------------------------------------------------------------
    
    if cfg.get("titok", False):
        # TiTok with custom settings
        logger.info("Using TiTok model as high res branch")
        model = DenguePredictor(
            use_titok=True,
            high_in_ch=2,
            med_in_ch=18,
            static_in_ch=static_in_ch,
            num_zones=num_zones,
            titok_backbone='vit_base_patch16_224.mae',
            titok_num_latent_tokens=16,
            titok_patch_size=256,
            add_static_1km=add_static_1km,
            zone_embed_dim=cfg.get("zone_embed_dim", 128),
            zone_dropout=cfg.get("zone_dropout", 0.0),
        ).to(device)
    else:
        logger.info("Using Swin model as high res branch")
        model = DenguePredictor(
            swin_model="swin_tiny_patch4_window7_224.ms_in1k",
            high_in_ch=2,
            med_in_ch=18,
            static_in_ch=static_in_ch,
            num_zones=num_zones,
            add_static_1km=add_static_1km,
            zone_embed_dim=cfg.get("zone_embed_dim", 128),
            zone_dropout=cfg.get("zone_dropout", 0.0),
        ).to(device)

    # Wrap model with DDP if enabled
    if is_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[cfg["local_rank"]])
        logger.info(f"Model wrapped with DDP on rank {cfg['local_rank']}")

    
    if cfg["loss_fn"] == "poisson":
        from models import MaskedAdmin2Loss
        criterion = MaskedAdmin2Loss(
            loss_fn=nn.PoissonNLLLoss(log_input=True, reduction='mean'),
            num_zones=num_zones,
            device=device,

        )
    elif cfg["loss_fn"] == "mse":
        criterion = nn.MSELoss(reduction="none")
    else:
        raise ValueError(f"Unsupported loss function: {cfg['loss_fn']}")

    optimizer = AdamW(model.parameters(), lr=cfg["learning_rate"])
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=3, 
        min_lr=1e-6
    )

    # Load checkpoint if specified
    if checkpoint_epoch is not None:
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{checkpoint_epoch}"
        start_epoch = load_checkpoint(checkpoint_path, model, optimizer, scheduler, device)
        logger.info(f"Resuming training from epoch {start_epoch + 1}")

    es_config = SimpleNamespace(patience=cfg["patience"], min_patience=0)
    early_stopper = EarlyStopping(es_config, verbose=True)

    scaler = torch.amp.GradScaler(enabled=cfg["amp"])
    
    # Initialize loss tracking for plotting
    train_losses = []
    val_losses = []

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def align_preds_targets(preds, targets):
        if preds.shape == targets.shape:
            return preds, targets

        if targets.dim() == preds.dim() + 1 and targets.size(1) == 1:
            targets = targets.squeeze(1)

        if preds.dim() == targets.dim() + 1 and preds.size(1) == 1:
            preds = preds.squeeze(1)

        return preds.squeeze(), targets.squeeze()
    
    def process_datasets(datasets, replace_nan=0.0, fill_nans=False, skip_normalize=False):
        
        if fill_nans:
            cleaned = nan_checks_replace(datasets, replace_nan=replace_nan)
        else:
            cleaned = datasets

        if skip_normalize:
            return cleaned
        else:
            return standardize_tensor(cleaned, replace_nan=replace_nan)

    def train_one_epoch(args, is_ddp=False, world_size=None, local_rank=0):
        model.train()
        running_loss = 0.0
        n_batches = 0
        grad_accum_steps = max(1, int(cfg["grad_accum_steps"]))

        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            if batch is None:
                continue

            export_batches(
                batch_idx, epoch,
                 batch, 
                 run_dir,
                 n_export_batches=0 # Set to >0 to export some batches for debugging
            )

            x_high, x_med, x_static, x_cond, y_batch = [
                b.to(device, non_blocking=True) for b in batch
            ]
            x_high, x_med, x_static, x_cond, y_batch = process_datasets(
                [x_high, x_med, x_static, x_cond, y_batch], 
                replace_nan=-2, 
                fill_nans=args.fillna
            )                

            with torch.amp.autocast(enabled=cfg["amp"], device_type=cfg["device"]):
                y_pred = model(x_high, x_med, x_static, x_cond) 
                y_pred, y_batch = align_preds_targets(y_pred, y_batch)

                debug_nan([x_high, x_med, x_static, x_cond, y_pred, y_batch],
                    ['x_high','x_med','x_static','x_cond','y_pred','y_batch'])

                if cfg["loss_fn"] == "poisson":
                    loss = criterion.zone_loss(y_pred, y_batch, x_cond)
                else:
                    mask = torch.isfinite(y_batch).float()
                    loss = masked_custom_loss(criterion, y_pred, y_batch, mask)
                
                # Skip batch if loss is NaN
                if torch.isnan(loss):
                    logger.warning("[train] Loss is NaN, skipping this batch")
                    continue
                else:
                    scaled_loss = loss / grad_accum_steps
                    scaler.scale(scaled_loss).backward()

            if is_ddp:
                torch.distributed.barrier()

            should_step = ((batch_idx + 1) % grad_accum_steps == 0)

            if should_step:
                if cfg["grad_clip"] is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = y_batch.size(0)
            running_loss += loss.item() * bs
            n_batches += bs

            # Drop references promptly to help Python release CPU RAM.
            del x_high, x_med, x_static, x_cond, y_batch, y_pred, loss

            cleanup_every = int(cfg.get("memory_cleanup_interval", 0) or 0)
            if cleanup_every > 0 and (batch_idx + 1) % cleanup_every == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Handle trailing gradients when number of batches is not divisible by grad_accum_steps.
        if n_batches > 0 and (n_batches % grad_accum_steps) != 0:
            if cfg["grad_clip"] is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(1, n_batches)
        
        # Aggregate across DDP replicas
        if is_ddp and world_size is not None:
            loss_tensor = torch.tensor(avg_loss, device=device)
            torch.distributed.all_reduce(loss_tensor)
            avg_loss = loss_tensor.item() / world_size
        
        return avg_loss

    def validate_one_epoch(args, is_ddp=False, world_size=None, local_rank=0):
        model.eval()
        running_loss = 0.0
        n_batches = 0

        with torch.inference_mode():
            for batch_idx, batch in enumerate(val_loader):
                if batch is None:
                    continue

                x_high, x_med, x_static, x_cond, y_batch = [
                    b.to(device, non_blocking=True) for b in batch
                ]
                x_high, x_med, x_static, x_cond, y_batch = process_datasets([x_high, x_med, x_static, x_cond, y_batch], replace_nan=-2, fill_nans=args.fillna)

                with torch.amp.autocast(enabled=cfg["amp"], device_type=cfg["device"]):
                    y_pred = model(x_high, x_med, x_static, x_cond)
                    y_pred, y_batch = align_preds_targets(y_pred, y_batch)

                    if cfg["loss_fn"] == "poisson":
                        loss = criterion.zone_loss(y_pred, y_batch, x_cond)
                    else:
                        mask = torch.isfinite(y_batch).float()
                        loss = masked_custom_loss(criterion, y_pred, y_batch, mask)
                
                # Skip batch if loss is NaN
                if torch.isnan(loss):
                    logger.warning("[validate] Loss is NaN, skipping this batch")
                    continue

                bs = y_batch.size(0)
                running_loss += loss.item() * bs
                n_batches += bs

                del x_high, x_med, x_static, x_cond, y_batch, y_pred, loss

                cleanup_every = int(cfg.get("memory_cleanup_interval", 0) or 0)
                if cleanup_every > 0 and (batch_idx + 1) % cleanup_every == 0:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        if n_batches == 0:
            return float("nan")
        
        avg_loss = running_loss / n_batches
        
        # Aggregate across DDP replicas
        if is_ddp and world_size is not None:
            loss_tensor = torch.tensor(avg_loss, device=device)
            torch.distributed.all_reduce(loss_tensor)
            avg_loss = loss_tensor.item() / world_size
        
        return avg_loss

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    logger.info(f"Starting training from epoch {start_epoch + 1}...")
    
    # Get local_rank for logging
    local_rank = cfg.get("local_rank", 0)
    
    for epoch in range(start_epoch + 1, cfg["num_epochs"] + 1):
        # Update sampler epoch for DDP
        if is_ddp and hasattr(train_loader, 'sampler'):
            train_loader.sampler.set_epoch(epoch)
        
        train_loss = train_one_epoch(args, is_ddp=is_ddp, world_size=world_size, local_rank=local_rank)
        val_loss = validate_one_epoch(args, is_ddp=is_ddp, world_size=world_size, local_rank=local_rank)
        
        # Only log and save from rank 0
        if not is_ddp or local_rank == 0:
            # Track losses for plotting
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            logger.info(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

            plot_learning_curves(train_losses, val_losses, plot_dir, logger)

            model_dict = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }

            early_stopper(val_loss, model_dict, epoch, str(checkpoint_dir))

            if early_stopper.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

    # Cleanup DDP
    if is_ddp:
        import torch.distributed as dist
        dist.destroy_process_group()
        logger.info("DDP process group destroyed")

    logger.info("Training finished.")
    

def plot_learning_curves(train_losses, val_losses, plot_dir, logger):
    # ------------------------------------------------------------------
    # Plot learning curves
    # ------------------------------------------------------------------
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



if __name__ == "__main__":
    import os
    import argparse
    from definitions import ROOT_DIR
    import os
    from dask.diagnostics import ProgressBar
    import torch
    parser = argparse.ArgumentParser(description="Run the dataset preparation pipeline.")
    parser.add_argument("--sample", action="store_true", help="Whether to run in sample mode with fewer points and times for quick testing.")
    parser.add_argument("--ddp", action="store_true", help="training with Distributed Data Parallel")
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank for DDP")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--num_epochs", type=int, default=100, help="Maximum number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate for optimizer")
    parser.add_argument("--fillna", action="store_true", help="Whether to fill NaN values in the dataset with a specified value (e.g., -99)")
    parser.add_argument("--checkpoint", type=int, default=None, help="Epoch number to resume from (loads from most recent run directory)")
    parser.add_argument("--workers", type=int, default=int(os.getenv("NUM_WORKERS", 4)), help="Number of workers for data loading (default 4, increase to 8-12 if training is slow and workers are underutilized)")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="DataLoader prefetch factor per worker (increase to 2-4 if workers are idle, decrease if OOM)")
    parser.add_argument("--no_pin_memory", action="store_true", help="Disable DataLoader pin_memory (use if OOM)")
    parser.add_argument("--no_persistent_workers", action="store_true", help="Disable DataLoader persistent workers (use if workers crash)")
    parser.add_argument("--cleanup_every", type=int, default=50, help="Run periodic RAM cleanup every N batches (0 to disable)")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps (effective batch = batch_size * grad_accum_steps)")
    parser.add_argument("--loss_fn", type=str, choices=["mse", "poisson"], default="mse", help="Loss function to use for training")
    parser.add_argument("--titok", action="store_true", help="Using TiTok model with custom settings instead of Swin for high res branch")
      
    args = parser.parse_args()


    config = {
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "train_split": 0.8,
        "patience": args.patience,
        "num_workers": args.workers,
        "prefetch_factor": args.prefetch_factor,
        "persistent_workers": not args.no_persistent_workers,
        "pin_memory": not args.no_pin_memory,
        "grad_accum_steps": args.grad_accum_steps,
        "memory_cleanup_interval": args.cleanup_every,
        "amp": True,
        "grad_clip": 1.0,
        "save_dir": ROOT_DIR / "checkpoints",
        "loss_fn": args.loss_fn,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "titok": args.titok,
        "ddp": args.ddp,
        "local_rank": args.local_rank,
    }

    # tb = ProgressBar().register()

    main(config=config, checkpoint_epoch=args.checkpoint, sample=args.sample, fillna=args.fillna)