"""
GPW Batch Exposure / Case Variance Diagnostic
==============================================

For each simulated training batch compute:
  E_batch = Σ_zones Σ_i P_i     (total population exposure in the batch)
  Y_batch = Σ_zones Y_z          (total dengue cases in the batch)

Simulates the same spatial tile sampling as the training DataLoader:
  - batch_size=4 random 86×86 crops from the admin NC grid
  - population comes from GPWv4 (downsampled to admin resolution)
  - cases come from the dengue_cases NC (mean over time)

If CV(E_batch) >> CV(Y_batch) the exposure variance is the problem:
the Poisson gradient ∂NLL/∂ŷ_i ∝ P_i(exp(ŷ_i) - Y_z/λ_z) blows up
in high-population batches independently of prediction quality.

Usage (on SpaceHPC):
    cd /lustre/projects/1001/rdercole/dengue-africa
    PYTHONPATH=src uv run --no-sync python src/diagnostics/gpw_batch_variance.py \\
        --gpw_path data/GPWv4_latin_america \\
        --admin_path data/dengue_cases \\
        --out_dir diagnostics_out/gpw_batch_variance
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.ndimage import zoom as _zoom


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gpw_path",   required=True)
    p.add_argument("--admin_path", required=True)
    p.add_argument("--gpw_year",   type=int, default=2020)
    p.add_argument("--n_batches",  type=int, default=2000,
                   help="Number of batches to simulate (default 2000)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--crop_size",  type=int, default=86,
                   help="Spatial crop size in admin-grid pixels (matches model output)")
    p.add_argument("--out_dir",    default="diagnostics_out/gpw_batch_variance")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_gpw_raw(gpw_path: Path, year: int):
    """Load GPWv4 population_count [H_gpw, W_gpw], lat [H_gpw], lon [W_gpw]."""
    gpw_path = Path(gpw_path)
    year_re = re.compile(r"GPWv4.*?(\d{4})\.nc$")
    indexed = {}
    for f in sorted(gpw_path.glob("GPWv4*.nc")):
        m = year_re.search(f.name)
        if m:
            indexed[int(m.group(1))] = f
    if not indexed:
        raise RuntimeError(f"No GPWv4*.nc under {gpw_path}")
    chosen = min(indexed.keys(), key=lambda y: abs(y - year))
    print(f"  GPWv4 epoch {chosen}: {indexed[chosen].name}")
    ds = xr.open_dataset(indexed[chosen])
    pop = np.asarray(ds["population_count"].values, dtype=np.float32)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    ds.close()
    pop = np.nan_to_num(pop, nan=0.0); pop = np.clip(pop, 0, None)
    if lat[0] < lat[-1]:         # ensure north-first
        lat = lat[::-1]; pop = pop[::-1, :]
    return pop, lat, lon


def load_admin(admin_path: Path):
    """
    Load zone map and per-time-step case counts from dengue_cases NC files.
    Returns:
      zone_map  [H, W]     int32 zone IDs (NaN → -1)
      cases_mean [H, W]    float32 mean dengue_total across all time steps
      lat [H], lon [W]     coordinate arrays (lat descending)
    """
    admin_path = Path(admin_path)
    nc_files = sorted(admin_path.glob("dengue_admin2_cases_*.nc"))
    if not nc_files:
        raise RuntimeError(f"No dengue NC files under {admin_path}")

    print(f"  Loading {len(nc_files)} admin NC files ...")
    ds = xr.open_mfdataset(nc_files, combine="by_coords")

    lat_name = next((k for k in ("lat", "latitude", "y") if k in ds.coords), None)
    lon_name = next((k for k in ("lon", "longitude", "x") if k in ds.coords), None)

    lat = np.asarray(ds.coords[lat_name].values, dtype=np.float64)
    lon = np.asarray(ds.coords[lon_name].values, dtype=np.float64)

    # FAO_GAUL_code may have a time dim — take first slice (it's static)
    zone_var = ds["FAO_GAUL_code"]
    if "time" in zone_var.dims:
        zone_var = zone_var.isel(time=0)
    zone_raw = np.asarray(zone_var.values, dtype=np.float64)

    # dengue_total: mean over all time steps → [H, W]
    cases_mean = np.asarray(ds["dengue_total"].mean("time").values, dtype=np.float32)

    ds.close()

    # North-first
    if lat[0] < lat[-1]:
        lat = lat[::-1]
        zone_raw = zone_raw[::-1, :]
        cases_mean = cases_mean[::-1, :]

    zone_map = np.where(np.isfinite(zone_raw), zone_raw.astype(np.int32), -1)
    return zone_map, cases_mean, lat, lon


def downsample_gpw_to_admin(pop_gpw, gpw_lat, gpw_lon, adm_lat, adm_lon):
    """
    Downsample GPWv4 (fine, ~1 km) to admin NC resolution (~4–5 km).
    Uses bilinear zoom; total population is scaled to conserve mass.
    """
    H_tgt, W_tgt = len(adm_lat), len(adm_lon)
    H_src, W_src = pop_gpw.shape

    # Crop GPW to admin lat/lon extent first (trim ocean/polar areas)
    lat_lo, lat_hi = adm_lat.min(), adm_lat.max()
    lon_lo, lon_hi = adm_lon.min(), adm_lon.max()

    r_mask = (gpw_lat >= lat_lo) & (gpw_lat <= lat_hi)
    c_mask = (gpw_lon >= lon_lo) & (gpw_lon <= lon_hi)
    pop_crop = pop_gpw[np.ix_(r_mask, c_mask)]

    if pop_crop.size == 0:
        print("  WARNING: GPW and admin extents don't overlap — using full GPW grid")
        pop_crop = pop_gpw

    print(f"  Downsampling GPWv4 {pop_crop.shape} → admin {(H_tgt, W_tgt)} ...")
    total_before = pop_crop.sum()

    zy = H_tgt / pop_crop.shape[0]
    zx = W_tgt / pop_crop.shape[1]
    pop_admin = _zoom(pop_crop, (zy, zx), order=1, prefilter=False)
    pop_admin = np.clip(pop_admin, 0, None).astype(np.float32)

    # Rescale to conserve total population
    total_after = pop_admin.sum()
    if total_after > 0:
        pop_admin *= (total_before / total_after)

    print(f"  Total pop before: {total_before:,.0f}  after: {pop_admin.sum():,.0f}")
    return pop_admin


# ---------------------------------------------------------------------------
# Batch simulation
# ---------------------------------------------------------------------------

def unique_zone_cases(zone_crop, cases_crop):
    """
    Sum case counts for unique zones present in this crop.
    Each zone is counted once regardless of how many pixels it covers.
    """
    valid = zone_crop >= 0
    if not valid.any():
        return 0.0
    zids = zone_crop[valid]
    # For each unique zone, grab the first pixel's case value
    # (all pixels in the same zone have the same cases_mean value)
    _, first_idx = np.unique(zids, return_index=True)
    return float(np.nansum(cases_crop[valid][first_idx]))


def simulate_batches(pop_admin, zone_map, cases_mean, n_batches, batch_size, crop_size, rng):
    H, W = pop_admin.shape
    if H < crop_size or W < crop_size:
        raise ValueError(f"Admin grid {H}×{W} smaller than crop {crop_size}×{crop_size}")

    E_list, Y_list = [], []
    for _ in range(n_batches):
        E_batch = 0.0
        Y_batch = 0.0
        for _ in range(batch_size):
            r = rng.integers(0, H - crop_size)
            c = rng.integers(0, W - crop_size)
            pop_crop   = pop_admin[r:r+crop_size, c:c+crop_size]
            zone_crop  = zone_map [r:r+crop_size, c:c+crop_size]
            cases_crop = cases_mean[r:r+crop_size, c:c+crop_size]

            E_batch += float(pop_crop.sum())
            Y_batch += unique_zone_cases(zone_crop, cases_crop)

        E_list.append(E_batch)
        Y_list.append(Y_batch)

    return np.array(E_list, dtype=np.float64), np.array(Y_list, dtype=np.float64)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _cv(x):
    return x.std() / x.mean() if x.mean() > 0 else float("nan")


def plot_distributions(E, Y, out_dir):
    out_dir = Path(out_dir)

    # --- histogram of E_batch ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(E / 1e6, bins=60, color="#1565C0", edgecolor="none", alpha=0.85)
    ax.set_xlabel("$E_{\\mathrm{batch}}$ — total exposure (millions of people)", fontsize=12)
    ax.set_ylabel("Number of batches", fontsize=12)
    ax.set_title(f"Batch exposure distribution  (n={len(E):,} batches, BS={args.batch_size})", fontsize=13)
    cv_e = _cv(E)
    ax.text(0.97, 0.95,
            f"Mean: {E.mean()/1e6:.2f}M\nMedian: {np.median(E)/1e6:.2f}M\n"
            f"p5–p95: [{np.percentile(E,5)/1e6:.2f}M – {np.percentile(E,95)/1e6:.2f}M]\n"
            f"CV = {cv_e:.2f}  |  ratio p95/p5 = {np.percentile(E,95)/max(np.percentile(E,5),1):.1f}×",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    fig.tight_layout()
    path = out_dir / "E_batch_histogram.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Saved: {path}")

    # --- histogram of Y_batch ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(Y, bins=60, color="#B71C1C", edgecolor="none", alpha=0.85)
    ax.set_xlabel("$Y_{\\mathrm{batch}}$ — total cases (weekly)", fontsize=12)
    ax.set_ylabel("Number of batches", fontsize=12)
    ax.set_title(f"Batch case count distribution  (n={len(Y):,} batches, BS={args.batch_size})", fontsize=13)
    cv_y = _cv(Y)
    ax.text(0.97, 0.95,
            f"Mean: {Y.mean():.1f}\nMedian: {np.median(Y):.1f}\n"
            f"p5–p95: [{np.percentile(Y,5):.1f} – {np.percentile(Y,95):.1f}]\n"
            f"CV = {cv_y:.2f}  |  ratio p95/p5 = {np.percentile(Y,95)/max(np.percentile(Y,5),1):.1f}×",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    fig.tight_layout()
    path = out_dir / "Y_batch_histogram.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Saved: {path}")

    # --- scatter E vs Y ---
    fig, ax = plt.subplots(figsize=(7, 6))
    # Sample at most 1000 points for readability
    idx = np.random.choice(len(E), size=min(1000, len(E)), replace=False)
    ax.scatter(E[idx] / 1e6, Y[idx], s=4, alpha=0.3, color="#4A148C")
    ax.set_xlabel("$E_{\\mathrm{batch}}$ (millions)", fontsize=12)
    ax.set_ylabel("$Y_{\\mathrm{batch}}$ (total cases)", fontsize=12)
    ax.set_title("Exposure vs Cases per Batch", fontsize=13)
    # Pearson r
    r = np.corrcoef(E, Y)[0, 1]
    ax.text(0.03, 0.97, f"Pearson r = {r:.3f}", transform=ax.transAxes,
            va="top", fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    fig.tight_layout()
    path = out_dir / "E_vs_Y_scatter.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Saved: {path}")

    # --- incidence rate per batch ---
    incidence = Y / np.where(E > 0, E, np.nan)  # Y / E  (cases per person per week)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(incidence * 1e5, bins=60, color="#2E7D32", edgecolor="none", alpha=0.85)
    ax.set_xlabel("Batch incidence rate  (cases per 100k people per week)", fontsize=12)
    ax.set_ylabel("Number of batches", fontsize=12)
    ax.set_title("Y/E per Batch — should be ~constant for stable Poisson loss", fontsize=13)
    cv_i = _cv(incidence[np.isfinite(incidence)])
    ax.text(0.97, 0.95,
            f"CV(Y/E) = {cv_i:.2f}\n"
            f"p5–p95: [{np.nanpercentile(incidence,5)*1e5:.3f} – {np.nanpercentile(incidence,95)*1e5:.3f}]",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    fig.tight_layout()
    path = out_dir / "incidence_rate_histogram.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Saved: {path}")


def write_summary(E, Y, out_dir):
    incidence = Y / np.where(E > 0, E, np.nan)
    cv_e = _cv(E); cv_y = _cv(Y)
    cv_i = _cv(incidence[np.isfinite(incidence)])
    r = np.corrcoef(E, Y)[0, 1]
    p5e, p95e = np.percentile(E, 5), np.percentile(E, 95)
    p5y, p95y = np.percentile(Y, 5), np.percentile(Y, 95)

    lines = [
        "GPW Batch Exposure / Case Variance — Summary",
        "=" * 50,
        f"Simulated batches: {len(E):,}  |  batch_size={args.batch_size}  |  crop={args.crop_size}×{args.crop_size}",
        "",
        "E_batch (total population exposure per batch)",
        f"  Mean:          {E.mean()/1e6:.2f}M",
        f"  Median:        {np.median(E)/1e6:.2f}M",
        f"  p5 – p95:      {p5e/1e6:.2f}M – {p95e/1e6:.2f}M",
        f"  CV:            {cv_e:.3f}",
        f"  p95/p5 ratio:  {p95e/max(p5e,1):.1f}×",
        "",
        "Y_batch (total dengue cases per batch, avg over years)",
        f"  Mean:          {Y.mean():.2f}",
        f"  Median:        {np.median(Y):.2f}",
        f"  p5 – p95:      {p5y:.2f} – {p95y:.2f}",
        f"  CV:            {cv_y:.3f}",
        f"  p95/p5 ratio:  {p95y/max(p5y,1):.1f}×",
        "",
        "Y/E (batch incidence rate)",
        f"  CV(Y/E):       {cv_i:.3f}",
        f"  Pearson r(E,Y): {r:.3f}",
        "",
        "Diagnosis:",
        f"  CV(E) = {cv_e:.2f}, CV(Y) = {cv_y:.2f}, CV(Y/E) = {cv_i:.2f}",
        "",
        "  CV(E) >> CV(Y) → exposure variance dominates; Poisson loss gradient",
        "  magnitude varies by batch even when predictions are equally good.",
        "  High CV(Y/E) → incidence rate varies across batches (heterogeneous",
        "  epidemiology), compounding optimiser instability.",
    ]
    text = "\n".join(lines)
    out_path = Path(out_dir) / "summary.txt"
    out_path.write_text(text + "\n")
    print(f"\n  Saved: {out_path}")
    print(); print(text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

args = None   # set in main so plot functions can reference it

def main():
    global args
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Loading GPWv4 population ...")
    pop_gpw, gpw_lat, gpw_lon = load_gpw_raw(args.gpw_path, args.gpw_year)
    print(f"      GPWv4 grid: {pop_gpw.shape}, total pop: {pop_gpw.sum()/1e6:.1f}M")

    print("\n[2/5] Loading Admin2 zone map + cases ...")
    zone_map, cases_mean, adm_lat, adm_lon = load_admin(args.admin_path)
    print(f"      Admin grid: {zone_map.shape}")

    print("\n[3/5] Downsampling GPWv4 to admin grid resolution ...")
    pop_admin = downsample_gpw_to_admin(pop_gpw, gpw_lat, gpw_lon, adm_lat, adm_lon)
    print(f"      Pop-admin grid: {pop_admin.shape}")

    print(f"\n[4/5] Simulating {args.n_batches:,} batches "
          f"(BS={args.batch_size}, crop={args.crop_size}×{args.crop_size}) ...")
    rng = np.random.default_rng(seed=42)
    E, Y = simulate_batches(pop_admin, zone_map, cases_mean,
                            args.n_batches, args.batch_size, args.crop_size, rng)
    print(f"      Done.  E range: [{E.min()/1e6:.2f}M – {E.max()/1e6:.2f}M]  "
          f"Y range: [{Y.min():.1f} – {Y.max():.1f}]")

    print("\n[5/5] Plotting and saving ...")
    plot_distributions(E, Y, out_dir)
    write_summary(E, Y, out_dir)
    print(f"\nAll outputs in: {out_dir}/")


if __name__ == "__main__":
    main()
