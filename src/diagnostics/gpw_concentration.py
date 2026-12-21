"""
GPW Population Concentration Diagnostics
=========================================

Test 1 — S_z: population concentration per Admin2 zone.
    S_z = sum(top-10% pixel populations) / sum(all pixel populations in zone z)
    S_z → 1 means nearly all population sits in a few pixels.
    S_z → 0.1 means population is spread evenly (expected for uniform distribution).

Test 2 — w_i: pixel contribution to zone-level Poisson loss at ŷ_i = 0.
    At initialization (ŷ_i ≈ constant), contribution weights collapse to:
        w_i = P_i / Σ_{j∈z} P_j
    max(w_i) → 1 means a single pixel drives the entire zone loss gradient.

Both tests operate on the GPWv4 population grid at native resolution (~1km / 30 arcsec),
with Admin2 zone IDs remapped onto the same grid via nearest-neighbour lookup.

Usage (on SpaceHPC):
    cd /lustre/projects/1001/rdercole/dengue-africa
    PYTHONPATH=src uv run --no-sync python src/diagnostics/gpw_concentration.py \\
        --gpw_path data/GPWv4_latin_america \\
        --admin_path data/dengue_cases \\
        --out_dir diagnostics_out/gpw_concentration

Output:
    diagnostics_out/gpw_concentration/
        sz_histogram.png        — histogram of S_z values across Admin2 zones
        wi_histogram.png        — histogram of max(w_i) per zone
        zone_stats.csv          — per-zone table: zone_id, n_pixels, total_pop, S_z, max_wi
        summary.txt             — key statistics for the paper/notes
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="GPW population concentration diagnostics")
    p.add_argument("--gpw_path", required=True,
                   help="Directory containing GPWv4_latin_america_YYYY.nc files")
    p.add_argument("--admin_path", required=True,
                   help="Directory containing dengue_admin2_cases_*.nc files")
    p.add_argument("--gpw_year", type=int, default=2020,
                   help="GPWv4 epoch year to use (default: 2020 = most recent)")
    p.add_argument("--out_dir", default="diagnostics_out/gpw_concentration")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_gpw(gpw_path: Path, year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load GPWv4 population_count for the requested epoch year.
    Returns (pop [H_gpw, W_gpw], lat [H_gpw], lon [W_gpw]).
    lat is guaranteed descending (north-first) so row 0 = northernmost.
    """
    import re
    gpw_path = Path(gpw_path)
    candidates = sorted(gpw_path.glob("GPWv4*.nc"))
    if not candidates:
        raise RuntimeError(f"No GPWv4*.nc files found under {gpw_path}")

    year_re = re.compile(r"GPWv4.*?(\d{4})\.nc$")
    indexed = {}
    for f in candidates:
        m = year_re.search(f.name)
        if m:
            indexed[int(m.group(1))] = f

    # Pick closest epoch
    chosen_year = min(indexed.keys(), key=lambda y: abs(y - year))
    fpath = indexed[chosen_year]
    print(f"  Loading GPWv4 epoch {chosen_year} from {fpath.name} ...")

    ds = xr.open_dataset(fpath)
    pop = np.asarray(ds["population_count"].values, dtype=np.float32)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    ds.close()

    pop = np.nan_to_num(pop, nan=0.0)
    pop = np.clip(pop, 0.0, None)

    # Ensure lat is descending (north-first)
    if lat[0] < lat[-1]:
        lat = lat[::-1]
        pop = pop[::-1, :]

    return pop, lat, lon


def load_zone_map(admin_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load FAO_GAUL_code (static Admin2 zone IDs) from one of the admin NC files.
    Returns (zone_map [H_adm, W_adm], lat [H_adm], lon [W_adm]).

    Zone map values are float/int with NaN for ocean/out-of-domain.
    """
    admin_path = Path(admin_path)
    nc_files = sorted(admin_path.glob("dengue_admin2_cases_*.nc"))
    if not nc_files:
        raise RuntimeError(f"No dengue_admin2_cases_*.nc found under {admin_path}")

    # Any year works — FAO_GAUL_code is static
    fpath = nc_files[0]
    print(f"  Loading zone map from {fpath.name} ...")

    ds = xr.open_dataset(fpath)

    # Detect coordinate names (may be lat/latitude, lon/longitude)
    lat_name = next((k for k in ("lat", "latitude", "y") if k in ds.coords), None)
    lon_name = next((k for k in ("lon", "longitude", "x") if k in ds.coords), None)
    if lat_name is None or lon_name is None:
        raise RuntimeError(f"Cannot identify lat/lon coords in {fpath.name}. Coords: {list(ds.coords)}")

    zone_var = ds["FAO_GAUL_code"]
    # FAO_GAUL_code may have a time dim — take first time step
    if "time" in zone_var.dims:
        zone_var = zone_var.isel(time=0)

    zone_map = np.asarray(zone_var.values, dtype=np.float64)
    lat = np.asarray(ds.coords[lat_name].values, dtype=np.float64)
    lon = np.asarray(ds.coords[lon_name].values, dtype=np.float64)
    ds.close()

    # Ensure lat descending (north-first)
    if lat[0] < lat[-1]:
        lat = lat[::-1]
        zone_map = zone_map[::-1, :]

    return zone_map, lat, lon


# ---------------------------------------------------------------------------
# Grid alignment: remap zone IDs onto GPWv4 grid
# ---------------------------------------------------------------------------

def remap_zones_to_gpw(
    zone_map: np.ndarray, adm_lat: np.ndarray, adm_lon: np.ndarray,
    gpw_lat: np.ndarray, gpw_lon: np.ndarray,
) -> np.ndarray:
    """
    For each GPWv4 pixel (lat, lon), find the nearest Admin2 grid point and
    assign its zone ID.  Works on regular lat/lon grids via index arithmetic.

    Returns zone_map_gpw [H_gpw, W_gpw] with dtype int32.
    -1 marks out-of-domain (GPW pixel outside admin lat/lon extent).
    """
    print(f"  Remapping zone IDs to GPWv4 grid "
          f"({len(gpw_lat)}×{len(gpw_lon)} = {len(gpw_lat)*len(gpw_lon):,} pixels) ...")

    # Admin grid extents
    adm_lat_min, adm_lat_max = adm_lat.min(), adm_lat.max()
    adm_lon_min, adm_lon_max = adm_lon.min(), adm_lon.max()
    adm_lat_step = (adm_lat_max - adm_lat_min) / max(len(adm_lat) - 1, 1)
    adm_lon_step = (adm_lon_max - adm_lon_min) / max(len(adm_lon) - 1, 1)

    # adm_lat is descending → row 0 = northernmost
    adm_lat_north = adm_lat[0]   # largest lat value

    # Build index arrays for GPWv4 pixels
    gpw_row_in_adm = np.round((adm_lat_north - gpw_lat) / abs(adm_lat_step)).astype(int)
    gpw_col_in_adm = np.round((gpw_lon - adm_lon_min) / adm_lon_step).astype(int)

    H_adm, W_adm = zone_map.shape
    H_gpw, W_gpw = len(gpw_lat), len(gpw_lon)

    # Out-of-bounds mask
    valid_row = (gpw_row_in_adm >= 0) & (gpw_row_in_adm < H_adm)
    valid_col = (gpw_col_in_adm >= 0) & (gpw_col_in_adm < W_adm)

    zone_map_gpw = np.full((H_gpw, W_gpw), -1, dtype=np.int32)

    for r in range(H_gpw):
        if not valid_row[r]:
            continue
        row_adm = gpw_row_in_adm[r]
        col_mask = valid_col  # [W_gpw]

        adm_cols = gpw_col_in_adm[col_mask]
        zone_vals = zone_map[row_adm, adm_cols]

        gpw_cols = np.where(col_mask)[0]
        zone_map_gpw[r, gpw_cols] = np.where(
            np.isfinite(zone_vals), zone_vals.astype(np.int32), -1
        )

    assigned = (zone_map_gpw >= 0).sum()
    total = H_gpw * W_gpw
    print(f"  Assigned {assigned:,} / {total:,} GPWv4 pixels to zones "
          f"({100*assigned/total:.1f}%)")
    return zone_map_gpw


# ---------------------------------------------------------------------------
# Per-zone statistics
# ---------------------------------------------------------------------------

def compute_zone_stats(
    pop: np.ndarray,          # [H_gpw, W_gpw] raw population counts
    zone_map: np.ndarray,     # [H_gpw, W_gpw] zone IDs (-1 = out of domain)
) -> dict:
    """
    For each valid zone z compute:
      n_pixels   — number of GPWv4 pixels assigned to z
      total_pop  — Σ P_i for i∈z
      S_z        — top-10% concentration: Σ(top-10% pops) / Σ(all pops)
      max_wi     — max pixel share at ŷ_i=0: max(P_i) / Σ(P_j) for j∈z

    Returns dict: zone_id (int) → dict of stats.
    """
    valid_mask = zone_map >= 0
    zone_ids = zone_map[valid_mask]
    pops = pop[valid_mask]

    unique_zones = np.unique(zone_ids)
    print(f"  Computing stats for {len(unique_zones):,} unique zones ...")

    results = {}
    for z in unique_zones:
        z = int(z)
        idx = zone_ids == z
        p = pops[idx]

        n = len(p)
        total = float(p.sum())

        if total == 0 or n == 0:
            # Uninhabited zone — not informative for gradient analysis
            continue

        # S_z: top-10% concentration
        p_sorted = np.sort(p)[::-1]
        top_k = max(1, n // 10)
        s_z = float(p_sorted[:top_k].sum() / total)

        # max w_i at ŷ_i = 0 (uniform per-capita rate)
        max_wi = float(p.max() / total)

        results[z] = {
            "n_pixels": n,
            "total_pop": total,
            "S_z": s_z,
            "max_wi": max_wi,
        }

    return results


# ---------------------------------------------------------------------------
# Plots and output
# ---------------------------------------------------------------------------

def plot_sz_histogram(sz_values: np.ndarray, out_path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(sz_values, bins=50, color="#2196F3", edgecolor="none", alpha=0.85)
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="S_z = 0.5")
    ax.axvline(0.8, color="darkred", linestyle="--", linewidth=1.2, label="S_z = 0.8")
    ax.set_xlabel("$S_z$ (top-10% pixel population share)", fontsize=12)
    ax.set_ylabel("Number of Admin2 zones", fontsize=12)
    ax.set_title("Population Concentration per Admin2 Zone\n"
                 "GPWv4 2020 — Latin America", fontsize=13)
    ax.legend()
    pct_above_08 = 100 * (sz_values > 0.8).mean()
    pct_above_05 = 100 * (sz_values > 0.5).mean()
    ax.text(0.97, 0.95,
            f">0.8: {pct_above_08:.1f}% of zones\n>0.5: {pct_above_05:.1f}% of zones",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_wi_histogram(wi_values: np.ndarray, out_path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(wi_values, bins=50, color="#E91E63", edgecolor="none", alpha=0.85)
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="max w_i = 0.5")
    ax.axvline(0.9, color="darkred", linestyle="--", linewidth=1.2, label="max w_i = 0.9")
    ax.set_xlabel("max $w_i$ at $\\hat{y}_i = 0$ (single-pixel Poisson contribution)", fontsize=12)
    ax.set_ylabel("Number of Admin2 zones", fontsize=12)
    ax.set_title("Gradient Domination: Single-Pixel Poisson Contribution\n"
                 "GPWv4 2020 — Latin America", fontsize=13)
    ax.legend()
    pct_above_09 = 100 * (wi_values > 0.9).mean()
    pct_above_05 = 100 * (wi_values > 0.5).mean()
    ax.text(0.97, 0.95,
            f">0.9: {pct_above_09:.1f}% of zones\n>0.5: {pct_above_05:.1f}% of zones",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def write_csv(zone_stats: dict, out_path: str):
    import csv
    rows = sorted(zone_stats.items())
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["zone_id", "n_pixels", "total_pop", "S_z", "max_wi"])
        for zone_id, s in rows:
            writer.writerow([zone_id, s["n_pixels"], f"{s['total_pop']:.1f}",
                             f"{s['S_z']:.4f}", f"{s['max_wi']:.4f}"])
    print(f"  Saved: {out_path}")


def write_summary(zone_stats: dict, out_path: str):
    sz = np.array([s["S_z"]   for s in zone_stats.values()])
    wi = np.array([s["max_wi"] for s in zone_stats.values()])
    n  = len(sz)

    lines = [
        "GPW Population Concentration Diagnostics — Summary",
        "=" * 55,
        f"Total Admin2 zones analysed: {n:,}",
        "",
        "Test 1: S_z (top-10% pixel population share)",
        f"  Mean S_z:    {sz.mean():.3f}",
        f"  Median S_z:  {np.median(sz):.3f}",
        f"  90th pct:    {np.percentile(sz, 90):.3f}",
        f"  Zones > 0.5: {(sz > 0.5).sum():,} / {n:,} ({100*(sz>0.5).mean():.1f}%)",
        f"  Zones > 0.8: {(sz > 0.8).sum():,} / {n:,} ({100*(sz>0.8).mean():.1f}%)",
        "",
        "Test 2: max w_i at ŷ_i = 0 (single-pixel Poisson contribution)",
        f"  Mean max_wi:    {wi.mean():.3f}",
        f"  Median max_wi:  {np.median(wi):.3f}",
        f"  90th pct:       {np.percentile(wi, 90):.3f}",
        f"  Zones > 0.5: {(wi > 0.5).sum():,} / {n:,} ({100*(wi>0.5).mean():.1f}%)",
        f"  Zones > 0.9: {(wi > 0.9).sum():,} / {n:,} ({100*(wi>0.9).mean():.1f}%)",
        "",
        "Interpretation:",
        "  S_z > 0.8 → 10% of pixels hold >80% of zone population.",
        "             GPW logsumexp gradient is driven by those pixels.",
        "  max_wi > 0.9 → a single pixel explains >90% of zone expected cases.",
        "             Any misprediction there dominates the Poisson NLL.",
    ]

    text = "\n".join(lines)
    with open(out_path, "w") as f:
        f.write(text + "\n")
    print(f"  Saved: {out_path}")
    print()
    print(text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/4] Loading GPWv4 population ...")
    pop, gpw_lat, gpw_lon = load_gpw(args.gpw_path, args.gpw_year)
    print(f"      Grid: {pop.shape}, lat {gpw_lat[-1]:.2f}..{gpw_lat[0]:.2f}, "
          f"lon {gpw_lon[0]:.2f}..{gpw_lon[-1]:.2f}")

    print("\n[2/4] Loading Admin2 zone map ...")
    zone_map_adm, adm_lat, adm_lon = load_zone_map(args.admin_path)
    print(f"      Grid: {zone_map_adm.shape}, lat {adm_lat[-1]:.2f}..{adm_lat[0]:.2f}, "
          f"lon {adm_lon[0]:.2f}..{adm_lon[-1]:.2f}")

    print("\n[3/4] Remapping zone IDs to GPWv4 grid ...")
    zone_map_gpw = remap_zones_to_gpw(zone_map_adm, adm_lat, adm_lon, gpw_lat, gpw_lon)

    print("\n[4/4] Computing per-zone statistics ...")
    zone_stats = compute_zone_stats(pop, zone_map_gpw)
    n_zones = len(zone_stats)
    print(f"      {n_zones:,} zones with non-zero population")

    if n_zones == 0:
        print("ERROR: No zones with non-zero population found. "
              "Check coordinate alignment between GPWv4 and admin2 NC files.")
        sys.exit(1)

    sz_values = np.array([s["S_z"]    for s in zone_stats.values()])
    wi_values = np.array([s["max_wi"] for s in zone_stats.values()])

    plot_sz_histogram(sz_values, str(out_dir / "sz_histogram.png"))
    plot_wi_histogram(wi_values, str(out_dir / "wi_histogram.png"))
    write_csv(zone_stats, str(out_dir / "zone_stats.csv"))
    write_summary(zone_stats, str(out_dir / "summary.txt"))

    print(f"\nAll outputs in: {out_dir}/")


if __name__ == "__main__":
    main()
