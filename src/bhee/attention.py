"""V15's temporal attention applied to each district's own 9 weeks of ERA5 features.

V15's ERA5 branch: CNN per week -> spatially weighted sum over the 43 x 43 tile -> self-attention over 9 weeks -> mean ->
linear layer. The extraction (bhee.extract_embeddings) keeps the CNN features per district and week. Here every later step
is run with V15's weights as if the whole tile looked like the district. That is an approximation: V15 only saw tiles.

Row s of the output uses extraction rows s-8..s, i.e. ERA5 days up to the first day of week s: known when a forecast is
issued at the end of week s. Kinds: trained; random (untrained encoder and untrained attention); raw (the same weeks of
the raw district ERA5, 6 variables x 9 weeks). Each is reduced to 8 components whose scaling and PCA are fitted on Brazil,
2013-2018 only, after subtracting a 2013-2018 mean:
    att_*   the district's own mean: only the change over time is left (main test of the temporal attention)
    attc_*  the country's mean: also keeps the differences between districts, which dominate the variance

With --district NAME (extractions NAME_trained and NAME_random of a V15 trained with --era5_pool district) nothing is
approximated: V15 itself ran the attention on district weeks. Outputs: datt_*, dattc_* {trained, random}, and
static_d{trained,random}.parquet, the district outputs of the static and land-cover branches.

Usage  PYTHONPATH=src ~/venvs/dengue-torch/bin/python -m bhee.attention --checkpoint model_state_epoch_22.pth
       PYTHONPATH=src ~/venvs/dengue-torch/bin/python -m bhee.attention --district s4_all_203815
Output outputs/bhee/cache_v2/{att,attc}_{trained,random,raw}.npz: x [zones, weeks, 8], zone, week
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/bhee/cache_v2"
EMB = ROOT / "outputs/bhee/embeddings"
WEEKLY = ROOT / "outputs/bhee/era5_daily/unit_week.parquet"          # bhee.era5_daily
T, CELLS, K = 9, 43 * 43, 8
RAW = ("t2m_mean", "t2m_min", "t2m_max", "rh_mean", "tp_sum", "swvl1_mean")


def branch(checkpoint: Path | None, seed: int = 0):
    """V15's ERA5 branch, with the checkpoint's weights or untrained."""
    import sys
    import types

    import torch
    if "models" not in sys.modules:                 # the package's __init__ needs the whole training stack
        pkg = types.ModuleType("models")
        pkg.__path__ = [str(ROOT / "src/models")]
        sys.modules["models"] = pkg
    from models.transformer import MediumResBranchAttention
    torch.manual_seed(seed)
    m = MediumResBranchAttention(in_ch=33, out_dim=128)
    if checkpoint is not None:
        s = torch.load(checkpoint, map_location="cpu", weights_only=True)
        s = s.get("model_state_dict", s)
        s = {k.split("med_branch.", 1)[1]: v for k, v in s.items() if "med_branch." in k}
        m.load_state_dict(s, strict=True)
    return m.eval()


def after_cnn(m, f):
    """[N, T, 128] district features -> [N, 128]: MediumResBranchAttention.forward after its CNN, uniform tile."""
    n, t, c = f.shape
    g = f.reshape(n * t, c, 1, 1)
    g = (g * m.spatial_attn(g)).reshape(n, t, c) * CELLS
    h = m.pre_norm(g)
    h = m.post_norm(g + m.temporal_attn(h, h, h, need_weights=False)[0])
    return m.fc(h.mean(1))


def attended(m, x: np.ndarray, chunk: int = 200, f=after_cnn) -> np.ndarray:
    """[zones, weeks, 128] -> the same shape, row s from weeks s-8..s; NaN where a week is missing. f(m, windows)."""
    import torch
    out = np.full(x.shape, np.nan, np.float32)
    with torch.inference_mode():
        for i in range(0, len(x), chunk):
            w = np.lib.stride_tricks.sliding_window_view(x[i:i + chunk], T, axis=1).transpose(0, 1, 3, 2)
            ok = np.isfinite(w).all((2, 3))
            y = np.full(w.shape[:2] + (x.shape[2],), np.nan, np.float32)
            if ok.any():
                y[ok] = np.concatenate([f(m, b).numpy() for b in torch.from_numpy(w[ok].copy()).split(50000)])
            out[i:i + chunk, T - 1:] = y
    return out


def raw_windows(zones: np.ndarray, weeks: np.ndarray, table: Path = WEEKLY) -> np.ndarray:
    """[zones, weeks, 54]: raw ERA5 of the Monday-Sunday weeks s-9..s-1, the days closest to those above."""
    d = pd.read_parquet(table, columns=["zone", "week", *RAW],
                        filters=[("week", ">=", pd.Timestamp("2012-01-01"))])
    d["tp_sum"] = np.log1p(d["tp_sum"])
    aw = pd.date_range(pd.Timestamp(weeks[0]) - pd.Timedelta(weeks=T), weeks[-1], freq="7D")
    zi, wi = pd.Index(zones).get_indexer(d["zone"]), aw.get_indexer(d["week"])
    ok = (zi >= 0) & (wi >= 0)
    a = np.full((len(zones), len(aw), len(RAW)), np.nan, np.float32)
    a[zi[ok], wi[ok]] = d.loc[ok, list(RAW)].to_numpy(np.float32)
    return np.concatenate([a[:, j:j + len(weeks)] for j in range(T)], axis=2)


def reduce(x: np.ndarray, country: np.ndarray, weeks: np.ndarray, by_district: bool, seed: int | None = None) -> np.ndarray:
    """Centre by district or country over 2013-2018, then scale and project with statistics of Brazil in 2013-2018.
    seed: 8 random orthogonal directions instead of the leading principal components, whitened in the same way."""
    fit = (weeks >= np.datetime64("2013-01-01")) & (weeks <= np.datetime64("2018-12-31"))
    x = x.copy()
    if by_district:
        x -= np.nanmean(x[:, fit], axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    for c in () if by_district else np.unique(country):
        x[country == c] -= np.nanmean(x[country == c][:, fit], axis=(0, 1), dtype=np.float64).astype(np.float32)
    b = x[country == "BRAZIL"][:, fit].reshape(-1, x.shape[2])
    b = b[np.isfinite(b).all(1)]
    sd = b.std(0, dtype=np.float64)
    keep = sd > 1e-6 * sd.max()
    b = b[:, keep] / sd[keep]
    val, V = np.linalg.eigh(b.T.astype(np.float64) @ b / len(b))
    if seed is None:
        V, val = V[:, ::-1][:, :K], val[::-1]
        print(f"   {keep.sum()} channels, {K} components hold {val[:K].sum() / val.sum():.0%} of the variance", flush=True)
    else:
        C = V @ np.diag(val) @ V.T
        Q = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(C), K)))[0]
        w, U = np.linalg.eigh(Q.T @ C @ Q)
        V, val = Q @ U[:, ::-1], w[::-1]
        print(f"   random projection {seed}: {val.sum() / np.trace(C):.0%} of the variance", flush=True)
    z = (x[..., keep] / sd[keep].astype(np.float32)) @ (V / np.sqrt(val[:K])).astype(np.float32)
    return np.clip(z, -4, 4)


def followup_run(name: str, lab: pd.Series, seeds: range) -> None:
    """Follow-up Phase 1, country-centred inputs only. From the map-fixed V15 with district attention: fatt_trained,
    fatt_random<seed> and fattp_trained (population instead of area weights). rp<seed>: raw ERA5 of attc_raw through a
    random projection, which separates dimension reduction from what an encoder does."""
    import torch
    runs = [("trained", "mean", "fatt_trained"), ("trained", "pop", "fattp_trained"),
            *((f"random{i}", "mean", f"fatt_random{i}") for i in seeds)]
    for kind, pooling, out in runs:
        z = np.load(EMB / f"{name}_{kind}/era5_gated.npz")
        keep = np.isin(z["zone"], lab.index)
        zones, weeks = z["zone"][keep], z["week"].astype("datetime64[D]")
        m = branch(None)
        m.load_state_dict(torch.load(EMB / f"{name}_{kind}/med_branch.pt", map_location="cpu", weights_only=True), strict=True)
        x = attended(m.eval(), z[pooling][keep], f=lambda m, b: m._temporal(b))
        x = reduce(x, lab.reindex(zones).to_numpy(str), weeks, False)
        np.savez(CACHE / f"{out}.npz", x=x.astype(np.float32), zone=zones, week=weeks)
        print(out, x.shape, f"finite {np.isfinite(x[:, T:]).mean():.4f}", flush=True)


def followup_static(name: str, lab: pd.Series, kinds: list[str]) -> None:
    """V15's district descriptions (static and land-cover branches), 8 components like static_env: static_f<kind>.parquet."""
    from bhee.covariates import reduce_blocks
    for kind in kinds:
        z = [np.load(EMB / f"{name}_{kind}/{n}.npz") for n in ("static_vec", "lc_vec")]
        keep = np.isin(z[0]["zone"], lab.index)
        zones = z[0]["zone"][keep]
        s = reduce_blocks([b["mean"][keep] for b in z], lab.reindex(zones).to_numpy(str), "BRAZIL")
        pd.DataFrame(s, index=pd.Index(zones, name="zone"), columns=[f"z{i}" for i in range(s.shape[1])]
                     ).to_parquet(CACHE / f"static_f{kind}.parquet")


def prior_static(name: str, lab: pd.Series, kinds: list[str]) -> None:
    """District description for learned priors (Phase B): the static and land-cover outputs plus the 2013-2018 mean of the
    ERA5 branch's own district output, so that V15 describes the climate as the raw environment does. static_g<kind>."""
    from bhee.covariates import reduce_blocks
    for kind in kinds:
        z = [np.load(EMB / f"{name}_{kind}/{n}.npz") for n in ("static_vec", "lc_vec")]
        e = np.load(EMB / f"{name}_{kind}/era5_vec.npz")
        w = e["week"].astype("datetime64[D]")
        fit = (w >= np.datetime64("2013-01-01")) & (w <= np.datetime64("2018-12-31"))
        x = e["mean"][:, fit]
        x = x[:, np.isfinite(x).all(2).any(0)]
        climate = np.full((len(x), x.shape[2]), np.nan)
        ok = np.isfinite(x).all(2).any(1)
        climate[ok] = np.nanmean(x[ok], axis=1, dtype=np.float64)
        if not all(np.array_equal(b["zone"], e["zone"]) for b in z):
            raise ValueError("extraction files list different districts")
        keep = np.isin(e["zone"], lab.index)
        zones = e["zone"][keep]
        s = reduce_blocks([climate[keep], *(b["mean"][keep] for b in z)], lab.reindex(zones).to_numpy(str), "BRAZIL")
        pd.DataFrame(s, index=pd.Index(zones, name="zone"), columns=[f"z{i}" for i in range(s.shape[1])]
                     ).to_parquet(CACHE / f"static_g{kind}.parquet")
        print(kind, x.shape, f"{(s != 0).any(1).mean():.1%} of the districts described", flush=True)


def projections(lab: pd.Series, seeds: range) -> None:
    z = np.load(CACHE / "attc_raw.npz")
    zones, weeks = z["zone"], z["week"].astype("datetime64[D]")
    raw = raw_windows(zones, weeks)
    for i in seeds:
        x = reduce(raw, lab.reindex(zones).to_numpy(str), weeks, False, seed=i)
        np.savez(CACHE / f"rp{i}.npz", x=x.astype(np.float32), zone=zones, week=weeks)


def district_run(name: str, lab: pd.Series) -> None:
    """Weekly inputs and static descriptions from a V15 with district-level attention, trained and untrained."""
    import torch

    from bhee.covariates import reduce_blocks
    for kind in ("trained", "random"):
        D = EMB / f"{name}_{kind}"
        z, v = np.load(D / "era5_gated.npz"), np.load(D / "era5_vec.npz")
        keep = np.isin(z["zone"], lab.index)
        zones, weeks = z["zone"][keep], z["week"].astype("datetime64[D]")
        country = lab.reindex(zones).to_numpy(str)
        m = branch(None)
        m.load_state_dict(torch.load(D / "med_branch.pt", map_location="cpu", weights_only=True), strict=True)
        x = attended(m.eval(), z["mean"][keep], f=lambda m, b: m._temporal(b))
        # V15's own district output exists for one week in nine: both must agree (districts cut by a tile edge or
        # without an ERA5 land cell differ slightly, hence a correlation and not equality)
        a, b = x.reshape(-1, x.shape[2]), v["mean"][keep].reshape(-1, x.shape[2])
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        a, b = a[ok] - a[ok].mean(0), b[ok] - b[ok].mean(0)
        r = float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))
        gap = np.median(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1))
        print(f"{kind}: agreement with V15's own district output r = {r:.4f}, median gap {gap:.2%}, {ok.sum():,} rows")
        if r < 0.98:
            raise RuntimeError("the attention output is not reproduced")
        for out in ("datt", "dattc"):
            y = reduce(x, country, weeks, out == "datt")
            np.savez(CACHE / f"{out}_{kind}.npz", x=y.astype(np.float32), zone=zones, week=weeks)
            print(out, kind, y.shape, f"finite {np.isfinite(y[:, T:]).mean():.4f}", flush=True)
        s = reduce_blocks([np.load(D / f"{n}.npz")["mean"][keep] for n in ("static_vec", "lc_vec")], country, "BRAZIL")
        pd.DataFrame(s, index=pd.Index(zones, name="zone"), columns=[f"z{i}" for i in range(s.shape[1])]
                     ).to_parquet(CACHE / f"static_d{kind}.parquet")


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "adapt"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--district", help="extraction name of a V15 with district-level attention")
    ap.add_argument("--followup", help="extraction name of the map-fixed V15 (follow-up Phase 1)")
    ap.add_argument("--prior", help="extraction name: district descriptions for learned priors (Phase B)")
    ap.add_argument("--projections", action="store_true", help="random projections of the raw ERA5")
    ap.add_argument("--zones", type=Path, default=CACHE / "zones.parquet", help="zone and country of every district")
    a = ap.parse_args()
    lab = pd.read_parquet(a.zones).set_index("zone")["country"]
    if a.projections:
        return projections(lab, range(5))
    if a.prior:
        return prior_static(a.prior, lab, ["trained", *(f"random{i}" for i in range(5))])
    if a.followup:
        followup_run(a.followup, lab, range(5))
        return followup_static(a.followup, lab, ["trained", *(f"random{i}" for i in range(5))])
    if a.district:
        return district_run(a.district, lab)
    if a.checkpoint is None:
        ap.error("--checkpoint or --district is needed")
    for kind in ("trained", "random", "raw"):
        z = np.load(EMB / f"s1_br_199950_{'random' if kind == 'random' else 'trained'}/era5.npz")
        keep = np.isin(z["zone"], lab.index)
        zones, weeks = z["zone"][keep], z["week"].astype("datetime64[D]")
        country = lab.reindex(zones).to_numpy(str)
        if kind == "raw":
            x = raw_windows(zones, weeks)
        else:
            x = attended(branch(a.checkpoint if kind == "trained" else None), z["mean"][keep])
        for name in ("att", "attc"):
            r = reduce(x, country, weeks, name == "att")
            np.savez(CACHE / f"{name}_{kind}.npz", x=r.astype(np.float32), zone=zones, week=weeks)
            print(name, kind, r.shape, f"finite {np.isfinite(r[:, T:]).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
