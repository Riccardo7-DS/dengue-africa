"""District-level outcomes for the embedding diagnostics, from labels up to the end of 2018 (V15's training period).

    incidence  a_c + u_i of the endemic-only model: log weekly incidence per person, corrected for zero truncation
    epidemic   v_i of the model with district epidemic coefficients (deviation from the country's log K)
    s1, c1     annual harmonics of log(1 + cases), least squares, districts with >= 104 reported weeks and >= 20 cases
Usage  PYTHONPATH=src python -m bhee.district_effects            -> outputs/bhee/phase2/district_effects.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bhee.data import ROOT, PanelRows, build_design
from bhee.inference import fit_svi
from bhee.model import SPECS

END = pd.Timestamp("2019-01-01")


def harmonics(d: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for z, g in d.groupby("zone"):
        if len(g) < 104 or g["y"].sum() < 20:
            continue
        X = np.column_stack([np.ones(len(g)), g[["s1", "c1", "s2", "c2"]].to_numpy(float)])
        b = np.linalg.lstsq(X, np.log1p(g["y"].to_numpy(float)), rcond=None)[0]
        out[z] = b[1:3]
    return pd.DataFrame.from_dict(out, orient="index", columns=["s1", "c1"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max_units", type=int, default=300)
    ap.add_argument("--steps", type=int, default=2500)
    a = ap.parse_args()
    d = PanelRows().source(1, None, a.max_units, eval_start=END)
    des = build_design(d)
    out = pd.DataFrame({"zone": des.units, "country": np.array(des.countries)[des.unit_country]})
    out["admin1"] = d.drop_duplicates("zone").set_index("zone")["admin1"].reindex(des.units).to_numpy()
    for col, name in (("incidence", "endemic"), ("epidemic", "country_uvs")):
        post, info = fit_svi(des, SPECS[name], steps=a.steps)
        u = np.asarray(post["v" if col == "epidemic" else "u"])
        if col == "incidence":
            u = u + np.asarray(post["a"])[:, des.unit_country, 0]
        out[col], out[f"{col}_sd"] = u.mean(0), u.std(0)
        print(f"{name}: {len(des):,} rows, {info['seconds']:.0f}s, loss change {info['loss_change']:.1e}", flush=True)
    out = out.merge(harmonics(d), left_on="zone", right_index=True, how="left")
    path = ROOT / "outputs/bhee/phase2/district_effects.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.groupby("country")[["incidence", "epidemic", "s1", "c1"]].agg(["mean", "std", "count"]).round(2))


if __name__ == "__main__":
    main()
