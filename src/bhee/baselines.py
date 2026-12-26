"""Reference forecasts on exactly the BH-EE evaluation rows and support windows.

    T0       target country's seasonal climatology (scripts/adapt/phase1_calibration.Calibrator)
    T1       T0 + district offsets
    V15      frozen V15 trained on Brazil only (S1, three seeds): zero-shot at budget 0, country intercept and
             dispersion fitted on the local months otherwise (method A_alpha). V15 uses no case history and has the ERA5
             up to the first day of the target week, so its forecast is the same at every horizon.
    EE2, EE2-P, EE3-P   existing endemic-epidemic models (row predictions of bhee.ee_baselines --save_predictions)
Usage  PYTHONPATH=src python -m bhee.baselines --horizon 1            -> outputs/bhee/baselines_v2/rows_h1.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bhee.data import ROOT, PanelRows
from bhee.run_phase1 import TARGETS
from bhee.scoring import score_rows

OUT = ROOT / "outputs/bhee/baselines_v2"
BUDGETS = ("0", "1", "3", "6", "12", "21", "full")
MIN_SUPPORT = 10
SEVERITY = {0: "full", 3: "6", 4: "3", 5: "1", 2: "12"}      # phase4 "short" levels: full, 24m, 12m, 6m, 3m, 1m
KEEP = ["zone", "week", "admin1", "y", "truncated", "log_score", "pred", "median", "crps", "lo80", "hi80", "lo95", "hi95", "pit"]


def nb_rows(ev: pd.DataFrame, mu: np.ndarray, alpha, seed: int = 0, draws: int = 200) -> pd.DataFrame:
    """Scores of a plug-in NB forecast; `draws` equal parameter draws only feed the sampled intervals and CRPS."""
    mu = np.broadcast_to(mu, (draws, len(ev)))
    return score_rows(ev, mu, np.broadcast_to(np.log(alpha), mu.shape), seed=seed)[KEEP]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    a = ap.parse_args()
    P = PanelRows()
    from phase1_calibration import Calibrator, DumpData, Phase1Config
    cfg = Phase1Config()
    dumps = DumpData(cfg)
    v15 = [(job, *dumps.load("S1", job)) for step, job, _ in dumps.runs() if step == "S1"]
    ee = pd.read_parquet(OUT / f"ee2p/predictions_h{a.horizon}.parquet")
    ee = ee[(ee["period"] == "B") & (ee["horizon"] == a.horizon)]
    if ee.duplicated(["country", "severity", "model", "zone", "week"]).any():
        raise ValueError("EE predictions: more than one row per district-week")
    out = []
    for c in a.targets:
        full_ev = None
        for b in BUDGETS:
            sup, ev = P.target(a.horizon, c, None if b == "full" else int(b))
            sup, ev = (d.assign(obs=d["y"]) for d in (sup, ev))
            key = {"horizon": a.horizon, "country": c, "budget": b}
            full_ev = ev if full_ev is None else full_ev
            if not (full_ev[["zone", "week", "y"]].to_numpy() == ev[["zone", "week", "y"]].to_numpy()).all():
                raise ValueError("evaluation rows differ between budgets")
            if len(sup) >= MIN_SUPPORT:
                t0 = Calibrator("T0", cfg, 0.0).fit(sup)
                t1 = Calibrator("T1", cfg, t0.model.log_alpha).fit(sup)
                for n, m in (("T0", t0), ("T1", t1)):
                    out.append(nb_rows(ev, m.predict(ev), np.exp(m.model.log_alpha)).assign(model=n, **key))
            for seed, (job, d, alpha) in enumerate(v15):
                if c == "BRAZIL" or b == "full":
                    continue
                cols = d[["zone", "week", "pred"]]
                e = ev.merge(cols, on=["zone", "week"], how="inner")
                if b == "0":
                    mu, al = e["pred"].to_numpy(), alpha
                else:
                    s = sup.merge(cols, on=["zone", "week"], how="inner")
                    if len(s) < MIN_SUPPORT:
                        continue
                    m = Calibrator("A_alpha", cfg, np.log(alpha)).fit(s)
                    mu, al = m.predict(e), np.exp(m.model.log_alpha)
                out.append(nb_rows(e.drop(columns="pred"), mu, al).assign(model=f"V15_s{seed}", **key))
        for (sev, name), g in ee[ee["country"] == c].groupby(["severity", "model"]):
            if sev not in SEVERITY or name not in ("EE2", "EE2-P", "EE3-P"):
                continue
            e = full_ev.merge(g[["zone", "week", "pred", "alpha", "log_score"]], on=["zone", "week"], how="inner")
            r = nb_rows(e.drop(columns=["pred", "alpha", "log_score"]), e["pred"].to_numpy(), e["alpha"].to_numpy())
            gap = np.abs(r["log_score"].to_numpy() - e["log_score"].to_numpy()).max()
            if gap > 0.05:
                print(f"note {c} {name} severity {sev}: row log scores differ from phase4 by up to {gap:.2f}")
            out.append(r.assign(model=name, horizon=a.horizon, country=c, budget=SEVERITY[sev]))
        print(c, len(full_ev), flush=True)
    pd.concat(out).to_parquet(OUT / f"rows_h{a.horizon}.parquet", index=False)


if __name__ == "__main__":
    main()
