"""False outbreak alarms on 2022-2024, from stored predictions only (no model is refitted).

Event: y above the district's 90th percentile of reported weeks 2013-2021 and >= 5 cases, as in compare_phase1. The alarm
probability P(event) is read off the stored predictive quantiles (2.5, 10, 50, 90, 97.5%; normal scores interpolated in
log1p); against the stored PIT it is off by 0.02 on average. Where a source reports positive weeks only, both the event
and the probability are conditional on a report. "persistence" raises the alarm score with the mean of the last 4 weeks
at the issue date relative to the event threshold: what one gets without any model.

Per horizon, budget, country and model, on district-weeks that all models share:
  rule_mean, rule_p50    alarm if the predictive mean is an event, or if P(event) >= 0.5
  recall_f10, recall_f20 recall when each model's own cut-off gives false alarms on 10% / 20% of the non-event weeks
  far_r60                false alarm rate at 60% recall;  ap: area under the precision-recall curve;  auc
  calib                  mean P(event) / event rate;      brier
  onset_*                only district-weeks without an ongoing outbreak at the issue date
Usage  PYTHONPATH=src python -m bhee.false_alarms   -> outputs/bhee/false_alarms/{metrics,macro}.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from bhee.compare_phase1 import B, KEY, ROW, thresholds
from bhee.data import ROOT, PanelRows

QUANT = ["lo95", "lo80", "median", "hi80", "hi95"]
Z = norm.ppf([0.025, 0.1, 0.5, 0.9, 0.975])
MODELS = ("country_y", "country_us_y", "attc_raw", "EE2-P", "EE3-P", "T0", "T1", "V15_s0", "V15_s1", "V15_s2")
RANK = ("recall_f10", "recall_f20", "far_r60", "ap", "auc", "onset_recall_f10", "onset_auc")


def exceedance(d: pd.DataFrame, least: np.ndarray) -> np.ndarray:
    """P(Y >= least) from the stored quantiles, `least` an integer count (cut at least - 0.5)."""
    q = np.log1p(d[QUANT].to_numpy(float))
    q = np.maximum.accumulate(q + np.arange(5) * 1e-6, axis=1)
    x, i = np.log1p(least - 0.5), np.arange(len(d))
    k = np.clip((q <= x[:, None]).sum(1) - 1, 0, 3)
    return norm.sf(Z[k] + (x - q[i, k]) * (Z[k + 1] - Z[k]) / (q[i, k + 1] - q[i, k]))


class Curve:
    """Threshold metrics of one score, recomputable under row weights (block bootstrap) without sorting again.
    Ties share one operating point."""

    def __init__(self, s: np.ndarray, ev: np.ndarray, onset: np.ndarray):
        self.o = np.argsort(-s, kind="stable")
        t = s[self.o]
        self.last = np.r_[np.flatnonzero(np.diff(t)), len(t) - 1]
        self.ev, self.onset = ev[self.o], onset[self.o]

    def _part(self, w):
        tp, fp = np.cumsum(w * self.ev)[self.last], np.cumsum(w * ~self.ev)[self.last]
        if tp[-1] == 0 or fp[-1] == 0:
            return None
        return np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]], np.r_[0, tp], np.r_[0, fp]

    def __call__(self, w: np.ndarray | None = None) -> dict:
        w = np.ones(len(self.o)) if w is None else w[self.o]
        out = dict.fromkeys(RANK, np.nan)
        a = self._part(w)
        if a is None:
            return out
        r, f, tp, fp = a
        prec = tp[1:] / np.maximum(tp[1:] + fp[1:], 1e-12)
        out |= {"recall_f10": np.interp(0.1, f, r), "recall_f20": np.interp(0.2, f, r), "far_r60": np.interp(0.6, r, f),
                "ap": float((np.diff(r) * prec).sum()), "auc": np.trapezoid(r, f)}
        b = self._part(w * self.onset)
        if b is not None:
            out |= {"onset_recall_f10": np.interp(0.1, b[1], b[0]), "onset_auc": np.trapezoid(b[0], b[1])}
        return out


def rule(al: np.ndarray, ev: np.ndarray, going: np.ndarray, years: float, name: str) -> dict:
    fa = al & ~ev
    return {f"{name}_far": fa.sum() / max((~ev).sum(), 1), f"{name}_recall": (al & ev).sum() / max(ev.sum(), 1),
            f"{name}_precision": (al & ev).sum() / max(al.sum(), 1), f"{name}_per_district_year": fa.sum() / years,
            f"{name}_missed_per_district_year": (ev & ~al).sum() / years,
            f"{name}_fa_ongoing": (fa & going).sum() / max(fa.sum(), 1),         # share of false alarms: persistence
            f"{name}_onset_far": (fa & ~going).sum() / max((~ev & ~going).sum(), 1),
            f"{name}_onset_recall": (al & ev & ~going).sum() / max((ev & ~going).sum(), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--budgets", nargs="+", default=["1", "3", "12", "full"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--main", default="attc_raw")
    ap.add_argument("--extra", type=Path, nargs="*", default=[ROOT / "outputs/bhee/phase3/B"])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/bhee/false_alarms")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    P, met, mac = PanelRows(), [], []
    for h in (1, 4, 12):
        thr = thresholds(h)
        own = P.rows(h)[["zone", "week", "own_log"]]
        parts = [pd.read_parquet(ROOT / f"outputs/bhee/baselines_v2/rows_h{h}.parquet")]
        parts += [pd.read_parquet(f) for x in (B, *a.extra) for f in sorted(x.glob(f"rows_h{h}_*.parquet"))]
        d = pd.concat([p[[*KEY, "model", *ROW, "y", "pred", *QUANT]] for p in parts], ignore_index=True)
        d["budget"] = d["budget"].astype(str)
        d = d[d["model"].isin(a.models) & d["budget"].isin(a.budgets)]
        d["thr"] = d["zone"].map(thr)
        d = d[d["thr"].notna()].merge(own, on=ROW, validate="many_to_one")
        reps: dict = {}
        for (b, c), g in d.groupby(["budget", "country"]):
            if a.main not in set(g["model"]):
                continue
            n = g["model"].nunique()
            g = g[g.groupby(ROW)["zone"].transform("size") == n].sort_values(["model", *ROW])
            first = g[g["model"] == a.main]
            if len(first) < 100:
                continue
            least = np.maximum(np.floor(first["thr"].to_numpy()) + 1, 5)
            ev, last4 = first["y"].to_numpy() >= least, np.expm1(first["own_log"].to_numpy())
            going, years = last4 >= least, len(first) / 52.18
            _, ix = np.unique((first["week"] - pd.Timestamp("2022-01-03")).dt.days // 56, return_inverse=True)
            draw = np.random.default_rng(0).integers(0, ix.max() + 1, (a.reps, ix.max() + 1))
            W = [np.bincount(k, minlength=ix.max() + 1)[ix].astype(float) for k in draw]
            score = {"persistence": (last4 / least, going, None)}
            for m, x in g.groupby("model"):
                p = exceedance(x, least)
                score[m] = (p, x["pred"].to_numpy() >= least, p)
            for m, (s, mean_alarm, p) in score.items():
                cur = Curve(s, ev, ~going)
                row = {"horizon": h, "budget": b, "country": c, "model": m, "n": len(first), "event_rate": ev.mean(),
                       "events_onset": (ev & ~going).sum() / max(ev.sum(), 1), **cur(), **rule(mean_alarm, ev, going, years, "mean")}
                if p is not None:
                    row |= {**rule(p >= 0.5, ev, going, years, "p50"), "calib": p.mean() / max(ev.mean(), 1e-9),
                            "brier": np.mean((p - ev) ** 2)}
                met.append(row)
                reps[b, c, m] = (cur(), pd.DataFrame([cur(w) for w in W]))
        for b in a.budgets:
            cs = sorted({k[1] for k in reps if k[0] == b})
            for m in sorted({k[2] for k in reps if k[0] == b} - {a.main}):
                cc = [c for c in cs if (b, c, m) in reps]
                for k in RANK:
                    x = [reps[b, c, a.main][0][k] - reps[b, c, m][0][k] for c in cc]
                    r = pd.concat([reps[b, c, a.main][1][k] - reps[b, c, m][1][k] for c in cc], axis=1).mean(axis=1)
                    mac.append({"horizon": h, "budget": b, "reference": m, "metric": k, "countries": len(cc), "macro": np.nanmean(x),
                                "lo": r.quantile(0.025), "hi": r.quantile(0.975), "positive": int(np.sum(np.array(x) > 0))})
        print(f"h={h} done", flush=True)
    pd.DataFrame(met).to_csv(a.out / "metrics.csv", index=False)
    pd.DataFrame(mac).to_csv(a.out / "macro.csv", index=False)


if __name__ == "__main__":
    main()
