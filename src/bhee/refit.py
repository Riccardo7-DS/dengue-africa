"""Refit without fake zeros (Riccardo, 2026-12-30): what changes, and do the main conclusions stand?

Rules fixed on 2026-12-30 before any refit was scored. The new handling of missing weeks and the corrected ERA5 replace the
old inputs whatever the scores say, because they are corrections and not model variants; the comparisons only describe.
    effect    new minus old inputs, same model and rows. country_y has no weather, so it isolates the missing weeks;
              the weather models (after the ERA5 correction) show both changes together.
    questions on the new inputs, 1-6 months of local data, nine countries, horizons 1, 4, 12, 95% block intervals:
              (1) attc_raw against the best local-only model, log score; (2) seas_narrow against attc_raw, CRPS.
              The local-only width per budget stays bhee.confirm.BEST. 2019-2021 and 2022-2024 are reported separately.
Weeks with no recent report of the district or its neighbours enter no fit. So 1 month of data leaves nothing to fit from 4
weeks ahead on, nor do 3 months at 12 weeks: both models are then their priors. Question 1 is therefore also given for the
cells with at least 30 local rows in the new fits ("30+ rows"), as in every earlier report.
Added on 2026-12-31 after the first scores:
    - the local-only model with the narrowest prior forecasts absurd values in Mexico with short records on the new inputs. Its
      width had been chosen on the old ones, so question 1 is also given against "best local new": the width with the best
      log score per budget on 2019-2021, new inputs, all four widths (refit_width). It is the fairer rival, and is used.
    - fits with R-hat above 1.05 were repeated with another seed (refit_seed1); the repeat replaces them if its R-hat is lower.
Added on 2026-12-31 before the local-only models without weather (dry*, four widths) were fitted:
    - "best local dry": their best width per budget on 2019-2021; "best local any": the best of all eight local-only models.
      Fair comparison without weather: country_y against best local dry. Does transfer help at all: country_y and attc_raw
      against best local any. Does weather help a country alone: best local new against best local dry.
      A gain counts as confirmed if its interval excludes zero on 2019-2021 and on 2022-2024, 1-6 months together.
2025 is not read. Gains are positive when the first model is better; crps and ae are log ratios.

Usage  PYTHONPATH=src python -m bhee.refit country_y [attc_raw seas_narrow ...]   -> outputs/bhee/refit/gains.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bhee.confirm import BEST
from bhee.data import ROOT
from bhee.explain import GROUPS, WEIGHT
from bhee.season_test import METRICS, cells

NEW, WIDTH, SEED1 = (ROOT / f"outputs/bhee/{n}" for n in ("refit", "refit_width", "refit_seed1"))
WIDTHS = ("alone_q", "alone_half", "alone", "alone_x3")
DRY = ("dry_q", "dry_half", "dry", "dry_x3")
BUDGETS = ("0", "1", "3", "6", "12", "full")
GROUP_BUDGETS = {"all": BUDGETS, "1-6 months": ("1", "3", "6"), "1-6 months, 30+ rows": ("1", "3", "6"), **{b: (b,) for b in BUDGETS}}


def old_file(m: str, p: str, h: int) -> Path:
    if m == "country_y":
        return ROOT / (f"outputs/bhee/phase1_v4/B/rows_h{h}_{m}.parquet" if p == "B" else f"outputs/bhee/residual/{p}/rows_h{h}_{m}.parquet")
    return ROOT / f"outputs/bhee/explain/{p}/rows_h{h}_{m}.parquet"


def repaired(r: pd.DataFrame, p: str, h: int, model: str) -> pd.DataFrame:
    """Replaces fits that did not converge by their repeat with another seed, if that one mixed better."""
    first = pd.read_csv(NEW / p / f"scores_h{h}_{model}.csv")
    for f in sorted((SEED1 / p).glob(f"scores_h{h}_{model}_*.csv")):
        for q in pd.read_csv(f).itertuples():
            b = str(q.budget)
            if q.model != model:
                continue
            old = first[(first["country"] == q.country) & (first["budget"].astype(str) == b)]["fit_max_rhat"].item()
            new = pd.read_parquet(f.with_name(f.name.replace("scores", "rows")).with_suffix(".parquet"))
            print(f"repeat {p} h{h} {model} {q.country} {b}: R-hat {old:.2f} -> {q.fit_max_rhat:.3f}")
            if q.fit_max_rhat < old:
                r = pd.concat([r[(r["country"] != q.country) | (r["budget"] != b)], new.assign(budget=b)], ignore_index=True)
    return r


def blocks(path: Path, p: str, h: int, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sums per cell and 8-week block, the scored rows)"""
    r = pd.read_parquet(path)
    r = r.assign(budget=r["budget"].astype(str))
    if path.parents[1] == NEW:
        r = repaired(r, p, h, model)
    r = r[(r["country"] != "BRAZIL") & r["budget"].isin(BUDGETS)]
    r["ae"], r["out95"], r["n"] = (r["median"] - r["y"]).abs(), (np.abs(r["pit"] - 0.5) > 0.475).astype(float), 1.0
    r["block"] = (r["week"] - pd.Timestamp("2019-01-07")).dt.days // 56
    s = r.groupby(["country", "budget", "block"])[[*METRICS, "n"]].sum().reset_index()
    return s.assign(period=p, horizon=h, model=model), r[["country", "budget", "zone", "week", "y"]].sort_values(["country", "budget", "zone", "week"])


def load(models: list[str]) -> pd.DataFrame:
    out = []
    for m in models:
        for p in WEIGHT:
            for h in (1, 4, 12):
                (a, ka), (b, kb) = blocks(NEW / p / f"rows_h{h}_{m}.parquet", p, h, m), blocks(old_file(m, p, h), p, h, f"{m} old")
                if not np.array_equal(ka.to_numpy(), kb.to_numpy()):
                    raise ValueError(f"{m} {p} h{h}: old and new forecasts do not score the same rows")
                out += [a, b]
    out += [blocks(WIDTH / p / f"rows_h{h}_{m}.parquet", p, h, m)[0] for m in WIDTHS for p in WEIGHT for h in (1, 4, 12)]
    d = pd.concat(out, ignore_index=True)
    dry = [blocks(NEW / p / f"rows_h{h}_{m}.parquet", p, h, m)[0] for m in DRY for p in WEIGHT for h in (1, 4, 12)
           if (NEW / p / f"done_h{h}_{m}").exists()]
    if len(dry) == 36:
        d = pd.concat([d, *dry], ignore_index=True)
    dev = {k: x[0, 0] for k, x in cells(d[d["model"].isin(WIDTHS + DRY)], n=1).items() if k[0] in GROUPS["2019-2021"]}
    s = pd.Series(dev).rename_axis(["period", "country", "horizon", "budget", "model"]).rename("s").reset_index()
    s["w"] = s["period"].map(WEIGHT)
    s = s.assign(s=s["s"] * s["w"]).groupby(["budget", "model"])[["s", "w"]].sum().pipe(lambda x: x["s"] / x["w"]).unstack()
    print("local-only log score on 2019-2021 by prior width\n", s.round(3).to_string())
    full = d
    for name, among in (("best local new", WIDTHS), ("best local dry", DRY), ("best local any", WIDTHS + DRY)):
        if set(among) <= set(s.columns):
            pick = s[list(among)].idxmax(axis=1).to_dict()
            print(name, pick)
            d = pd.concat([d, full[full["model"] == full["budget"].map(pick)].assign(model=name)], ignore_index=True)
    for tag in ("", " old"):
        w = d["budget"].map(BEST)
        d = pd.concat([d, d[d["model"] == w + tag].assign(model="best local" + tag)], ignore_index=True)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    v, rows = cells(load(a.models)), []
    s = pd.concat([pd.read_csv(NEW / p / f"scores_h{h}_{a.models[0]}.csv") for p in WEIGHT for h in (1, 4, 12)])
    enough = {(q.period, q.country, q.horizon, str(q.budget)) for q in s.itertuples() if q.n_fit >= 30}
    have = {k[4] for k in v}
    pairs = [(m, f"{m} old") for m in a.models] + [
        (x, y) for y in ("best local new", "best local dry", "best local any") for x in ("attc_raw", "seas_narrow", "country_y",
                                                                                       "best local new") if x != y and {x, y} <= have] + [(x + t, y + t) for t in ("", " old") for x, y in (
        ("attc_raw", "best local"), ("seas_narrow", "attc_raw"), ("attc_raw", "country_y")) if {x + t, y + t} <= have]
    for m, r in pairs:
        for g, ps in GROUPS.items():
            for lab, bs in GROUP_BUDGETS.items():
                for c in (None, *sorted({k[1] for k in v})):
                    k = [x[:4] for x in v if x[4] == m and x[0] in ps and x[3] in bs and (c is None or x[1] == c) and (*x[:4], r) in v
                         and ("rows" not in lab or x[:4] in enough)]
                    if not k:
                        continue
                    w = np.array([WEIGHT[x[0]] for x in k])
                    q = np.tensordot(w / w.sum(), np.stack([v[(*x, m)] - v[(*x, r)] for x in k]), 1)
                    rows += [{"model": m, "rival": r, "periods": g, "budget": lab, "country": c or "all", "metric": n, "est": q[0, j],
                              "lo": np.quantile(q[1:, j], 0.025), "hi": np.quantile(q[1:, j], 0.975)} for j, n in enumerate(METRICS)]
    t = pd.DataFrame(rows)
    t.to_csv(NEW / "gains.csv", index=False)
    t["s"] = [f"{x:+.3f} [{l:+.3f},{u:+.3f}]" for x, l, u in zip(t["est"], t["lo"], t["hi"])]
    with pd.option_context("display.width", 260):
        print(t[t["country"] == "all"].pivot(index=["model", "rival", "budget"], columns=["periods", "metric"], values="s").to_string())
        print(t[(t["budget"] == "all") & (t["country"] != "all")].pivot(index=["model", "rival", "country"], columns=["periods", "metric"], values="est").round(3).to_string())


if __name__ == "__main__":
    main()
