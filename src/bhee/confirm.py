"""One-time confirmation on 2022-2024 (period B): learning from other countries, and the local update.

Fixed on 2026-12-28 before any local-only fit was run or scored on this period. Models: attc_raw (global: prior learned
from the other countries, updated locally), its budget 0 (global, not updated), alone_q / alone_half / alone / alone_x3
(target country alone, generic prior with sds x 0.25 / 0.5 / 1 / 3). Nine countries, horizons 1, 4, 12, budgets 1, 3, 6, 12
months and full. Gain, weights and intervals as in bhee.compare_variants.

Tests, each confirmed if its 95% interval excludes zero on the stated side:
  1  global + update beats local-only with 1-12 months of data (four budgets together). Rival: alone_q, the strongest of the
     four widths on average on 2019-2021.
  2  the same against the width that was best for each budget on 2019-2021 (BEST), chosen there and not here.
  3  with 1 and 3 months of data (together) the update makes the global model worse.
  4  with 12 months and full history (together) the update makes it better.
Expected and reported without a test: no gain over local-only with full history; 6 months unclear for the update.
Not blind: attc_raw itself was scored on this period in the earlier Phase 3, so tests 3 and 4 are weaker evidence than 1, 2.

Usage  PYTHONPATH=src python -m bhee.confirm   (reads outputs/bhee/confirm_local/B)
Output outputs/bhee/confirm_local/gains.csv
"""
from __future__ import annotations

import pandas as pd

import bhee.compare_variants as cv
from bhee.data import ROOT

BUDGETS = ("1", "3", "6", "12", "full")
SHORT = ("1", "3", "6", "12")
BEST = {"1": "alone_q", "3": "alone_q", "6": "alone_q", "12": "alone", "full": "alone"}
WIDTHS = ("alone_q", "alone_half", "alone", "alone_x3")


def rivals(d: pd.DataFrame) -> pd.DataFrame:
    """Adds two composed models: not_updated (budget 0 next to every budget) and best (BEST per budget)."""
    zero = d[(d["model"] == "attc_raw") & (d["budget"] == "0")]
    best = d[d["model"] == d["budget"].map(BEST)]
    return pd.concat([d[d["budget"] != "0"], best.assign(model="best"),
                      *(zero.assign(budget=b, model="not_updated") for b in BUDGETS)], ignore_index=True)


def main() -> None:
    cv.FOLDERS[:] = [ROOT / "outputs/bhee/confirm_local"]
    cv.WEIGHT["B"] = 36.0
    models = {"attc_raw", *WIDTHS}
    d = cv.load(models, ["B"])
    d = rivals(d.assign(budget=d["budget"].astype(str)))
    bad = cv.unconverged(models, ["B"])
    print(f"{len(bad)} fits not converged, kept")
    g = {r: cv.gains(cv.cell_sums(d, "attc_raw", r)) for r in (*WIDTHS, "best", "not_updated")}
    pick = lambda x, b: x[x.index.get_level_values("budget").isin(b)]
    out = [cv.summary(pick(g[r], b), None).assign(test=t, rival=r) for t, r, b in (
        ("1", "alone_q", SHORT), ("2", "best", SHORT), ("3", "not_updated", ("1", "3")), ("4", "not_updated", ("12", "full")))]
    for r, x in g.items():
        out += [cv.summary(x, by).assign(test="", rival=r) for by in (None, "budget", "horizon")]
        out += [cv.summary(pick(x, SHORT), "country").assign(test="1-12 months", rival=r)]
    t = pd.concat(out, ignore_index=True)
    t.to_csv(ROOT / "outputs/bhee/confirm_local/gains.csv", index=False)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
