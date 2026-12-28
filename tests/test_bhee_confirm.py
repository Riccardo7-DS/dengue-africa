import pandas as pd

from bhee.confirm import BEST, BUDGETS, rivals


def test_composed_rivals():
    d = pd.DataFrame([{"model": m, "budget": b, "zone": 1, "log_score": i * 10 + j}
                      for i, m in enumerate(("attc_raw", "alone_q", "alone")) for j, b in enumerate(("0", *BUDGETS)) if m == "attc_raw" or b != "0"])
    r = rivals(d)
    assert (r[r["model"] == "not_updated"]["log_score"] == 0).all() and set(r[r["model"] == "not_updated"]["budget"]) == set(BUDGETS)
    best = r[r["model"] == "best"].set_index("budget")["log_score"]
    for b, m in BEST.items():
        assert best[b] == d[(d["model"] == m) & (d["budget"] == b)]["log_score"].item()
    assert not (r["budget"] == "0").any()
