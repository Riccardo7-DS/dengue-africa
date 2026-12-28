import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("scipy")
from bhee.similarity import evaluate, table  # noqa: E402


def test_true_similarity_wins_and_unrelated_similarity_does_not():
    r = np.random.default_rng(0)
    n, country = 240, np.repeat(["A", "B", "C"], 80)
    env, other = r.normal(size=(n, 2)), r.normal(size=(n, 2))
    level = np.sin(env[:, 0] * 1.2) + 0.5 * env[:, 1] + 0.3 * r.normal(size=n) + np.repeat([0.0, 3.0, -2.0], 80)
    d = pd.DataFrame({"zone": np.arange(n), "country": country, "admin1": [f"p{i % 10}" for i in range(n)], "level": level, "sd": 0.1})
    o = evaluate(d, {"none": [], "env": [env], "other": [other]}, ["A", "B"])
    t = table(o, "none").set_index(["split", "kernel"])
    for s in ("blocks", "own", "country"):
        assert t.loc[(s, "env"), "lo"] > 0.2 and t.loc[(s, "env"), "r"] > 0.7
        assert t.loc[(s, "other"), "gain"] < 0.05
    assert t.loc[("blocks", "env"), "gain"] > t.loc[("own", "env"), "gain"] - 0.05       # more countries do not hurt here
