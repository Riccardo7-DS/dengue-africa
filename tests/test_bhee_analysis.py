"""Embedding diagnostics on synthetic districts with known structure."""
import numpy as np
import pandas as pd

from bhee.analyse_embeddings import analyse, climatology


def synthetic(rng, n=60, countries=6):
    c = np.repeat([f"C{i}" for i in range(countries)], n)
    adm = np.repeat(np.arange(countries * n // 6), 6)
    env = rng.normal(size=(len(c), 3)) + np.repeat(rng.normal(size=(len(adm) // 6, 3)), 6, 0)
    label = pd.factorize(c)[0]
    eff = pd.DataFrame({"zone": np.arange(len(c)), "country": c, "admin1": adm,
                        "incidence": env[:, 0] + 0.3 * rng.normal(size=len(c)), "epidemic": rng.normal(size=len(c)),
                        "s1": env[:, 1], "c1": rng.normal(size=len(c))})
    signal = np.tanh(env @ rng.normal(size=(3, 40))) + 0.05 * rng.normal(size=(len(c), 40))
    country_only = np.eye(countries)[label] @ rng.normal(size=(countries, 40)) + 0.1 * rng.normal(size=(len(c), 40))
    outlier = rng.normal(size=(len(c), 40)) + 3 * (label == 0)[:, None]
    return eff, {"signal": signal, "outlier": outlier, "country_only": country_only, "noise": rng.normal(size=(len(c), 40))}


def test_diagnostics_recover_the_structure():
    eff, blocks = synthetic(np.random.default_rng(0))
    dims, sh, rel = analyse(blocks, eff, [("noise", "signal")], 8)
    d, r = dims.set_index("block"), rel.set_index(["block", "outcome", "scope"]).sort_index()
    assert d.loc["signal", "participation_ratio"] < 6 < 20 < d.loc["noise", "participation_ratio"]
    assert d.loc["country_only", "country_accuracy"] > 0.95 and d.loc["signal", "country_accuracy"] < 0.4
    assert r.loc[("signal", "incidence", "within"), "r2"].iloc[0] > 0.6
    assert r.loc[("signal", "incidence", "abroad"), "r2"].median() > 0.6
    assert r.loc[("signal", "epidemic", "within"), "r2"].iloc[0] < 0.1       # unrelated outcome: no false positive
    assert r.loc[("country_only", "incidence", "within"), "r2"].iloc[0] < 0.1
    assert r.loc[("noise + signal", "incidence", "within"), "r2"].iloc[0] > 0.55
    s = sh.set_index(["block", "country"])
    # far_share is relative to the distances between the other countries: only a country unlike them stands out
    assert s.loc[("outlier", "C0"), "far_share"] > 0.9 and s.loc["signal", "far_share"].max() < 0.4
    assert s.loc["outlier"].drop("C0")["far_share"].max() < 0.4


def test_climatology_ignores_weeks_after_the_cutoff_and_missing_weeks():
    w = pd.date_range("2014-01-06", "2020-12-28", freq="7D")
    x = 2 + np.sin(2 * np.pi * w.dayofyear.to_numpy() / 365.25)[None, :, None] * np.ones((2, 1, 1))
    x[:, w > "2018-12-31"] = 99
    x[1, ::3] = np.nan
    np.testing.assert_allclose(climatology(x, w.values), [[2, 1, 0]] * 2, atol=1e-6)
