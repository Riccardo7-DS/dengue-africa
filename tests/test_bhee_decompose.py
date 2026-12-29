import numpy as np

from bhee.decompose import NAMES, PARTS, S, combine, permuted, shapley, subsets


def draws(shift):
    r = np.random.default_rng(shift)
    return {k: r.normal(shift, 1, (S, 1)) for part in PARTS.values() for k in part}


def test_shapley_adds_up_and_finds_the_part():
    w = dict(zip(NAMES, (1.0, 0.0, -2.0, 0.5, 3.0)))
    v = {c: np.array([sum(w[n] for n in c) + (4.0 if {"level", "season"} <= set(c) else 0.0)]) for c in subsets()}
    s = shapley(v)
    assert np.isclose(sum(x[0] for x in s.values()), v[tuple(NAMES)][0] - v[()][0])
    assert np.isclose(s["dispersion"][0], 3) and np.isclose(s["level"][0], 3) and np.isclose(s["season"][0], 2)


def test_combine_and_permute():
    g, l = draws(5), draws(0)
    c = combine(g, l, ("level",))
    assert all(np.array_equal(c[k], (g if k in PARTS["level"] else l)[k]) for k in c)
    p = permuted(g, 1)
    assert all(np.array_equal(np.sort(p[k], 0), np.sort(g[k], 0)) for k in g)
    i = [int(np.flatnonzero(g["a"][:, 0] == x)[0]) for x in p["a"][:, 0]]
    assert np.array_equal(p["ysd_a"], g["ysd_a"][i])          # a part stays together
