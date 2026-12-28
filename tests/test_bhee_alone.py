import numpy as np
import pytest

pytest.importorskip("numpyro")
from bhee.inference import alone_prior, wide_prior
from bhee.model import BLOCKS, SPECS


def test_alone_prior_is_generic_and_scaled():
    w = wide_prior(SPECS["attc_raw"])
    for name, k in (("alone_q", 0.25), ("alone_half", 0.5), ("alone", 1.0), ("alone_x3", 3.0)):
        p = alone_prior(SPECS[name])
        assert p.keys() == w.keys()
        for b in SPECS[name].blocks():
            assert np.allclose(p[f"{b}_mean"], BLOCKS[b][1]) and np.allclose(p[f"{b}_sd"], k * np.asarray(w[f"{b}_sd"]))
        assert all(p[f"ysd_log_{b}"] == w[f"ysd_log_{b}"] for b in SPECS[name].spreads())
