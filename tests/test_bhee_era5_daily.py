"""District means of the daily ERA5 statistics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bhee.era5_daily import nearest, unit_means  # noqa: E402


def test_nearest():
    assert nearest(np.array([0., 1, 2]), np.array([-1., .4, .6, 1.9, 5])).tolist() == [0, 0, 1, 2, 2]


def test_unit_means_skip_sea_cells():
    f = np.array([[1., 3, np.nan], [2., 4, np.nan]])
    m = unit_means(f, np.array([0, 0, 0, 1]), np.array([0, 1, 2, 2]), np.array([1., 3, 9, 1]), 2)
    assert np.allclose(m[:, 0], [2.5, 3.5]) and np.isnan(m[:, 1]).all()
