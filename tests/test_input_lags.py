"""Input lags (2026-12-21): --viirs_lag_months and --lc_lag_years never read a later product than allowed."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.model_utils import LandCoverData  # noqa: E402


def _lc(tmp_path: Path, causal: bool) -> LandCoverData:
    for y in (2012, 2013, 2015):
        (tmp_path / f"MCD12Q1_latin_america_{y}.nc").touch()
    return LandCoverData(tmp_path, causal_years=causal)


def test_causal_land_cover_year_never_later(tmp_path):
    lc = _lc(tmp_path, causal=True)
    assert lc._year_at_or_before(2014) == 2013          # nearest would also give 2013 or 2015; causal never 2015
    assert lc._year_at_or_before(2016) == 2015
    assert lc._year_at_or_before(2013) == 2013
    assert lc._year_at_or_before(2011) == 2012          # before the first file: first file, logged


def test_default_land_cover_rule_unchanged(tmp_path):
    lc = _lc(tmp_path, causal=False)
    assert lc._nearest_year(2014) == 2013               # min() keeps the first of the tied years
    assert lc._nearest_year(2011) == 2012


def test_viirs_month_lag_arithmetic():
    """Same expression as DengueDataset.__getitem__."""
    for week, lag, want in (("2020-03-02", 1, "2020-02-01"), ("2020-01-06", 1, "2019-12-01"),
                            ("2020-03-30", 0, "2020-03-01")):
        t_viirs = pd.Timestamp(week).to_period("M").to_timestamp()
        got = (pd.Timestamp(t_viirs).to_period("M") - lag).to_timestamp()
        assert got == pd.Timestamp(want)
