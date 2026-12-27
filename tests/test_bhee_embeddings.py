"""District embedding extraction on a small synthetic tile set with the real V15 network (random weights).

Run in an environment with torch and timm: pytest tests/test_bhee_embeddings.py
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bhee.pooling import DistrictAccumulator, TilePooler, nearest, tile_axis

SRC = Path(__file__).resolve().parents[1] / "src"
CELL = 4.27 / 102


def test_pooling_matches_by_coordinates_and_merges_tiles():
    lat, lon = tile_axis(0, 1, 10, descending=True), tile_axis(0, 1, 10)
    zone = np.where(lat[:, None] > 0.5, 0, 1) * np.ones((10, 10), int)
    pop = np.ones((10, 10))
    pop[:, :5] = 3
    p = TilePooler(zone, lat, lon, {"mean": np.ones((10, 10)), "pop": pop})
    south_up = tile_axis(0, 1, 5)                                  # feature grid stored south-up
    f = np.add.outer(south_up * 10, tile_axis(0, 1, 5))
    acc = DistrictAccumulator(2, (1,))
    W, w = p.cell_weights(south_up, tile_axis(0, 1, 5))["mean"]
    acc.add(p.zones, W @ f.reshape(-1, 1), w)
    north, south = acc.result()[:, 0]
    assert north > south + 4
    W, w = p.cell_weights(south_up, tile_axis(0, 1, 5))["pop"]
    assert (W @ f.reshape(-1, 1) / w[:, None])[0, 0] < north        # weight moved west, f grows eastwards
    acc.add(np.array([1]), np.array([[100.0]]), np.array([50.0]))   # second tile holds the rest of district 1
    assert np.isclose(acc.result()[1, 0], (south * 50 + 100) / 100)
    assert nearest(np.array([0.0, 1.0]), np.array([5.0]))[0] == -1


torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")


class Layer:
    """Raster reader: field(lat, lon) on an n x n grid of the query box, north-up unless told otherwise."""

    def __init__(self, field, n, descending=True, ds=None):
        self.field, self.n, self.desc, self.ds = field, n, descending, ds

    def __getitem__(self, q):
        lat = tile_axis(q[1].start, q[1].stop, self.n, self.desc)
        lon = tile_axis(q[0].start, q[0].stop, self.n)
        a = np.stack([f(lat[:, None], lon[None]) * np.ones((self.n, self.n)) for f in self.field])
        return {"image": torch.tensor(a, dtype=torch.float32)}


class Cube:
    """Label-grid layer (zone map, population) with coordinates, rows north-up."""

    def __init__(self, field, lat, lon):
        self.f, self.ds = field, {"y": pd.Series(lat), "x": pd.Series(lon)}
        self.lat, self.lon = lat, lon

    def __getitem__(self, q):
        i = (self.lat >= q[1].start) & (self.lat <= q[1].stop)
        j = (self.lon >= q[0].start) & (self.lon <= q[0].stop)
        return {"image": torch.tensor(self.f(self.lat[i][:, None], self.lon[j][None]), dtype=torch.float32)[None, None]}


def coast(lat, lon):                    # land south of a sloping coast line
    return lat < 2.5 + 0.2 * lon


class Era5:
    T_max, T_offset = 9, 1

    def __init__(self, weeks, flip=False):
        self.y_coords, self.x_coords = np.arange(0.05, 8.54, 0.1), np.arange(0.05, 8.54, 0.1)
        self.weeks, self.flip = weeks, flip

    def __getitem__(self, q):
        la = self.y_coords[(self.y_coords >= q[1].start) & (self.y_coords <= q[1].stop)]
        lo = self.x_coords[(self.x_coords >= q[0].start) & (self.x_coords <= q[0].stop)]
        lab = pd.date_range("2016-01-04", self.weeks[-1], freq="7D")
        lab = lab[(lab >= q[2].start) & (lab <= q[2].stop)][-9:]
        land = coast(la[:, None], lo[None])
        if self.flip:
            land = land[::-1]
        code = (lab - pd.Timestamp("2016-01-04")).days.values / 700 + 0.1
        x = np.stack([np.stack([np.where(land, c, 0), np.where(land, la[:, None] / 10 + 0.1, 0)]) for c in code])
        return {"image": torch.tensor(x, dtype=torch.float32)}


def make_base(weeks, flip=False):
    tiles = [(slice(x, x + 4.27), slice(y, y + 4.27)) for x in (0.0, 4.27) for y in (0.0, 4.27)]
    g = np.arange(CELL / 2, 8.54, CELL)
    zone = lambda la, lo: np.where(coast(la, lo), 1 + np.floor(lo / 2) + 5 * np.floor(la / 2), -1)   # as the cube: 1..N, -1 outside
    pop = lambda la, lo: np.where(coast(la, lo), 1 + 50 * (la > 1), 0) * np.ones(np.broadcast(la, lo).shape)
    b = types.SimpleNamespace(
        time_pairs=[(t, t) for t in weeks], spatial_queries=tiles, valid_indices=[(s, 0) for s in range(4)],
        era5=Era5(weeks, flip), patch_size=(512, 512), patch_size_era5=(43, 43), patch_size_static=(102, 102),
        spatial_conditioning=Cube(zone, g[::-1], g), coverage_pop=Cube(pop, g[::-1], g),
        viirs=Layer([pop] * 3, 512), land_cover=Layer([lambda la, lo: np.where(coast(la, lo), 5.0, 17.0)], 102),
        static=Layer([lambda la, lo: 0 * la * lo] + [lambda la, lo: np.where(coast(la, lo), 1.0 + la, 0.0)] * 4, 102),
        population=types.SimpleNamespace(__getitem__=None))

    class Pop:
        def __getitem__(self, q):
            return torch.zeros(102, 102)
    b.population = Pop()
    b._pad_to_size = lambda t, h, w: torch.nn.functional.pad(
        t[..., :h, :w], (0, w - min(w, t.shape[-1]), 0, h - min(h, t.shape[-2])))
    return b


@pytest.fixture(scope="module", params=["tile"])
def net(request):
    monkey = pytest.MonkeyPatch()
    # packages without their __init__ (which import the whole pipeline)
    for name in ("models", "utils"):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(SRC / name)]
        monkey.setitem(sys.modules, name, pkg)
    pkg = sys.modules["models"]
    tr = types.ModuleType("models.training")
    tr._STATIC_NORM = {"channels": ["risk", "elevation", "slope_mean", "travel_time_log1p",
                                    "Surveillance_map_wmean_4326"], "gpw": {}}
    tr._model_static_input = lambda x, pop, zero_risk: torch.cat([x, pop[:, None]], 1)
    monkey.setitem(sys.modules, "models.training", tr)
    # model_utils imports torchgeo: take only the one function that is needed
    import ast
    mu = types.ModuleType("models.model_utils")
    mu.np, mu.torch = np, torch
    tree = ast.parse((SRC / "models/model_utils.py").read_text())
    f = [n for n in tree.body if getattr(n, "name", "") == "era5_cell_channels"]
    exec(compile(ast.Module(body=f, type_ignores=[]), "model_utils.py", "exec"), mu.__dict__)
    monkey.setitem(sys.modules, "models.model_utils", mu)
    pkg.training = tr
    make = timm.create_model
    timm.create_model = lambda *a, **k: make(*a, **{**k, "pretrained": False})
    try:
        from models.transformer import DenguePredictor
        torch.manual_seed(0)
        m = DenguePredictor(med_in_ch=8, static_in_ch=6, add_lc=True, num_zones=30, output_size=(8, 8), hidden_dim=8,
                            decoder_channels=2, **{f"{k}_pool": request.param for k in ("era5", "static", "lc")})
    finally:
        timm.create_model = make
    m.high_branch.encoder.set_grad_checkpointing(False)
    yield m.eval()
    monkey.undo()


def test_maps_agree_with_the_branches(net):
    from bhee import extract_embeddings as ee
    with torch.no_grad():
        x = torch.rand(1, 3, 512, 512)
        f = ee.viirs_map(net, x)
        assert f.shape == (1, 768, 16, 16)
        one = net.high_branch.encoder(x[:, :, 256:, :256])                    # crop row 1, column 0
        assert torch.allclose(f[0, :, 8:, :8].mean((1, 2)), one[0], atol=1e-4)
        lc = torch.randint(0, 18, (1, 1, 102, 102))
        b = net.lc_branch
        assert torch.allclose(b.fc(b.conv[2](ee.lc_map(net, lc))), b(lc), atol=1e-5)
        s = torch.rand(1, 6, 102, 102)
        enc = net.static_branch.encoder
        assert torch.allclose(enc[6:](ee.static_map(net, s)), net.static_branch(s), atol=1e-5)


def run(net, tmp, monkeypatch, flip=False, **opt):
    from bhee import extract_embeddings as ee
    weeks = pd.date_range("2017-10-02", periods=70, freq="7D")
    vars(ee.OPT).update(dict(bhee_out=str(tmp), encoder="trained", random_seed=1, zero_location=False, static_year=2018,
                             check_dump=None, check_npz=None, max_tiles=0) | opt)
    monkeypatch.setattr(ee, "MIN_TILES_CHECK", 2)
    base = make_base(weeks, flip)
    base.era5_cell_coords = getattr(net, "era5_pool", "tile") == "district"
    log = types.SimpleNamespace(info=lambda *a: None)
    ee.extract(net, None, types.SimpleNamespace(dataset=base), torch.device("cpu"), {"device": "cpu", "amp": False},
               log, tmp, 100 + np.arange(30), [])
    return {p.stem: np.load(p) for p in Path(tmp).glob("*.npz")}, weeks


def test_extract_writes_aligned_district_embeddings(net, tmp_path, monkeypatch):
    from bhee import extract_embeddings as ee
    out, weeks = run(net, tmp_path, monkeypatch)
    assert set(out) == {"era5", "viirs", "lc", "raw_lc", "raw_static", "raw_viirs", *ee.STATIC_GROUPS}
    share = out["raw_lc"]["mean"][:, 5]
    assert np.allclose(share[np.isfinite(share)], 1)                # every district cell is land class 5
    e = out["era5"]
    assert e["mean"].shape == (30, 70, 128) and (e["zone"] == 100 + np.arange(30)).all()
    seen = np.isfinite(out["lc"]["mean"]).all(1)
    codes = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    assert set(np.flatnonzero(seen)) >= {0, 1, 2, 3} and set(np.flatnonzero(seen)) <= codes | {10, 11, 12, 13, 14}
    # week axis: the row of week t equals the last time step of V15's own window for t
    z, t = 0, 40
    tile = ee.Tile(make_base(weeks), make_base(weeks).spatial_queries[0], torch.device("cpu"))
    pooler = tile.pooler(weeks[60])
    x, lat, lon = tile.era5(weeks[t], False)
    with torch.no_grad():
        fm = ee.era5_map(net, x)[-1, :, :len(lat), :len(lon)].reshape(128, -1).T.numpy()
    W, w = pooler.cell_weights(lat, lon, (x[-1, :-6].abs().sum(0) > 0).numpy()[:len(lat), :len(lon)])["mean"]
    np.testing.assert_allclose(e["mean"][z, t], (W @ fm / w[:, None])[list(pooler.zones).index(z + 1)], atol=1e-3)
    assert np.isnan(e["mean"][z, 0]).all() and np.isfinite(e["mean"][z, 1:]).all()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert all(v["used"] > v["flipped"] for v in meta["orientation"].values())


def test_flipped_input_is_rejected(net, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="era5"):
        run(net, tmp_path, monkeypatch, flip=True)


def test_random_encoder_differs_and_is_finite(net, tmp_path, monkeypatch):
    import copy
    a, _ = run(net, tmp_path / "a", monkeypatch)
    b, _ = run(copy.deepcopy(net), tmp_path / "b", monkeypatch, encoder="random")
    x, y = a["static_all"]["mean"], b["static_all"]["mean"]
    assert (np.isfinite(x) == np.isfinite(y)).all() and not np.allclose(np.nan_to_num(x), np.nan_to_num(y))


def test_main_block_runs_inside_the_module(tmp_path, monkeypatch):
    from bhee import extract_embeddings as ee
    (tmp_path / "fake_training.py").write_text("X = 1\ndef f():\n    return X\nif __name__ == '__main__':\n    X = 5\n")
    monkeypatch.syspath_prepend(tmp_path)
    import fake_training
    ee.run_main_block(fake_training)
    assert fake_training.f() == 5


@pytest.mark.parametrize("net", ["district"], indirect=True)
@pytest.mark.parametrize("encoder", ["trained", "random"])
def test_district_attention_is_reproduced(net, tmp_path, monkeypatch, encoder):
    """Weekly features + the attention applied afterwards = the district output of V15's own branch."""
    import copy
    from bhee.attention import attended
    from models.transformer import MediumResBranchAttention
    out, weeks = run(copy.deepcopy(net), tmp_path, monkeypatch, encoder=encoder)
    m = MediumResBranchAttention(in_ch=8, out_dim=128).eval()
    m.load_state_dict(torch.load(tmp_path / "med_branch.pt", weights_only=True))
    a = attended(m, out["era5_gated"]["mean"], f=lambda m, b: m._temporal(b))
    b = out["era5_vec"]["mean"]
    ok = np.isfinite(a).all(2) & np.isfinite(b).all(2)
    assert ok.any(1).sum() >= 6 and ok.any(0).sum() >= 5
    whole = [0, 1]            # inside one tile; at the coast this synthetic sea has 0 instead of NaN, which only V15 counts as land
    d = np.linalg.norm(a - b, axis=2) / np.linalg.norm(b, axis=2)
    assert np.nanmax(np.where(ok, d, np.nan)[whole]) < 0.005
    assert np.isfinite(out["static_vec"]["mean"]).all(1).sum() >= 6 and out["lc_vec"]["mean"].shape[0] == 30


def test_npz_check(tmp_path, monkeypatch):
    from bhee import extract_embeddings as ee
    rng, n = np.random.default_rng(0), 400
    d = pd.DataFrame({"week": pd.Timestamp("2022-05-02"), "zone": rng.integers(100, 130, n), "y": rng.gamma(1, 9, n),
                      "lam": rng.gamma(1, 9, n)})
    mod = types.ModuleType("models.test_dump_weekly")
    mod._bhee_original_run = lambda *a, file_name, **k: d.to_parquet(tmp_path / file_name)
    monkeypatch.setitem(sys.modules, "models.test_dump_weekly", mod)
    ee.OPT.bhee_out, ee.OPT.check_npz = str(tmp_path), str(tmp_path)
    ds = types.SimpleNamespace(dataset=[0] * n, indices=np.arange(n))
    log = types.SimpleNamespace(info=lambda *a: None)

    def save(lam):
        np.savez(tmp_path / "test_predictions_2022_rank0.npz", zone_codes=np.arange(100, 130), y=d["y"], lam=lam,
                 zone_idx=d["zone"] - 99)
        return ee.check_npz(None, None, ds, None, {}, log, None, None)
    assert save(d["lam"])["median_abs_log_ratio"] < 1e-9
    with pytest.raises(RuntimeError):
        save(d["lam"] * 1.2)


def test_zone_map_shifts_a_tile_that_starts_north_of_the_label_grid():
    from types import SimpleNamespace

    import bhee.extract_embeddings as ee
    t = object.__new__(ee.Tile)
    t.x, t.y, t.dev = slice(0, 1), slice(0, 1), torch.device("cpu")
    t.b = SimpleNamespace(patch_size_static=(10, 10), _label_offset=lambda x, y: (3, 0))
    t.zone, t.zlat, t.zlon = np.full((7, 10), 5), 10 - 0.5 * np.arange(7), 0.5 * np.arange(10)
    z, lat, lon = t.zone_map()
    assert (z[0, :3] == 0).all() and (z[0, 3:] == 5).all()
    assert np.allclose(lat, 11.5 - 0.5 * np.arange(10)) and np.allclose(lon, t.zlon)
    del t.b._label_offset                                  # older model code: top-left corner
    z, lat, lon = t.zone_map()
    assert (z[0, :7] == 5).all() and (z[0, 7:] == 0).all() and np.allclose(lat, t.zlat)
