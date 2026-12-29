import numpy as np
import pytest

torch = pytest.importorskip("torch")
from bhee.residual_train import Correction, Encoder, loss, train  # noqa: E402


def data(n=6000, effect=0.8):
    r = np.random.default_rng(0)
    x, c = r.normal(size=(n, 8)).astype(np.float32), np.array([f"C{i}" for i in r.integers(0, 8, n)])
    m = np.repeat(r.normal(2, 1, (n, 1)), 16, 1)
    y = r.poisson(r.gamma(2, np.exp(m[:, 0] + effect * x[:, 0]) / 2))
    t = {"y": y, "trunc": np.zeros(n), "m": m, "la": np.full((n, 16), np.log(0.5))}
    return torch.from_numpy(x), {k: torch.tensor(np.asarray(v, np.float32)) for k, v in t.items()}, c


def test_loss_is_a_truncated_nb():
    y = torch.arange(1, 4000, dtype=torch.float32)
    one = torch.ones(len(y))
    l = loss(0 * y, torch.tensor(0.0), y, one, one[:, None] * 1.5, one[:, None] * -0.5)
    assert abs(torch.exp(-l).sum().item() - 1) < 1e-3


def test_correction_starts_at_zero_and_learns_a_real_effect_only():
    x, t, c = data()
    assert torch.allclose(Correction(8)(x), torch.zeros(len(x))) and torch.allclose(Correction(8, True)(torch.randn(5, 9, 6)), torch.zeros(5))
    m, i = train(x, 8, False, t, c, ["C0", "C1"], 0, 400, batch=1024)
    f = m(x).detach().numpy()
    assert np.corrcoef(f, x[:, 0])[0, 1] > 0.95 and i["held_out_gain"] > 0.05
    x, t, c = data(effect=0.0)
    assert train(x, 8, False, t, c, ["C0", "C1"], 0, 200, batch=1024)[1]["held_out_gain"] < 0.01


def test_encoder_shape():
    assert Encoder()(torch.randn(3, 9, 6), torch.rand(3, 9) < 0.4).shape == (3, 8)
