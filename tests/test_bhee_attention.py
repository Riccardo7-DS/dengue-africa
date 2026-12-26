"""V15's temporal attention on district features (needs torch and timm)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("timm")
from bhee.attention import after_cnn, attended, branch  # noqa: E402


def test_equals_v15_branch_on_a_uniform_tile():
    m = branch(None)
    x = torch.randn(2, 9, 33, 1, 1).expand(-1, -1, -1, 43, 43).contiguous()
    f = m.cnn(torch.nn.functional.pad(x, (0, 0, 0, 0)).reshape(18, 33, 43, 43))
    f = f[:, :, 20:21, 20:21].expand(-1, -1, 43, 43).contiguous()              # interior value: no border effect
    cnn, m.cnn = m.cnn, torch.nn.Identity()
    with torch.no_grad():
        ref = m(f.reshape(2, 9, 128, 43, 43))
        assert torch.allclose(after_cnn(m, f[:, :, 0, 0].reshape(2, 9, 128)), ref, atol=1e-3)


def test_window_uses_no_later_week():
    m, x = branch(None), np.random.default_rng(0).normal(size=(3, 20, 128)).astype(np.float32)
    y = x.copy()
    y[:, 15:] += 5
    a, b = attended(m, x), attended(m, y)
    assert np.isnan(a[:, :8]).all() and np.allclose(a[:, 8:15], b[:, 8:15]) and not np.allclose(a[:, 15], b[:, 15])
