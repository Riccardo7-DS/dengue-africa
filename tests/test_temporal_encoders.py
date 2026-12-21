"""Smoke and regression tests for the optional ERA5 Mamba-2 encoder."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
import xarray as xr

from models.model_utils import ERA5Daily
from models.temporal import Mamba2TemporalMixer
from models.transformer import DenguePredictor, MediumResBranchAttention


class Mamba2TemporalTests(unittest.TestCase):
    """Check the causal mixer and its integration with the predictor."""

    def setUp(self) -> None:
        torch.manual_seed(19)

    def test_forward_and_gradients(self) -> None:
        for steps in (9, 15, 30, 45):
            with self.subTest(steps=steps):
                mixer = Mamba2TemporalMixer(32, state_dim=16)
                x = torch.randn(2, steps, 32, requires_grad=True)
                out = mixer(x)
                self.assertEqual(out.shape, x.shape)
                out.square().mean().backward()
                for tensor in (x, *mixer.parameters()):
                    self.assertIsNotNone(tensor.grad)
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                    self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_prefix_causality(self) -> None:
        mixer = Mamba2TemporalMixer(32, state_dim=16, quality_state_updates=True)
        x = torch.randn(2, 15, 32)
        quality = torch.rand(2, 15)
        changed = x.clone()
        changed[:, 8:] = torch.randn_like(changed[:, 8:])
        changed_quality = quality.clone()
        changed_quality[:, 8:] = 0
        torch.testing.assert_close(mixer(x, quality)[:, :8], mixer(changed, changed_quality)[:, :8])

    def test_missing_frames_ignore_payload_and_keep_day_slots(self) -> None:
        x = torch.randn(2, 9, 32, requires_grad=True)
        quality = torch.tensor([[1., 1., 0., 0., 0., 0., 1., 1., 1.], [0.] * 9])
        corrupted = x.detach().masked_fill(quality[..., None] == 0, float("nan"))
        for state_updates in (False, True):
            mixer = Mamba2TemporalMixer(32, state_dim=16, quality_state_updates=state_updates)
            y = mixer(x, quality)
            torch.testing.assert_close(y, mixer(corrupted, quality))
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y[quality == 0].count_nonzero().item(), 0)
            grad, = torch.autograd.grad(y[0, 6].square().sum(), x)
            self.assertGreater(grad[0, :2].abs().sum().item(), 0)
            self.assertEqual(grad[quality == 0].count_nonzero().item(), 0)

    def test_zero_step_preserves_state(self) -> None:
        mixer = Mamba2TemporalMixer(32, state_dim=16)
        x = torch.ones(1, 5, 1, 32)
        dt = torch.tensor([[[1.], [0.], [0.], [0.], [0.]]])
        write = torch.ones(1, 5, 16)
        read = torch.ones_like(write)
        y = mixer._scan(x, dt, torch.tensor([-1.]), write, read)
        torch.testing.assert_close(y, torch.full_like(y, 17.))

    def test_weekly_cache_cutoff_and_chronology(self) -> None:
        # The Feb 5 label includes observations through Feb 12.
        dates = pd.date_range("2024-01-01", periods=7, freq="W-MON")
        era = ERA5Daily.__new__(ERA5Daily)
        era._weekly_cache = xr.Dataset(
            {"temperature": (("time", "y", "x"), np.arange(7).reshape(7, 1, 1))},
            coords={"time": dates, "x": [0], "y": [0]},
        )
        era.T_max = 2
        era.transform = None
        query = (slice(0, 0), slice(0, 0), slice("2024-01-28", "2024-02-11"))
        era.complete_weeks = False
        torch.testing.assert_close(era[query]["image"].flatten(), torch.tensor([4., 5.]))
        era.complete_weeks = True
        torch.testing.assert_close(era[query]["image"].flatten(), torch.tensor([3., 4.]))

    def test_predictor_fusion_and_parameter_counts(self) -> None:
        x_med = torch.randn(2, 3, 33, 4, 4)
        counts = []
        for name in ("transformer", "mamba2"):
            with patch("models.transformer.HighResBranch", return_value=nn.Identity()):
                model = DenguePredictor(
                    med_in_ch=33, era5_temporal_encoder=name,
                    num_zones=4, output_size=(2, 2), decoder_channels=4,
                )
            counts.append(sum(p.numel() for p in model.med_branch.parameters()))
            y = model(
                torch.randn(2, 128), x_med, torch.randn(2, 1, 4, 4),
                torch.randn(2, 1, 4, 4), torch.zeros(2, 1, 2, 2),
            )
            self.assertEqual(y.shape, (2, 1, 2, 2))
            y.square().mean().backward()
            self.assertIsNotNone(model.med_branch.cnn[0].weight.grad)
        self.assertLess(abs(counts[1] - counts[0]) / counts[0], 0.01)

    def test_eval_encoder_causality(self) -> None:
        branch = MediumResBranchAttention(in_ch=3, temporal_encoder="mamba2").eval()
        x = torch.randn(2, 5, 3, 4, 4)
        outputs = []
        with torch.no_grad(), patch.object(branch, "fc", nn.Identity()):
            # Intercept the sequence before the common time mean.
            handle = branch.post_norm.register_forward_hook(
                lambda _module, _inputs, out: outputs.append(out),
            )
            try:
                branch(x)
                branch(x[:, :3].contiguous())
            finally:
                handle.remove()
        torch.testing.assert_close(outputs[0][:, :3], outputs[1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_reference(self) -> None:
        cpu = Mamba2TemporalMixer(32, state_dim=16, quality_state_updates=True)
        gpu = Mamba2TemporalMixer(32, state_dim=16, quality_state_updates=True).cuda()
        gpu.load_state_dict(cpu.state_dict())
        x = torch.randn(2, 45, 32, requires_grad=True)
        x_gpu = x.detach().cuda().requires_grad_()
        quality = torch.rand(2, 45)
        quality[:, 5:36] = 0
        y = cpu(x, quality)
        y_gpu = gpu(x_gpu, quality.cuda())
        torch.testing.assert_close(y, y_gpu.cpu(), atol=2e-4, rtol=3e-3)
        y.square().mean().backward()
        y_gpu.square().mean().backward()
        torch.testing.assert_close(x.grad, x_gpu.grad.cpu(), atol=2e-5, rtol=5e-3)
        for p_cpu, p_gpu in zip(cpu.parameters(), gpu.parameters()):
            torch.testing.assert_close(p_cpu.grad, p_gpu.grad.cpu(), atol=2e-5, rtol=5e-3)


if __name__ == "__main__":
    unittest.main()
