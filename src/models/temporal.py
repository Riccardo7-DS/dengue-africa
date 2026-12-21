"""Causal Mamba-2 sequence mixing with optional observation quality."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _stub_incompatible_mamba_ssm_cuda_extension() -> None:
    """Let `import mamba_ssm` succeed on hosts that can't run its unused parts.

    `mamba_ssm/__init__.py` unconditionally imports (a) the Mamba-1
    `selective_scan_cuda` extension and (b) the Mamba-3 module, neither of
    which the Mamba-2 SSD path used here ever calls. (a) raises ImportError
    on hosts whose glibc predates the wheel's build environment; (b) needs a
    `triton.set_allocator` API newer than the triton pinned to this torch
    build. Stub/patch both so the rest of `mamba_ssm` still loads.
    """
    import sys
    import types

    if "selective_scan_cuda" not in sys.modules:
        try:
            import selective_scan_cuda  # noqa: F401
        except ImportError:
            sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")

    import triton

    if not hasattr(triton, "set_allocator"):
        triton.set_allocator = lambda *args, **kwargs: None


class Mamba2TemporalMixer(nn.Module):
    """Mix [batch, time, channels] with a depthwise causal convolution and SSD.

    Quality is optional [batch, time] reliability in [0, 1]. Zero reliability
    masks the observation. State gating additionally attenuates writes and
    shortens the effective decay step. CPU uses the same recurrence directly.
    """

    def __init__(
        self,
        dim: int,
        state_dim: int = 64,
        head_dim: int = 32,
        conv_width: int = 3,
        chunk_size: int = 32,
        quality_state_updates: bool = False,
    ) -> None:
        super().__init__()
        if dim % head_dim:
            raise ValueError("Mamba-2 width must be divisible by head_dim")
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.dim = dim
        self.state_dim = state_dim
        self.conv_width = conv_width
        self.chunk_size = chunk_size
        self.quality_state_updates = quality_state_updates

        conv_channels = dim + 2 * state_dim
        self.in_proj = nn.Linear(dim, dim + conv_channels + self.heads, bias=False)
        self.conv = nn.Conv1d(
            conv_channels, conv_channels, conv_width,
            groups=conv_channels, padding=conv_width - 1,
        )
        self.dt_bias = nn.Parameter(torch.full((self.heads,), math.log(math.expm1(0.03))))
        self.log_decay = nn.Parameter(torch.linspace(1, 4, self.heads).log())
        self.skip = nn.Parameter(torch.ones(self.heads))
        self.norm = nn.RMSNorm(dim, eps=1e-5)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _scan(
        self, x: torch.Tensor, dt: torch.Tensor, decay: torch.Tensor,
        write: torch.Tensor, read: torch.Tensor,
    ) -> torch.Tensor:
        if x.is_cuda:
            try:
                _stub_incompatible_mamba_ssm_cuda_extension()
                from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
            except (ImportError, OSError) as exc:
                raise RuntimeError(
                    "CUDA Mamba-2 requires mamba-ssm built for the installed PyTorch/CUDA."
                ) from exc

            return mamba_chunk_scan_combined(
                x, dt, decay, write.unsqueeze(2), read.unsqueeze(2),
                chunk_size=self.chunk_size, D=self.skip.float(),
            )

        state = dt.new_zeros(x.shape[0], self.heads, self.head_dim, self.state_dim)
        outputs = []
        for x_t, dt_t, write_t, read_t in zip(
            x.unbind(1), dt.unbind(1), write.unbind(1), read.unbind(1)
        ):
            retention = (dt_t * decay).exp()[:, :, None, None]
            update = (dt_t[:, :, None] * x_t.float()).unsqueeze(-1)
            state = retention * state + update * write_t[:, None, None, :].float()
            y_t = (state * read_t[:, None, None, :].float()).sum(-1)
            outputs.append(y_t + self.skip.float()[None, :, None] * x_t)
        return torch.stack(outputs, dim=1).to(x.dtype)

    def forward(self, features: torch.Tensor, quality: torch.Tensor | None = None) -> torch.Tensor:
        """Return a sequence with the same shape, masking unavailable inputs."""
        if quality is not None:
            if quality.shape != features.shape[:2]:
                raise ValueError("quality must have shape [batch, time]")
            quality = torch.nan_to_num(quality.to(features), nan=0.0).clamp(0, 1)
            q = quality.unsqueeze(-1)
            features = features.masked_fill(q == 0, 0) * q

        gate, xbc, dt = self.in_proj(features).split(
            [self.dim, self.dim + 2 * self.state_dim, self.heads], dim=-1,
        )
        xbc = self.conv(xbc.transpose(1, 2))[..., :features.size(1)]
        xbc = F.silu(xbc.transpose(1, 2).contiguous())
        x, write, read = xbc.split([self.dim, self.state_dim, self.state_dim], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        if quality is not None:
            write = write.masked_fill(q == 0, 0)
            if self.quality_state_updates:
                dt = dt * q.float()
                write = write * q

        x = x.unflatten(-1, (self.heads, self.head_dim))
        y = self._scan(x, dt, -self.log_decay.float().exp(), write, read)
        return self.out_proj(self.norm(y.flatten(2) * F.silu(gate)))
