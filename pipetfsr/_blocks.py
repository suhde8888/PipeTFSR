"""Convolutional residual blocks shared by the two field networks."""
from torch import Tensor, nn
from torch.nn import functional as F


class FiLMResidualBlock(nn.Module):
    """Apply feature-wise scale and shift from a per-example condition."""

    def __init__(self, in_channels: int, out_channels: int, condition_width: int):
        super().__init__()
        self.norm_in = nn.GroupNorm(8, in_channels)
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm_out = nn.GroupNorm(8, out_channels)
        self.modulate = nn.Linear(condition_width, 2 * out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, feature: Tensor, condition: Tensor) -> Tensor:
        residual = self.conv_in(F.silu(self.norm_in(feature)))
        scale, shift = self.modulate(condition).chunk(2, dim=1)
        residual = (1 + scale[:, :, None, None]) * self.norm_out(residual)
        residual = residual + shift[:, :, None, None]
        return self.skip(feature) + self.conv_out(F.silu(residual))
