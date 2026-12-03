"""Deterministic, ray-conditioned coarse-to-fine temperature decoding."""
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._blocks import FiLMResidualBlock


class DetailDecoder(nn.Module):
    """Refine a coarse field with a three-scale residual U-Net."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(4, 32, 3, padding=1)
        self.fine_blocks = nn.ModuleList(FiLMResidualBlock(32, 32, 128) for _ in range(2))
        self.down_fine = nn.Conv2d(32, 56, 3, stride=2, padding=1)
        self.mid_block = FiLMResidualBlock(56, 56, 128)
        self.down_mid = nn.Conv2d(56, 112, 1)
        self.bottleneck = FiLMResidualBlock(112, 112, 128)
        self.up_mid = FiLMResidualBlock(168, 56, 128)
        self.up_projection = nn.Conv2d(56, 32, 1)
        self.up_fine = FiLMResidualBlock(64, 32, 128)
        self.output = nn.Sequential(
            nn.GroupNorm(8, 32), nn.SiLU(), nn.Conv2d(32, 8, 1, bias=False),
            nn.SiLU(), nn.Conv2d(8, 1, 1),
        )

    @staticmethod
    def _resize(field: Tensor, size: Tuple[int, int]) -> Tensor:
        return F.interpolate(field, size=size, mode="bilinear", align_corners=False)

    @staticmethod
    def _coordinates(field: Tensor, size: Tuple[int, int]) -> Tensor:
        height, width = size
        x = (torch.arange(width, device=field.device, dtype=field.dtype) + 0.5) * (2 / width) - 1
        y = (torch.arange(height, device=field.device, dtype=field.dtype) + 0.5) * (2 / height) - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((xx, yy), dim=0).unsqueeze(0)

    def forward(
        self, coarse: Tensor, condition: Tensor, backprojection: Optional[Tensor] = None, *,
        output_size: Tuple[int, int] = (64, 64), coordinates: Optional[Tensor] = None,
    ) -> Tensor:
        """Decode normalized temperatures; coordinate channels are ordered x, y."""
        if coarse.ndim != 4 or coarse.shape[1] != 1:
            raise ValueError("coarse must have shape (batch, 1, height, width)")
        batch = coarse.shape[0]
        if condition.shape != (batch, 128):
            raise ValueError("condition must have shape (batch, 128)")
        if len(output_size) != 2 or min(output_size) < 4:
            raise ValueError("output_size must contain a height and width of at least 4")
        if backprojection is not None and backprojection.shape != coarse.shape:
            raise ValueError("backprojection must have the shape of the coarse field")
        if coordinates is None:
            coordinates = self._coordinates(coarse, output_size)
        if coordinates.shape not in ((1, 2, *output_size), (batch, 2, *output_size)):
            raise ValueError("coordinates must have shape (1 or batch, 2, output height, output width)")

        base = self._resize(coarse, output_size)
        spatial = torch.zeros_like(base) if backprojection is None else self._resize(backprojection, output_size)
        coordinates = coordinates.expand(batch, -1, -1, -1)
        fine = self.stem(torch.cat((base, coordinates, spatial), dim=1))
        for block in self.fine_blocks:
            fine = block(fine, condition)
        mid = self.mid_block(self.down_fine(fine), condition)
        bottom = self.down_mid(F.avg_pool2d(mid, 2, ceil_mode=True))
        bottom = self.bottleneck(bottom, condition)
        decoded = self.up_mid(torch.cat((self._resize(bottom, mid.shape[-2:]), mid), dim=1), condition)
        decoded = self._resize(self.up_projection(decoded), output_size)
        decoded = self.up_fine(torch.cat((decoded, fine), dim=1), condition)
        return base + self.output(decoded)
