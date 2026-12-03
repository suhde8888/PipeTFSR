"""Geometry-tagged, validity-aware encoding of sparse acoustic rays."""
from typing import Tuple

import torch
from torch import Tensor, nn


class RayEncoder(nn.Module):
    """Encode rays and read out the condition from a learned CLS token."""

    def __init__(self):
        super().__init__()
        self.tof_mlp = nn.Sequential(nn.Linear(1, 128), nn.GELU(), nn.Linear(128, 128))
        self.geometry_mlp = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, 128))
        self.cls_token = nn.Parameter(torch.empty(1, 1, 128))
        nn.init.normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=8, dim_feedforward=256, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=4, norm=nn.LayerNorm(128), enable_nested_tensor=False,
        )

    def forward(
        self, tof_s: Tensor, transmitter_xy: Tensor, receiver_xy: Tensor,
        valid: Tensor, *, radius_m: float = 0.5,
    ) -> Tuple[Tensor, Tensor]:
        """Encode ToFs in seconds, endpoints in metres, and a Boolean ray mask.

        Shapes are (batch, rays) and (batch, rays, 2) for timing and endpoints.
        Returns (batch, rays, 128) ray features and the (batch, 128) CLS condition.
        A batch entry with no valid rays yields zero features and condition.
        """
        if tof_s.ndim != 2 or tof_s.shape[1] == 0:
            raise ValueError("tof_s must have shape (batch, rays) with at least one ray slot")
        if transmitter_xy.shape != (*tof_s.shape, 2) or receiver_xy.shape != transmitter_xy.shape:
            raise ValueError("endpoint tensors must have shape (batch, rays, 2)")
        if valid.shape != tof_s.shape or valid.dtype != torch.bool:
            raise ValueError("valid must be a Boolean tensor with the shape of tof_s")
        if radius_m <= 0:
            raise ValueError("radius_m must be positive")

        mask = valid.unsqueeze(-1)
        tx = transmitter_xy.masked_fill(~mask, 0)
        rx = receiver_xy.masked_fill(~mask, 0)
        delta = rx - tx
        length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        direction = delta / length.clamp_min(torch.finfo(length.dtype).tiny)
        time = tof_s.masked_fill(~valid, 0).unsqueeze(-1) / 1e-3
        geometry = torch.cat((tx, rx, direction, length / (2 * radius_m)), dim=-1)
        dtype = torch.promote_types(time.dtype, geometry.dtype)
        ray_tokens = self.tof_mlp(time.to(dtype)) + self.geometry_mlp(geometry.to(dtype))

        cls = self.cls_token.to(ray_tokens.dtype).expand(tof_s.shape[0], -1, -1)
        tokens = torch.cat((cls, ray_tokens), dim=1)
        # CLS always participates in attention, even when every ray is invalid.
        padding_mask = torch.cat((torch.zeros_like(valid[:, :1]), ~valid), dim=1)
        encoded = self.transformer(tokens, src_key_padding_mask=padding_mask)
        rays = encoded[:, 1:].masked_fill(~mask, 0)
        observed = valid.any(dim=1, keepdim=True)
        condition = encoded[:, 0].masked_fill(~observed, 0)
        return rays, condition
