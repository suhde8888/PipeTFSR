"""Conditional coarse-field noise prediction and diffusion sampling."""
import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._blocks import FiLMResidualBlock


class FieldDiffusion(nn.Module):
    """Predict the noise in a normalized single-channel temperature field."""

    def __init__(self, num_steps: int = 1000, condition_dropout: float = 0.1):
        super().__init__()
        if num_steps < 2 or not 0 <= condition_dropout <= 1:
            raise ValueError("num_steps must be at least 2 and condition_dropout must be in [0, 1]")
        self.num_steps = num_steps
        self.condition_dropout = condition_dropout
        self.register_buffer("frequencies", torch.exp(-math.log(1e4) * torch.arange(32) / 31))
        self.time_embedding = nn.Sequential(
            nn.Linear(64, 512), nn.SiLU(), nn.Linear(512, 256, bias=False),
        )
        self.ray_embedding = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        self.stem = nn.Conv2d(2, 64, 3, padding=1)
        self.blocks = nn.ModuleList(FiLMResidualBlock(64, 64, 256) for _ in range(4))
        self.output = nn.Sequential(nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 1, 3, padding=1))

        grid = torch.linspace(0, 1, num_steps + 1, dtype=torch.float64)
        cosine = torch.cos((grid + 0.008) / 1.008 * (math.pi / 2)).square()
        beta = (1 - cosine[1:] / cosine[:-1]).clamp(max=0.999)
        self.register_buffer("alpha_bar", (1 - beta).cumprod(dim=0).float())

    def _predict(self, field: Tensor, t: Tensor, condition: Tensor, spatial: Tensor) -> Tensor:
        angles = t[:, None] * self.frequencies[None, :]
        embedding = self.time_embedding(torch.cat((angles.sin(), angles.cos()), dim=1))
        embedding = embedding + self.ray_embedding(condition)
        feature = self.stem(torch.cat((field, spatial), dim=1))
        for block in self.blocks:
            feature = block(feature, embedding)
        return self.output(feature)

    @staticmethod
    def _spatial(field: Tensor, condition: Tensor, backprojection: Optional[Tensor]) -> Tensor:
        if field.ndim != 4 or field.shape[1] != 1:
            raise ValueError("the coarse field must have shape (batch, 1, height, width)")
        if condition.shape != (field.shape[0], 128):
            raise ValueError("condition must have shape (batch, 128)")
        if backprojection is not None and backprojection.shape != field.shape:
            raise ValueError("backprojection must have the shape of the coarse field")
        return torch.zeros_like(field) if backprojection is None else backprojection

    def forward(
        self, field: Tensor, t: Tensor, condition: Tensor,
        backprojection: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict noise; training-mode dropout jointly masks both conditions."""
        spatial = self._spatial(field, condition, backprojection)
        if t.shape != (field.shape[0],) or t.dtype != torch.long:
            raise ValueError("t must contain one integer timestep per batch entry")
        if self.training and self.condition_dropout:
            drop = torch.rand(field.shape[0], device=field.device) < self.condition_dropout
            condition = condition.masked_fill(drop[:, None], 0)
            spatial = spatial.masked_fill(drop[:, None, None, None], 0)
        return self._predict(field, t, condition, spatial)

    def q_sample(self, clean: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """Apply the cosine forward process to a clean field and supplied noise."""
        if clean.ndim != 4 or clean.shape[1] != 1 or noise.shape != clean.shape:
            raise ValueError("clean and noise must share shape (batch, 1, height, width)")
        if t.shape != (clean.shape[0],) or t.dtype != torch.long:
            raise ValueError("t must contain one integer timestep per batch entry")
        alpha = self.alpha_bar.index_select(0, t).to(clean.dtype).view(-1, 1, 1, 1)
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    @torch.no_grad()
    def sample(
        self, condition: Tensor, backprojection: Optional[Tensor] = None, *,
        coarse_size: Tuple[int, int] = (16, 16), sampler: str = "ddim",
        steps: Optional[int] = None, eta: float = 0.0, guidance_scale: float = 1.0,
        generator: Optional[torch.Generator] = None, initial_noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Generate one field per observation using DDIM or full-step DDPM."""
        if sampler == "ddim":
            steps = min(50, self.num_steps) if steps is None else steps
            if not 1 <= steps <= self.num_steps or not 0 <= eta <= 1:
                raise ValueError("DDIM steps must be within the schedule and eta must be in [0, 1]")
        elif sampler == "ddpm":
            if steps is not None and steps != self.num_steps:
                raise ValueError("DDPM uses every step in the diffusion schedule")
            steps, eta = self.num_steps, 1.0
        else:
            raise ValueError("sampler must be 'ddim' or 'ddpm'")

        if condition.ndim != 2 or condition.shape[1] != 128:
            raise ValueError("condition must have shape (batch, 128)")
        shape = (condition.shape[0], 1, *coarse_size)
        if initial_noise is not None and initial_noise.shape != shape:
            raise ValueError("initial_noise must match the batch and coarse grid")
        field = initial_noise
        if field is None:
            field = torch.randn(shape, device=condition.device, dtype=condition.dtype, generator=generator)
        spatial = self._spatial(field, condition, backprojection)
        timeline = torch.linspace(self.num_steps - 1, 0, steps).round().long().tolist()
        previous_steps = timeline[1:] + [-1]
        for step, previous in zip(timeline, previous_steps):
            t = torch.full((field.shape[0],), step, dtype=torch.long, device=field.device)
            prediction = self._predict(field, t, condition, spatial)
            if guidance_scale != 1:
                unconditioned = self._predict(field, t, torch.zeros_like(condition), torch.zeros_like(spatial))
                prediction = unconditioned + guidance_scale * (prediction - unconditioned)

            alpha = self.alpha_bar[step]
            clean = ((field - (1 - alpha).sqrt() * prediction) / alpha.sqrt()).clamp(-5, 5)
            if previous < 0:
                return clean

            previous_alpha = self.alpha_bar[previous]
            sigma = eta * ((1 - previous_alpha) / (1 - alpha) * (1 - alpha / previous_alpha)).sqrt()
            residual = (field - alpha.sqrt() * clean) / (1 - alpha).sqrt()
            direction = (1 - previous_alpha - sigma.square()).clamp_min(0).sqrt()
            field = previous_alpha.sqrt() * clean + direction * residual
            if eta:
                field = field + sigma * torch.randn(
                    shape, device=field.device, dtype=field.dtype, generator=generator,
                )
