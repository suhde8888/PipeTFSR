# PipeTFSR neural networks

This PyTorch reference implementation is reconstructed from the architecture
described in the PipeTFSR manuscript. It provides the Ray Encoder, Field
Diffusion, and Detail Decoder. The original training configuration, checkpoints,
and reported results remain unverified against this implementation.

## Run a forward pass

Install the dependency with `python -m pip install -r requirements.txt` and
run the example from the repository root. The example uses PyTorch 2.8 and
randomly initialized weights.

```python
import torch

from pipetfsr import DetailDecoder, FieldDiffusion, RayEncoder

encoder = RayEncoder().eval()
diffusion = FieldDiffusion().eval()
decoder = DetailDecoder().eval()

tx_angles = torch.deg2rad(torch.tensor([120.0, 160.0, 200.0, 240.0]))
rx_angles = torch.deg2rad(torch.tensor([-25.0, 25.0]))
tx = 0.5 * torch.stack((tx_angles.cos(), tx_angles.sin()), dim=-1)
rx = 0.5 * torch.stack((rx_angles.cos(), rx_angles.sin()), dim=-1)
tx = tx.repeat_interleave(2, dim=0).unsqueeze(0)
rx = rx.repeat(4, 1).unsqueeze(0)
tof_s = torch.full((1, 8), 5.5e-4)
valid = torch.ones((1, 8), dtype=torch.bool)

with torch.inference_mode():
    ray_features, condition = encoder(tof_s, tx, rx, valid)
    coarse = diffusion.sample(condition, generator=torch.Generator().manual_seed(7))
    fine = decoder(coarse, condition)

print(ray_features.shape, coarse.shape, fine.shape)
# torch.Size([1, 8, 128]) torch.Size([1, 1, 16, 16]) torch.Size([1, 1, 64, 64])
```

- **Ray Encoder.** Pass ToFs in seconds, endpoint coordinates in metres, and a
  Boolean validity mask. The encoder divides ToF by `1e-3` and ray length by
  the pipe diameter. `radius_m` defaults to 0.5 m. Following Figure 1, a
  `1 → 128 → 128` ToF MLP and a `7 → 128 → 128` geometry MLP each use GELU
  between their linear layers. The encoder adds their outputs for each ray,
  prepends a learned CLS token, and applies four masked Transformer layers
  with eight attention heads and a feed-forward width of 256. The final CLS
  representation is the 128-dimensional condition. Invalid rays produce zero
  features, and an example with no valid rays also produces a zero condition.
  This encoder uses a different checkpoint format from the earlier
  linear-projection and mean-pooling encoder.
- **Field Diffusion.** `forward(x_t, t, condition, backprojection)` predicts
  noise for fields shaped `[B, 1, Hc, Wc]`, with one zero-based integer
  timestep per batch entry. `q_sample(x_0, t, noise)` applies the forward
  process. `sample` defaults to 50-step DDIM with `eta=0` and guidance scale
  1. Pass `sampler="ddpm"` for all 1,000 steps. To draw multiple members,
  call `sample` repeatedly with different initial noise. Training-mode
  condition dropout defaults to 0.1.
- **Detail Decoder.** Outputs a single normalized field per coarse input.
  Its default grid is 64 × 64. It supplies normalized pixel-center coordinates
  in x/y order, or takes a caller-supplied grid of shape `[1 or B, 2, Hf, Wf]`.
- **Shared inputs.** Pass a standardized coarse backprojection shaped like
  the coarse field to both field networks when available. Omit it to use a
  zero spatial condition. Fields use `(T_kelvin - 450) / 25`, so
  `25 * fine + 450` converts the decoder output to kelvin.
