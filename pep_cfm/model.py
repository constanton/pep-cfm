"""Orthogonal source lift and HLA-conditioned residual velocity model."""

import math

import torch
from torch import Tensor, nn

LATENT_DIM = 32
PEPTIDE_LEN = 9
NUM_CLASSES = 20
STATE_DIM = PEPTIDE_LEN * NUM_CLASSES
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


class SinusoidalTimeEmbedding(nn.Module):
    """Represent scalar time with sinusoidal frequencies followed by an MLP."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        if hidden_dim < 4 or hidden_dim % 2:
            raise ValueError("hidden_dim must be even and at least 4")
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        half = self.hidden_dim // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / (half - 1)
        )
        angles = t[:, None] * frequencies[None, :]
        return self.mlp(torch.cat((angles.sin(), angles.cos()), dim=-1))


class FixedOrthogonalProjection(nn.Linear):
    """Lift row vectors with a frozen matrix whose columns are orthonormal."""

    def __init__(self, proj_seed: int = 0):
        with torch.random.fork_rng(devices=[]):
            super().__init__(LATENT_DIM, STATE_DIM, bias=False, device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(proj_seed)
        nn.init.orthogonal_(self.weight, generator=generator)
        self.requires_grad_(False)


class ResidualBlock(nn.Module):
    """Pre-normalized MLP block with a skip connection."""

    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class HLAEncoder(nn.Module):
    """Embed a padded HLA pseudo-sequence and reduce it to one feature vector."""

    def __init__(self, alphabet_size: int, width: int):
        super().__init__()
        self.embedding = nn.Embedding(alphabet_size, 32)
        self.features = nn.Sequential(
            nn.Conv1d(32, width // 8, 3, 2),
            nn.SiLU(),
            nn.Conv1d(width // 8, width // 4, 3, 2),
            nn.SiLU(),
            nn.Conv1d(width // 4, width // 2, 3, 2),
            nn.SiLU(),
            nn.Conv1d(width // 2, width, 3, 2),
        )

    def forward(self, h: Tensor) -> Tensor:
        embedded = self.embedding(h).transpose(1, 2)
        return self.features(embedded).mean(dim=-1)


class VelocityNetwork(nn.Module):
    """Predict peptide-space velocity from state, time, and HLA tokens."""

    def __init__(self, hla_alphabet_size: int):
        super().__init__()
        width, time_dim = 512, 128
        self.hla_encoder = HLAEncoder(hla_alphabet_size, width)
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.input = nn.Linear(STATE_DIM + width + time_dim, width)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(3)))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, STATE_DIM))

    def forward(self, x_t: Tensor, t: Tensor, h: Tensor) -> Tensor:
        condition = torch.cat(
            (x_t, self.time_emb(t.squeeze(-1)), self.hla_encoder(h)),
            dim=-1,
        )
        return self.output(self.blocks(self.input(condition)))


class ConditionalFlowGenerator(nn.Module):
    """Combine the fixed Gaussian lift and learned HLA-conditioned velocity."""

    def __init__(self, hla_len: int, hla_alphabet_size: int, proj_seed: int = 0):
        super().__init__()
        if hla_len < 31:
            raise ValueError("HLA pseudo-sequences must be padded to at least 31 tokens")
        self.proj = FixedOrthogonalProjection(proj_seed)
        self.v_net = VelocityNetwork(hla_alphabet_size)

    def source(self, z_std: Tensor, jitter_std: float) -> Tensor:
        """Lift standardized latents and optionally add isotropic source noise."""
        x_0 = self.proj(z_std)
        return x_0 + jitter_std * torch.randn_like(x_0) if jitter_std > 0 else x_0
