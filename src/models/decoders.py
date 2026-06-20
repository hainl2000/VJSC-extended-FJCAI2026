"""LDA pair decoders.

Each decoder maps two latent vectors ``z_lnc, z_dis`` to a scalar logit.
``score`` returns the logit; ``probability`` returns its sigmoid.

``head_features(z_l, z_d)`` returns intermediate per-head logits used as
XGBoost features in the ``+dech`` mode; decoders without multiple heads
return ``None``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class BilinearLDADecoder(nn.Module):
    """``s = z_l^T W z_d``  (DistMult/RESCAL-style)."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(latent_dim) + 0.01 * torch.randn(latent_dim, latent_dim))

    def score(self, z_l: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
        return ((z_l @ self.weight) * z_d).sum(dim=-1)

    def head_features(self, z_l: torch.Tensor, z_d: torch.Tensor) -> Optional[torch.Tensor]:
        return None

    def probability(self, z_l: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.score(z_l, z_d))

    def forward(self, z_l, z_d):
        return self.score(z_l, z_d)


class MLPLDADecoder(nn.Module):
    """``s = MLP([z_l, z_d, |z_l - z_d|, z_l * z_d])``."""

    def __init__(self, latent_dim: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def score(self, z_l: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([z_l, z_d, (z_l - z_d).abs(), z_l * z_d], dim=-1)
        return self.net(feats).squeeze(-1)

    def head_features(self, z_l: torch.Tensor, z_d: torch.Tensor) -> Optional[torch.Tensor]:
        return None

    def probability(self, z_l: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.score(z_l, z_d))

    def forward(self, z_l, z_d):
        return self.score(z_l, z_d)


class MultiHeadBilinearDecoder(nn.Module):
    """K bilinear heads followed by an MLP combiner.

    Each of ``K`` learnable matrices produces a bilinear score
    ``z_l^T W_k z_d``. The K head logits are concatenated with the symmetric
    features ``[z_l, z_d, |z_l - z_d|, z_l * z_d]`` and passed through a
    small MLP that outputs the final scalar logit.
    """

    def __init__(self, latent_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        eye = torch.eye(latent_dim).unsqueeze(0).expand(n_heads, -1, -1).contiguous()
        self.heads = nn.Parameter(eye + 0.01 * torch.randn(n_heads, latent_dim, latent_dim))
        hidden = max(64, 2 * latent_dim)
        self.combine = nn.Sequential(
            nn.Linear(n_heads + 4 * latent_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        for m in self.combine:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def score(self, z_l: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
        head_scores = torch.einsum("nd,kde,ne->nk", z_l, self.heads, z_d)
        feats = torch.cat([head_scores, z_l, z_d, (z_l - z_d).abs(), z_l * z_d], dim=-1)
        return self.combine(feats).squeeze(-1)

    def head_features(self, z_l: torch.Tensor, z_d: torch.Tensor) -> Optional[torch.Tensor]:
        """Raw per-head bilinear logits ``[N, K]`` before the MLP combiner."""
        return torch.einsum("nd,kde,ne->nk", z_l, self.heads, z_d)

    def probability(self, z_l: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.score(z_l, z_d))

    def forward(self, z_l, z_d):
        return self.score(z_l, z_d)


def make_decoder(name: str, latent_dim: int, n_heads: int = 4) -> nn.Module:
    name = (name or "bilinear").lower()
    if name == "bilinear":
        return BilinearLDADecoder(latent_dim)
    if name == "mlp":
        return MLPLDADecoder(latent_dim)
    if name == "multihead":
        return MultiHeadBilinearDecoder(latent_dim, n_heads=n_heads)
    raise ValueError(f"Unknown decoder: {name}")
