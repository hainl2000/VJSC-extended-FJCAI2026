"""Heterogeneous-graph autoencoder.

Encoder::

    H   = (I + L) X,  with L = D^{-1/2} A D^{-1/2}
    Z   = ReLU(H W_enc + b_enc)

Decoder::

    H'  = ReLU(Z W1 + b1)
    A^  = H' W2 + b2
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalized_laplacian(adj: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Symmetrically normalised Laplacian ``D^{-1/2} A D^{-1/2}``."""
    deg = adj.sum(dim=1).clamp(min=eps)
    inv_sqrt = torch.diag(deg.pow(-0.5))
    return inv_sqrt @ adj @ inv_sqrt


class HeteroAutoEncoder(nn.Module):
    def __init__(self, n_total: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Linear(n_total, latent_dim, bias=True)
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        self.decoder1 = nn.Linear(latent_dim, hidden_dim, bias=True)
        self.decoder2 = nn.Linear(hidden_dim, n_total, bias=True)
        for m in (self.decoder1, self.decoder2):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, adj: torch.Tensor) -> torch.Tensor:
        n = adj.size(0)
        eye = torch.eye(n, device=adj.device, dtype=adj.dtype)
        lap = normalized_laplacian(adj)
        x_struct = (eye + lap) @ eye
        return F.relu(self.encoder(x_struct))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.decoder1(z))
        return self.decoder2(h)

    def forward(self, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(adj)
        a_hat = self.decode(z)
        return z, a_hat
