"""Graph encoders used by the dual-stream architecture.

* :class:`GCNStream` applies a multi-layer GCN on the symmetrically
  normalised adjacency ``A_hat = D^-1/2 (A + I) D^-1/2``.
* :class:`SAGEStream` applies a multi-layer GraphSAGE with mean
  aggregation, concatenation update, and L2 normalisation.

Both encoders accept the identity feature matrix ``X = I`` (one-hot per
node) and operate independently on each view, sharing weights across views.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric normalisation with self loops."""
    n = adj.size(0)
    a = adj + torch.eye(n, device=adj.device, dtype=adj.dtype)
    deg = a.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg.clamp(min=1e-12), -0.5)
    d_mat = torch.diag(deg_inv_sqrt)
    return d_mat @ a @ d_mat


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, adj_norm: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = adj_norm @ x
        h = self.linear(h)
        h = F.relu(h)
        return self.dropout(h)


class SAGELayer(nn.Module):
    """Mean-aggregation GraphSAGE layer with concat update + L2 norm."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.pool = nn.Linear(in_dim, in_dim, bias=True)
        self.update = nn.Linear(2 * in_dim, out_dim, bias=True)
        self.dropout = nn.Dropout(dropout)
        for m in (self.pool, self.update):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
        neigh = (adj @ x) / deg
        neigh = F.relu(self.pool(neigh))
        h = torch.cat([x, neigh], dim=-1)
        h = self.update(h)
        h = F.relu(h)
        h = F.normalize(h, p=2, dim=-1)
        return self.dropout(h)


class _MultiViewStream(nn.Module):
    """Stack ``num_layers`` of ``layer_cls`` shared across all input views."""

    layer_cls: type

    def __init__(self, n_nodes: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        dims = [n_nodes] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(
            [self.layer_cls(dims[i], dims[i + 1], dropout=dropout) for i in range(num_layers)]
        )

    def _forward_single(self, view_input: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(view_input, h)
        return h

    def forward(self, views: List[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        outs = [self._forward_single(self._prep(v), x) for v in views]
        return torch.stack(outs, dim=0)

    def _prep(self, view: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class GCNStream(_MultiViewStream):
    layer_cls = GCNLayer

    def _prep(self, view: torch.Tensor) -> torch.Tensor:
        return normalize_adj(view)


class SAGEStream(_MultiViewStream):
    layer_cls = SAGELayer

    def _prep(self, view: torch.Tensor) -> torch.Tensor:
        n = view.size(0)
        return view + torch.eye(n, device=view.device, dtype=view.dtype)
