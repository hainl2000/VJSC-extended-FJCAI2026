"""View-level and stream-level fusion modules."""

from __future__ import annotations

import torch
import torch.nn as nn


class MeanViewFusion(nn.Module):
    """Average node embeddings across views: ``H = mean_v H_v``."""

    def forward(self, view_stack: torch.Tensor) -> torch.Tensor:
        return view_stack.mean(dim=0)


class AttentionViewFusion(nn.Module):
    """Softmax attention over views, sharing one query vector across nodes."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(hidden_dim) * 0.01)

    def forward(self, view_stack: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum("vnh,h->vn", view_stack, self.q)
        weights = torch.softmax(scores, dim=0)
        return (weights.unsqueeze(-1) * view_stack).sum(dim=0)


class MeanStreamFusion(nn.Module):
    """Average GCN and GraphSAGE streams: ``H = (H_gcn + H_sage) / 2``."""

    def forward(self, h_gcn: torch.Tensor, h_sage: torch.Tensor) -> torch.Tensor:
        return 0.5 * (h_gcn + h_sage)


class GatedStreamFusion(nn.Module):
    """Per-node, per-channel sigmoid gate between the two streams."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, h_gcn: torch.Tensor, h_sage: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([h_gcn, h_sage], dim=-1)))
        return g * h_gcn + (1.0 - g) * h_sage


def make_view_fusion(name: str, hidden_dim: int) -> nn.Module:
    name = (name or "mean").lower()
    if name == "mean":
        return MeanViewFusion()
    if name == "attention":
        return AttentionViewFusion(hidden_dim)
    raise ValueError(f"Unknown view fusion: {name}")


def make_stream_fusion(name: str, hidden_dim: int) -> nn.Module:
    name = (name or "mean").lower()
    if name == "mean":
        return MeanStreamFusion()
    if name == "gated":
        return GatedStreamFusion(hidden_dim)
    raise ValueError(f"Unknown stream fusion: {name}")
