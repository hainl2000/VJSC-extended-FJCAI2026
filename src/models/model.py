"""End-to-end dual-stream model with a supervised LDA decoder.

Per training step::

    views_l, views_d, views_m
          |       |        |
    GCN stream / SAGE stream  ->  view fusion  ->  stream fusion
          |                              (per entity type)
    H_lnc, H_dis, H_mi  ->  reconstruct similarity blocks via inner product
          |
    A = [[Sim_lnc, LD,      LM    ],
         [LD^T,    Sim_dis, MD    ],
         [LM^T,    MD^T,    Sim_mi]]
          |
    HeteroAutoEncoder(A) -> latent Z (lncRNA rows, then disease, then miRNA)
          |
    LDA decoder(z_l, z_d) -> logit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .encoders import GCNStream, SAGEStream
from .fusion import make_view_fusion, make_stream_fusion
from .autoencoder import HeteroAutoEncoder
from .decoders import make_decoder


@dataclass
class ModelOutputs:
    h_lnc: torch.Tensor                     # [N_lnc, D] fused embedding
    h_dis: torch.Tensor                     # [N_dis, D]
    h_mi: torch.Tensor                      # [N_mi,  D]
    h_gcn: Dict[str, List[torch.Tensor]]    # per-entity, per-view GCN outputs
    h_sage: Dict[str, List[torch.Tensor]]   # per-entity, per-view SAGE outputs
    sim_lnc: torch.Tensor                   # sigmoid(H H^T) similarity blocks
    sim_dis: torch.Tensor
    sim_mi: torch.Tensor
    z: torch.Tensor                         # autoencoder latent [N_total, d_latent]
    a_hat: torch.Tensor                     # autoencoder reconstruction
    a_target: torch.Tensor                  # heterogeneous adjacency target


class DualStreamLDA(nn.Module):
    def __init__(
        self,
        n_lnc: int,
        n_dis: int,
        n_mi: int,
        feat_dim: int = 128,
        latent_dim: int = 32,
        gnn_layers: int = 2,
        dropout: float = 0.2,
        fusion_view: str = "mean",
        fusion_stream: str = "mean",
        decoder: str = "multihead",
        decoder_n_heads: int = 4,
    ):
        super().__init__()
        self.n_lnc, self.n_dis, self.n_mi = n_lnc, n_dis, n_mi
        self.n_total = n_lnc + n_dis + n_mi
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim

        self.gcn_lnc = GCNStream(n_lnc, feat_dim, gnn_layers, dropout)
        self.gcn_dis = GCNStream(n_dis, feat_dim, gnn_layers, dropout)
        self.gcn_mi = GCNStream(n_mi, feat_dim, gnn_layers, dropout)

        self.sage_lnc = SAGEStream(n_lnc, feat_dim, gnn_layers, dropout)
        self.sage_dis = SAGEStream(n_dis, feat_dim, gnn_layers, dropout)
        self.sage_mi = SAGEStream(n_mi, feat_dim, gnn_layers, dropout)

        self.view_fusion_gcn = nn.ModuleDict({
            "lnc": make_view_fusion(fusion_view, feat_dim),
            "dis": make_view_fusion(fusion_view, feat_dim),
            "mi": make_view_fusion(fusion_view, feat_dim),
        })
        self.view_fusion_sage = nn.ModuleDict({
            "lnc": make_view_fusion(fusion_view, feat_dim),
            "dis": make_view_fusion(fusion_view, feat_dim),
            "mi": make_view_fusion(fusion_view, feat_dim),
        })
        self.stream_fusion = nn.ModuleDict({
            "lnc": make_stream_fusion(fusion_stream, feat_dim),
            "dis": make_stream_fusion(fusion_stream, feat_dim),
            "mi": make_stream_fusion(fusion_stream, feat_dim),
        })

        self.autoencoder = HeteroAutoEncoder(self.n_total, feat_dim, latent_dim)
        self.decoder = make_decoder(decoder, latent_dim, n_heads=decoder_n_heads)

    def _encode_type(
        self,
        views: List[torch.Tensor],
        gcn_stream: GCNStream,
        sage_stream: SAGEStream,
        view_fuse_gcn: nn.Module,
        view_fuse_sage: nn.Module,
        stream_fuse: nn.Module,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = views[0].size(0)
        x = torch.eye(n, device=views[0].device, dtype=views[0].dtype)
        h_gcn_views = gcn_stream(views, x)
        h_sage_views = sage_stream(views, x)
        h_gcn = view_fuse_gcn(h_gcn_views)
        h_sage = view_fuse_sage(h_sage_views)
        h_final = stream_fuse(h_gcn, h_sage)
        return h_final, h_gcn_views, h_sage_views

    def forward(
        self,
        views_lnc: List[torch.Tensor],
        views_dis: List[torch.Tensor],
        views_mi: List[torch.Tensor],
        ld: torch.Tensor,
        lm: torch.Tensor,
        md: torch.Tensor,
    ) -> ModelOutputs:
        h_lnc, h_lnc_gcn_v, h_lnc_sage_v = self._encode_type(
            views_lnc, self.gcn_lnc, self.sage_lnc,
            self.view_fusion_gcn["lnc"], self.view_fusion_sage["lnc"], self.stream_fusion["lnc"],
        )
        h_dis, h_dis_gcn_v, h_dis_sage_v = self._encode_type(
            views_dis, self.gcn_dis, self.sage_dis,
            self.view_fusion_gcn["dis"], self.view_fusion_sage["dis"], self.stream_fusion["dis"],
        )
        h_mi, h_mi_gcn_v, h_mi_sage_v = self._encode_type(
            views_mi, self.gcn_mi, self.sage_mi,
            self.view_fusion_gcn["mi"], self.view_fusion_sage["mi"], self.stream_fusion["mi"],
        )

        sim_lnc = torch.sigmoid(h_lnc @ h_lnc.t())
        sim_dis = torch.sigmoid(h_dis @ h_dis.t())
        sim_mi = torch.sigmoid(h_mi @ h_mi.t())

        a_target = torch.zeros(self.n_total, self.n_total, device=ld.device, dtype=ld.dtype)
        nl, nd, nm = self.n_lnc, self.n_dis, self.n_mi
        a_target[:nl, :nl] = sim_lnc
        a_target[nl:nl+nd, nl:nl+nd] = sim_dis
        a_target[nl+nd:, nl+nd:] = sim_mi
        a_target[:nl, nl:nl+nd] = ld
        a_target[nl:nl+nd, :nl] = ld.t()
        a_target[:nl, nl+nd:] = lm
        a_target[nl+nd:, :nl] = lm.t()
        a_target[nl:nl+nd, nl+nd:] = md.t()
        a_target[nl+nd:, nl:nl+nd] = md

        z, a_hat = self.autoencoder(a_target)

        return ModelOutputs(
            h_lnc=h_lnc, h_dis=h_dis, h_mi=h_mi,
            h_gcn={"lnc": list(h_lnc_gcn_v), "dis": list(h_dis_gcn_v), "mi": list(h_mi_gcn_v)},
            h_sage={"lnc": list(h_lnc_sage_v), "dis": list(h_dis_sage_v), "mi": list(h_mi_sage_v)},
            sim_lnc=sim_lnc, sim_dis=sim_dis, sim_mi=sim_mi,
            z=z, a_hat=a_hat, a_target=a_target,
        )

    def lnc_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z[:self.n_lnc]

    def dis_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z[self.n_lnc:self.n_lnc + self.n_dis]

    def score_pairs(self, z: torch.Tensor, lnc_idx: torch.Tensor, dis_idx: torch.Tensor) -> torch.Tensor:
        z_l = z[lnc_idx]
        z_d = z[dis_idx + self.n_lnc]
        return self.decoder.score(z_l, z_d)

    def head_features_pairs(
        self, z: torch.Tensor, lnc_idx: torch.Tensor, dis_idx: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Return per-head logits ``[N, K]``, or ``None`` for single-head decoders."""
        z_l = z[lnc_idx]
        z_d = z[dis_idx + self.n_lnc]
        return self.decoder.head_features(z_l, z_d)
