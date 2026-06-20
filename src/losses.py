"""Loss functions used by the dual-stream model.

* :func:`view_alignment_loss` — InfoNCE between the same node's embeddings
  across multiple views.
* :func:`type_separation_loss` — hinge enforcing
  ``cos(same-type) > cos(diff-type) + margin`` on **fused** embeddings
  (original VJSC approach, per-type independent computation).
* :func:`type_separation_per_view` — same hinge on a **single view's**
  unified embedding matrix with K-node sampling (combined approach).
* :func:`type_separation_loss_per_view` — averages
  :func:`type_separation_per_view` over all views (combined approach).
* :func:`contrastive_stream_loss` — ``alpha * view + beta * type`` for one stream.
* :func:`mixed_recon_loss` — MSE on similarity blocks plus weighted BCE or
  focal loss on binary blocks (LD, LM, MD).
* :func:`bce_pair_loss`, :func:`bpr_loss`, :func:`margin_ranking_loss` —
  supervised pair losses on the LDA decoder.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Contrastive losses
# ---------------------------------------------------------------------------

def _info_nce(anchor: torch.Tensor, positive: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE between two L2-normalised matrices [N, D]."""
    a = F.normalize(anchor, p=2, dim=-1)
    b = F.normalize(positive, p=2, dim=-1)
    logits = (a @ b.t()) / tau
    target = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def view_alignment_loss(view_embs: Dict[str, List[torch.Tensor]], tau: float) -> torch.Tensor:
    """Average InfoNCE between every pair of views, averaged over entity types."""
    total = 0.0
    count = 0
    for _, mats in view_embs.items():
        if len(mats) < 2:
            continue
        for i in range(len(mats)):
            for j in range(i + 1, len(mats)):
                total = total + _info_nce(mats[i], mats[j], tau)
                count += 1
    if count == 0:
        return torch.zeros((), device=next(iter(view_embs.values()))[0].device)
    return total / count


def type_separation_loss(
    h_lnc: torch.Tensor, h_dis: torch.Tensor, h_mi: torch.Tensor,
    margin: float = 0.3,
    sample_size: int = 256,
) -> torch.Tensor:
    """Hinge enforcing ``cos(same-type) > cos(diff-type) + margin``.

    Operates on **fused** (post-stream-fusion) embeddings. Each entity type's
    intra-type mean is computed independently then averaged — cross-entity
    geometry is NOT captured in a single unified matrix. See
    :func:`type_separation_per_view` for the unified-matrix variant.

    Same- and different-type cosine means are estimated on a random subset
    of ``sample_size`` nodes per entity type for tractability.
    """
    device = h_lnc.device
    blocks = {"lnc": h_lnc, "dis": h_dis, "mi": h_mi}
    sampled = {}
    for k, h in blocks.items():
        n = h.size(0)
        if n > sample_size:
            idx = torch.randperm(n, device=device)[:sample_size]
            h = h[idx]
        sampled[k] = F.normalize(h, p=2, dim=-1)

    same_means = []
    for k, h in sampled.items():
        sim = h @ h.t()
        n = h.size(0)
        if n < 2:
            continue
        mask = ~torch.eye(n, dtype=torch.bool, device=device)
        same_means.append(sim[mask].mean())

    keys = list(sampled.keys())
    diff_means = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            sim = sampled[keys[i]] @ sampled[keys[j]].t()
            diff_means.append(sim.mean())

    if not same_means or not diff_means:
        return torch.zeros((), device=device)
    mu_same = torch.stack(same_means).mean()
    mu_diff = torch.stack(diff_means).mean()
    return F.relu(mu_diff - mu_same + margin)


def type_separation_per_view(
    h_dis: torch.Tensor,
    h_lnc: torch.Tensor,
    h_mi: torch.Tensor,
    margin: float = 0.3,
    sample_size: int = 256,
) -> torch.Tensor:
    """Hinge enforcing ``cos(same-type) > cos(diff-type) + margin`` for one view.

    **Combined approach** — merges the per-view unified-matrix design of the
    original FJCAI2026 codebase with the K-node sampling of the VJSC refactor:

    * All three entity types are concatenated into a single unified matrix
      ``U = [H_dis ; H_lnc ; H_mi]`` (shape ``[K_d+K_l+K_m, D]``) so that
      cross-entity cosine similarities are computed jointly, preserving the
      global geometry of the heterogeneous embedding space.
    * A random subset of at most ``sample_size`` nodes is drawn **per entity
      type** before concatenation, bounding memory at ``O((3K)^2)``
      regardless of dataset size.
    * No temperature scaling is applied — unlike the legacy code which divided
      by ``tau`` before computing the mean, introducing an unintended scale
      shift on ``mu_same`` and ``mu_diff``.

    Args:
        h_dis:       Disease embeddings for one view, shape ``[N_dis, D]``.
        h_lnc:       lncRNA  embeddings for one view, shape ``[N_lnc, D]``.
        h_mi:        miRNA   embeddings for one view, shape ``[N_mi,  D]``.
        margin:      Hinge margin ``gamma``.  Defaults to ``0.3``.
        sample_size: Max nodes sampled per entity type ``K``. Defaults to ``256``.

    Returns:
        Scalar hinge loss ``ReLU(mu_diff - mu_same + gamma)``.
    """
    device = h_dis.device

    def _sample_and_norm(h: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        if n > sample_size:
            idx = torch.randperm(n, device=device)[:sample_size]
            h = h[idx]
        return F.normalize(h, p=2, dim=-1)

    d = _sample_and_norm(h_dis)   # [K_d, D]
    l = _sample_and_norm(h_lnc)   # [K_l, D]
    m = _sample_and_norm(h_mi)    # [K_m, D]

    # Unified embedding matrix U = [d; l; m], shape [K_d+K_l+K_m, D]
    all_emb = torch.cat([d, l, m], dim=0)
    n_d, n_l, n_m = d.size(0), l.size(0), m.size(0)
    n_total = all_emb.size(0)

    # Pairwise cosine similarity — no temperature scaling
    sim = all_emb @ all_emb.t()   # [n_total, n_total]

    # Type-membership labels: 0=disease, 1=lncRNA, 2=miRNA
    type_ids = torch.cat([
        torch.zeros(n_d, dtype=torch.long, device=device),
        torch.ones(n_l,  dtype=torch.long, device=device),
        torch.full((n_m,), 2, dtype=torch.long, device=device),
    ])

    eye = torch.eye(n_total, dtype=torch.bool, device=device)
    same_mask = (type_ids.unsqueeze(0) == type_ids.unsqueeze(1)) & ~eye
    diff_mask = (type_ids.unsqueeze(0) != type_ids.unsqueeze(1)) & ~eye

    if same_mask.sum() == 0 or diff_mask.sum() == 0:
        return torch.zeros((), device=device)

    mu_same = sim[same_mask].mean()   # avg cosine for same-type pairs
    mu_diff = sim[diff_mask].mean()   # avg cosine for diff-type pairs
    return F.relu(mu_diff - mu_same + margin)


def type_separation_loss_per_view(
    view_embs: Dict[str, List[torch.Tensor]],
    margin: float = 0.3,
    sample_size: int = 256,
) -> torch.Tensor:
    """Per-view type separation averaged over all views.

    Applies :func:`type_separation_per_view` independently on each view's
    unified embedding matrix, then returns the mean loss across all views —
    mirroring the ``(1/|V|) sum_v L_type^(v)`` formulation in the paper.

    Args:
        view_embs: ``{"dis": [dis_v1, dis_v2, ...],
                       "lnc": [lnc_v1, lnc_v2, ...],
                       "mi":  [mi_v1,  mi_v2,  ...]}``
                   — same dict format used by :func:`view_alignment_loss`.
        margin:      Hinge margin ``gamma``.
        sample_size: Per-entity-type node budget ``K``.

    Returns:
        Scalar mean hinge loss across all views.
    """
    dis_views = view_embs.get("dis", [])
    lnc_views = view_embs.get("lnc", [])
    mi_views  = view_embs.get("mi",  [])

    n_views = min(len(dis_views), len(lnc_views), len(mi_views))
    if n_views == 0:
        for v in view_embs.values():
            if v:
                return torch.zeros((), device=v[0].device)
        return torch.zeros(())

    losses: List[torch.Tensor] = []
    for v in range(n_views):
        losses.append(
            type_separation_per_view(
                dis_views[v], lnc_views[v], mi_views[v],
                margin=margin, sample_size=sample_size,
            )
        )
    return torch.stack(losses).mean()


def contrastive_stream_loss(
    view_embs: Dict[str, List[torch.Tensor]],
    h_lnc: torch.Tensor, h_dis: torch.Tensor, h_mi: torch.Tensor,
    tau: float, alpha: float, beta: float, margin: float,
    use_per_view_type_sep: bool = True,
    sample_size: int = 256,
) -> torch.Tensor:
    """Combined contrastive loss for one encoder stream.

    Args:
        view_embs:             Per-entity, per-view embeddings dict.
        h_lnc, h_dis, h_mi:   Fused stream embeddings (used when
                               ``use_per_view_type_sep=False``).
        tau:                   InfoNCE temperature.
        alpha:                 Weight for view-alignment loss.
        beta:                  Weight for type-separation loss.
        margin:                Hinge margin ``gamma``.
        use_per_view_type_sep: If ``True``, use :func:`type_separation_loss_per_view`
                               (unified matrix, per-view). If ``False`` (default),
                               use :func:`type_separation_loss` (fused embeddings).
        sample_size:           Node budget ``K`` for both type-sep variants.
    """
    l_view = view_alignment_loss(view_embs, tau)
    if use_per_view_type_sep:
        l_type = type_separation_loss_per_view(
            view_embs, margin=margin, sample_size=sample_size,
        )
    else:
        l_type = type_separation_loss(
            h_lnc, h_dis, h_mi, margin=margin, sample_size=sample_size,
        )
    return alpha * l_view + beta * l_type


# ---------------------------------------------------------------------------
# Reconstruction (mixed)
# ---------------------------------------------------------------------------

def focal_bce(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0,
              pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Binary focal loss expressed in terms of BCEWithLogits."""
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=pos_weight, reduction="none"
    )
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, p, 1 - p).clamp(min=1e-6)
    focal_factor = (1.0 - pt).pow(gamma)
    return (focal_factor * bce).mean()


def _binary_loss(logits: torch.Tensor, target: torch.Tensor, kind: str,
                 focal_gamma: float, pos_weight: float | str) -> torch.Tensor:
    if kind == "mse":
        return F.mse_loss(torch.sigmoid(logits), target)
    if kind in ("bce_weighted", "bce", "focal"):
        if pos_weight == "auto":
            with torch.no_grad():
                pos = float(target.sum().item())
            neg = float(target.numel()) - pos
            w = max(1.0, neg / max(pos, 1.0))
        else:
            w = float(pos_weight)
        pw = torch.tensor(w, device=logits.device, dtype=logits.dtype)
        if kind == "focal":
            return focal_bce(logits, target, gamma=focal_gamma, pos_weight=pw)
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    raise ValueError(f"Unknown binary loss: {kind}")


def mixed_recon_loss(
    a_hat: torch.Tensor,
    a_target: torch.Tensor,
    n_lnc: int, n_dis: int, n_mi: int,
    binary_loss: str = "focal",
    focal_gamma: float = 2.0,
    pos_weight: float | str = "auto",
    use_mixed: bool = True,
) -> torch.Tensor:
    """MSE on the similarity diagonal blocks and BCE / focal on the binary
    off-diagonal blocks (LD, LM, MD). If use_mixed is False, computes pure MSE
    over the entire matrix."""
    if not use_mixed:
        return F.mse_loss(torch.sigmoid(a_hat), a_target)

    nl, nd, nm = n_lnc, n_dis, n_mi

    lnc_block_pred = torch.sigmoid(a_hat[:nl, :nl])
    dis_block_pred = torch.sigmoid(a_hat[nl:nl+nd, nl:nl+nd])
    mi_block_pred = torch.sigmoid(a_hat[nl+nd:, nl+nd:])

    l_sim = (
        F.mse_loss(lnc_block_pred, a_target[:nl, :nl])
        + F.mse_loss(dis_block_pred, a_target[nl:nl+nd, nl:nl+nd])
        + F.mse_loss(mi_block_pred, a_target[nl+nd:, nl+nd:])
    ) / 3.0

    ld_logits = a_hat[:nl, nl:nl+nd]
    lm_logits = a_hat[:nl, nl+nd:]
    md_logits = a_hat[nl+nd:, nl:nl+nd]

    ld_target = a_target[:nl, nl:nl+nd]
    lm_target = a_target[:nl, nl+nd:]
    md_target = a_target[nl+nd:, nl:nl+nd]

    l_bin = (
        _binary_loss(ld_logits, ld_target, binary_loss, focal_gamma, pos_weight)
        + _binary_loss(lm_logits, lm_target, binary_loss, focal_gamma, pos_weight)
        + _binary_loss(md_logits, md_target, binary_loss, focal_gamma, pos_weight)
    ) / 3.0

    return l_sim + l_bin


# ---------------------------------------------------------------------------
# Supervised LDA losses
# ---------------------------------------------------------------------------

def bce_pair_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
    pos_target = torch.ones_like(pos_logits)
    neg_target = torch.zeros_like(neg_logits)
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    target = torch.cat([pos_target, neg_target], dim=0)
    return F.binary_cross_entropy_with_logits(logits, target)


def bpr_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalised Ranking: -log sigmoid(pos - neg)."""
    n = min(pos_logits.size(0), neg_logits.size(0))
    diff = pos_logits[:n] - neg_logits[:n]
    return -F.logsigmoid(diff).mean()


def margin_ranking_loss(
    pos_logits: torch.Tensor, neg_logits: torch.Tensor, margin: float = 0.5
) -> torch.Tensor:
    """Hinge ranking loss ``mean(max(0, margin - (pos - neg)))``.

    Produces zero gradient once a pair is separated by at least ``margin``,
    so well-classified examples no longer affect the optimisation.
    """
    n = min(pos_logits.size(0), neg_logits.size(0))
    diff = pos_logits[:n] - neg_logits[:n]
    return F.relu(margin - diff).mean()
