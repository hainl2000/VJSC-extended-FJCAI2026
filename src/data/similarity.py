"""Multi-view similarity computation.

Three families of similarity matrices are computed per fold from the masked
LD matrix and the static LM / MD matrices:

* Disease semantic similarity (DSM) — Wang-style on the Disease Ontology DAG
  when a precomputed matrix is supplied (see ``scripts/compute_dsm.py``);
  otherwise approximated by Jaccard over disease-lncRNA and disease-miRNA
  association profiles.
* Functional similarity (LFM, MFM) — aggregates DSM along known associations.
* GIP kernel similarity (LGM, MGM, DGM) — Gaussian on interaction profiles.

All matrices are returned as ``np.float32`` with zero diagonals; the GNN
re-adds self loops internally.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def gip_kernel(profiles: np.ndarray) -> np.ndarray:
    """Gaussian Interaction Profile kernel with bandwidth normalised to one.

    ``profiles`` has shape ``[N, F]`` (one interaction-indicator row per
    entity). The kernel width is set so that the average squared distance
    equals one.
    """
    profiles = np.asarray(profiles, dtype=np.float32)
    n = profiles.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)

    norm_sq = (profiles ** 2).sum(axis=1)
    mean_norm = float(norm_sq.mean()) if norm_sq.mean() > 0 else 1.0
    gamma = 1.0 / mean_norm

    sq = norm_sq[:, None] + norm_sq[None, :] - 2.0 * profiles @ profiles.T
    sq = np.maximum(sq, 0.0)
    sim = np.exp(-gamma * sq).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def jaccard_similarity(profiles: np.ndarray) -> np.ndarray:
    """Pairwise Jaccard similarity over binary rows."""
    p = (profiles > 0).astype(np.float32)
    inter = p @ p.T
    row_sum = p.sum(axis=1)
    union = row_sum[:, None] + row_sum[None, :] - inter
    union = np.where(union > 0, union, 1.0)
    sim = (inter / union).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def disease_semantic_similarity(
    lnc_di: np.ndarray,
    mi_di: np.ndarray,
    precomputed: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Semantic similarity between diseases.

    Uses ``precomputed`` if available; otherwise returns the average of
    Jaccard similarities over disease-lncRNA and disease-miRNA association
    profiles.
    """
    if precomputed is not None:
        sim = np.asarray(precomputed, dtype=np.float32).copy()
        np.fill_diagonal(sim, 0.0)
        return sim
    j_lnc = jaccard_similarity(lnc_di.T)
    j_mi = jaccard_similarity(mi_di.T)
    return ((j_lnc + j_mi) * 0.5).astype(np.float32)


def functional_similarity(assoc: np.ndarray, dsm: np.ndarray) -> np.ndarray:
    """Wang functional similarity between lncRNAs (or miRNAs).

    ``assoc`` is the ``[N_entity, N_disease]`` binary association matrix.

    .. math::
        FS(i, j) =
          \\frac{\\sum_{d \\in D_i} \\max_{d' \\in D_j} DSM(d, d') +
                 \\sum_{d \\in D_j} \\max_{d' \\in D_i} DSM(d, d')}
                {|D_i| + |D_j|}
    """
    assoc = np.asarray(assoc, dtype=np.float32)
    dsm = np.asarray(dsm, dtype=np.float32).copy()
    np.fill_diagonal(dsm, 1.0)

    n_entity, n_dis = assoc.shape
    deg = assoc.sum(axis=1)

    # Per-entity max DSM over its disease set; entity-by-entity loop avoids a
    # ``[N_entity, N_disease, N_disease]`` intermediate that does not fit in
    # memory for the largest dataset.
    max_per_entity = np.zeros((n_entity, n_dis), dtype=np.float32)
    for i in range(n_entity):
        rows_idx = np.flatnonzero(assoc[i] > 0)
        if rows_idx.size == 0:
            continue
        max_per_entity[i] = dsm[rows_idx].max(axis=0)

    cross = max_per_entity @ assoc.T
    numerator = cross + cross.T
    denom = deg[:, None] + deg[None, :]
    denom = np.where(denom > 0, denom, 1.0)
    fs = (numerator / denom).astype(np.float32)
    np.fill_diagonal(fs, 0.0)
    return fs


def build_similarity_views(
    lnc_di: np.ndarray,
    lnc_mi: np.ndarray,
    mi_di: np.ndarray,
    precomputed_dsm: Optional[np.ndarray] = None,
) -> Dict[str, List[np.ndarray]]:
    """Compute the per-fold multi-view similarity matrices.

    Returns a dict keyed by entity type (``lnc``, ``dis``, ``mi``) whose
    values are lists of dense, self-loop-free similarity matrices.
    """
    gip_lnc = gip_kernel(np.concatenate([lnc_di, lnc_mi], axis=1))
    gip_mi = gip_kernel(np.concatenate([mi_di, lnc_mi.T], axis=1))
    gip_dis = gip_kernel(np.concatenate([lnc_di.T, mi_di.T], axis=1))

    dsm = disease_semantic_similarity(lnc_di, mi_di, precomputed=precomputed_dsm)

    lfm = functional_similarity(lnc_di, dsm)
    mfm = functional_similarity(mi_di, dsm)

    return {
        "lnc": [lfm, gip_lnc],
        "dis": [dsm, gip_dis],
        "mi": [mfm, gip_mi],
    }
