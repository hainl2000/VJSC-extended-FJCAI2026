"""Inference: latent embeddings -> pair predictions.

Two paths are supported:

* ``decoder``  - use the model's bilinear/MLP decoder logits directly.
* ``xgboost``  - train an XGBoost classifier on pair features built from the
                 latent matrix (optionally augmented with topology and
                 decoder-derived columns), then predict on the test pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

try:
    import xgboost as xgb  # type: ignore
except Exception:
    xgb = None

from .data.similarity import gip_kernel, jaccard_similarity


def build_topology_cache(
    masked_ld: np.ndarray,
    lnc_mi: np.ndarray,
    mi_di: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Pre-compute topology scores used as XGBoost side-features.

    Per-pair leave-one-out (LOO) corrections are applied later in
    :func:`_topo_columns` so train positives do not gain an inflated
    degree / common-neighbour signal that test positives do not have.

    Cached fields:
      * ``ld``      - the masked LD matrix [n_lnc, n_dis] (kept for LOO).
      * ``deg_l``   - lncRNA degree, shape [n_lnc].
      * ``deg_d``   - disease degree, shape [n_dis].
      * ``cn_lnc``  - lnc-side common-neighbour ``(LD @ LD.T - diag) @ LD``.
      * ``cn_dis``  - dis-side common-neighbour ``LD @ (LD.T @ LD - diag)``.
      * ``mi_path`` - lnc -> miRNA -> dis meta-path count ``lnc_mi @ mi_di``.
      * ``deg_lm``, ``deg_md`` - degrees in the LM / MD bipartite graphs.
      * ``mi_aa``, ``mi_ra`` - Adamic-Adar / Resource-Allocation through miRNA.
      * ``compat_*`` - neighbourhood compatibility built from fold-invariant
        (lm/md-derived) similarity matrices.
    """
    ld = np.asarray(masked_ld, dtype=np.float32)
    lm = np.asarray(lnc_mi, dtype=np.float32)
    md = np.asarray(mi_di, dtype=np.float32)

    deg_l = ld.sum(axis=1).astype(np.float32)
    deg_d = ld.sum(axis=0).astype(np.float32)

    ll = ld @ ld.T
    np.fill_diagonal(ll, 0.0)
    cn_lnc = (ll @ ld).astype(np.float32)

    dd = ld.T @ ld
    np.fill_diagonal(dd, 0.0)
    cn_dis = (ld @ dd).astype(np.float32)

    mi_path = (lm @ md).astype(np.float32)

    deg_lm = lm.sum(axis=1).astype(np.float32)
    deg_md = md.sum(axis=0).astype(np.float32)

    deg_mi = (lm.sum(axis=0) + md.sum(axis=1)).astype(np.float32)
    mi_aa = (lm * (1.0 / np.log1p(np.maximum(deg_mi, 1.0)))[None, :]).astype(np.float32) @ md
    mi_ra = (lm * (1.0 / np.maximum(deg_mi, 1.0))[None, :]).astype(np.float32) @ md

    # Similarity matrices for neighbourhood compatibility are derived from lm
    # and md profiles only, which are never masked across folds.
    n_lnc, n_dis = ld.shape

    sim_lnc_gip = gip_kernel(lm)
    sim_lnc_jac = jaccard_similarity(lm)
    sim_dis_gip = gip_kernel(md.T)
    sim_dis_jac = jaccard_similarity(md.T)

    denom_d = np.maximum(deg_d, 1.0)
    denom_l = np.maximum(deg_l, 1.0)
    compat_gip_lnc_mean = ((sim_lnc_gip @ ld) / denom_d).astype(np.float32)
    compat_jac_lnc_mean = ((sim_lnc_jac @ ld) / denom_d).astype(np.float32)
    compat_gip_dis_mean = ((ld @ sim_dis_gip) / denom_l[:, None]).astype(np.float32)
    compat_jac_dis_mean = ((ld @ sim_dis_jac) / denom_l[:, None]).astype(np.float32)

    compat_gip_lnc_max = np.zeros((n_lnc, n_dis), dtype=np.float32)
    compat_jac_lnc_max = np.zeros((n_lnc, n_dis), dtype=np.float32)
    compat_gip_dis_max = np.zeros((n_lnc, n_dis), dtype=np.float32)
    compat_jac_dis_max = np.zeros((n_lnc, n_dis), dtype=np.float32)
    for j in range(n_dis):
        nbrs = np.where(ld[:, j] > 0.5)[0]
        if len(nbrs):
            compat_gip_lnc_max[:, j] = sim_lnc_gip[:, nbrs].max(axis=1)
            compat_jac_lnc_max[:, j] = sim_lnc_jac[:, nbrs].max(axis=1)
    for i in range(n_lnc):
        nbrs = np.where(ld[i, :] > 0.5)[0]
        if len(nbrs):
            compat_gip_dis_max[i, :] = sim_dis_gip[nbrs, :].max(axis=0)
            compat_jac_dis_max[i, :] = sim_dis_jac[nbrs, :].max(axis=0)

    return {
        "ld": ld,
        "deg_l": deg_l,
        "deg_d": deg_d,
        "cn_lnc": cn_lnc,
        "cn_dis": cn_dis,
        "mi_path": mi_path,
        "deg_lm": deg_lm,
        "deg_md": deg_md,
        "mi_aa": mi_aa,
        "mi_ra": mi_ra,
        "compat_gip_lnc_mean": compat_gip_lnc_mean,
        "compat_jac_lnc_mean": compat_jac_lnc_mean,
        "compat_gip_dis_mean": compat_gip_dis_mean,
        "compat_jac_dis_mean": compat_jac_dis_mean,
        "compat_gip_lnc_max":  compat_gip_lnc_max,
        "compat_jac_lnc_max":  compat_jac_lnc_max,
        "compat_gip_dis_max":  compat_gip_dis_max,
        "compat_jac_dis_max":  compat_jac_dis_max,
    }


def _topo_columns(
    topo: Dict[str, np.ndarray], lnc_idx: np.ndarray, dis_idx: np.ndarray
) -> np.ndarray:
    """Stack per-pair leave-one-out topology features into ``[N, K]``.

    For each queried pair ``(i, j)`` the contribution of the edge ``LD[i, j]``
    itself is subtracted, so a train positive cannot benefit from its own
    presence in the masked LD.
    """
    is_train_pos = topo["ld"][lnc_idx, dis_idx]
    deg_l = topo["deg_l"][lnc_idx]
    deg_d = topo["deg_d"][dis_idx]

    deg_l_loo = (deg_l - is_train_pos).astype(np.float32)
    deg_d_loo = (deg_d - is_train_pos).astype(np.float32)
    cn_lnc_loo = (
        topo["cn_lnc"][lnc_idx, dis_idx]
        - is_train_pos * np.maximum(deg_d - 1.0, 0.0)
    ).astype(np.float32)
    cn_dis_loo = (
        topo["cn_dis"][lnc_idx, dis_idx]
        - is_train_pos * np.maximum(deg_l - 1.0, 0.0)
    ).astype(np.float32)
    mi_path = topo["mi_path"][lnc_idx, dis_idx].astype(np.float32)

    pa_loo = (deg_l_loo * deg_d_loo).astype(np.float32)
    log_deg_l_loo = np.log1p(np.maximum(deg_l_loo, 0.0)).astype(np.float32)
    log_deg_d_loo = np.log1p(np.maximum(deg_d_loo, 0.0)).astype(np.float32)

    log_mi_path = np.log1p(mi_path).astype(np.float32)
    cn_lnc_norm = (cn_lnc_loo / np.maximum(deg_d_loo + 1.0, 1.0)).astype(np.float32)
    cn_dis_norm = (cn_dis_loo / np.maximum(deg_l_loo + 1.0, 1.0)).astype(np.float32)
    mi_path_norm = (
        mi_path / np.sqrt(
            np.maximum(deg_l_loo + 1.0, 1.0) * np.maximum(deg_d_loo + 1.0, 1.0)
        )
    ).astype(np.float32)

    deg_lm = topo["deg_lm"][lnc_idx]
    deg_md = topo["deg_md"][dis_idx]
    mi_path_jac = (
        mi_path / np.maximum(deg_lm + deg_md - mi_path, 1.0)
    ).astype(np.float32)
    log_deg_lm = np.log1p(deg_lm).astype(np.float32)

    mi_aa_score = topo["mi_aa"][lnc_idx, dis_idx].astype(np.float32)
    mi_ra_score = topo["mi_ra"][lnc_idx, dis_idx].astype(np.float32)
    log_mi_aa = np.log1p(mi_aa_score).astype(np.float32)
    log_mi_ra = np.log1p(mi_ra_score).astype(np.float32)

    compat_gip_lnc_mean_loo = (
        topo["compat_gip_lnc_mean"][lnc_idx, dis_idx]
        * deg_d / np.maximum(deg_d_loo, 1.0)
    ).astype(np.float32)
    compat_jac_lnc_mean_loo = (
        topo["compat_jac_lnc_mean"][lnc_idx, dis_idx]
        * deg_d / np.maximum(deg_d_loo, 1.0)
    ).astype(np.float32)
    compat_gip_dis_mean_loo = (
        topo["compat_gip_dis_mean"][lnc_idx, dis_idx]
        * deg_l / np.maximum(deg_l_loo, 1.0)
    ).astype(np.float32)
    compat_jac_dis_mean_loo = (
        topo["compat_jac_dis_mean"][lnc_idx, dis_idx]
        * deg_l / np.maximum(deg_l_loo, 1.0)
    ).astype(np.float32)
    compat_gip_lnc_max = topo["compat_gip_lnc_max"][lnc_idx, dis_idx].astype(np.float32)
    compat_jac_lnc_max = topo["compat_jac_lnc_max"][lnc_idx, dis_idx].astype(np.float32)
    compat_gip_dis_max = topo["compat_gip_dis_max"][lnc_idx, dis_idx].astype(np.float32)
    compat_jac_dis_max = topo["compat_jac_dis_max"][lnc_idx, dis_idx].astype(np.float32)

    cols: List[np.ndarray] = [
        deg_l_loo, deg_d_loo, cn_lnc_loo, cn_dis_loo, mi_path,
        pa_loo, log_deg_l_loo, log_deg_d_loo,
        log_mi_path, cn_lnc_norm, cn_dis_norm, mi_path_norm,
        deg_lm, deg_md, mi_path_jac, log_deg_lm,
        mi_aa_score, mi_ra_score, log_mi_aa, log_mi_ra,
        compat_gip_lnc_mean_loo, compat_jac_lnc_mean_loo,
        compat_gip_dis_mean_loo, compat_jac_dis_mean_loo,
        compat_gip_lnc_max, compat_jac_lnc_max,
        compat_gip_dis_max, compat_jac_dis_max,
    ]
    return np.stack(cols, axis=-1)


def pair_features(
    z: np.ndarray,
    lnc_idx: np.ndarray,
    dis_idx: np.ndarray,
    n_lnc: int,
    mode: str = "plain+topo+dech",
    topo: Optional[Dict[str, np.ndarray]] = None,
    decoder_logits: Optional[np.ndarray] = None,
    decoder_head_features: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the per-pair feature matrix consumed by XGBoost.

    Supported ``mode`` values:

    * ``plain``           - ``[z_l, z_d]``
    * ``rich``            - ``[z_l, z_d, |z_l - z_d|, z_l * z_d]``
    * ``plain+topo``      - plain + topology side-features (requires ``topo``)
    * ``rich+topo``       - rich + topology side-features
    * ``plain+topo+dec``  - additionally append the scalar decoder logit
    * ``plain+topo+dech`` - additionally append decoder logit, K head logits,
                            and their mean / std / max
    """
    base_mode = mode.split("+", 1)[0]
    z_l = z[lnc_idx]
    z_d = z[dis_idx + n_lnc]
    if base_mode == "plain":
        feats = np.concatenate([z_l, z_d], axis=-1)
    elif base_mode == "rich":
        feats = np.concatenate([z_l, z_d, np.abs(z_l - z_d), z_l * z_d], axis=-1)
    else:
        raise ValueError(f"Unknown pair feature mode: {mode}")

    if "+topo" in mode:
        if topo is None:
            raise ValueError(f"Mode '{mode}' requires a topology cache")
        feats = np.concatenate([feats, _topo_columns(topo, lnc_idx, dis_idx)], axis=-1)

    if "+dech" in mode:
        if decoder_logits is None:
            raise ValueError(f"Mode '{mode}' requires decoder_logits")
        extra: List[np.ndarray] = [decoder_logits.reshape(-1, 1)]
        if decoder_head_features is not None:
            hf = np.asarray(decoder_head_features, dtype=np.float32)
            extra += [
                hf,
                hf.mean(axis=1, keepdims=True),
                hf.std(axis=1, keepdims=True),
                hf.max(axis=1, keepdims=True),
            ]
        feats = np.concatenate([feats] + extra, axis=-1)

    elif "+dec" in mode:
        if decoder_logits is None:
            raise ValueError(f"Mode '{mode}' requires decoder_logits")
        feats = np.concatenate([feats, decoder_logits.reshape(-1, 1)], axis=-1)

    return feats


def decoder_scores(model, z: torch.Tensor, lnc_idx: np.ndarray, dis_idx: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        li = torch.as_tensor(lnc_idx, dtype=torch.long, device=z.device)
        di = torch.as_tensor(dis_idx, dtype=torch.long, device=z.device)
        logits = model.score_pairs(z, li, di)
        prob = torch.sigmoid(logits)
        return prob.detach().cpu().numpy()


@dataclass
class XGBConfig:
    n_estimators: int = 200
    max_depth: int = 3
    learning_rate: float = 0.1
    feature_mode: str = "plain+topo+dech"
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    min_child_weight: int = 1
    reg_lambda: float = 1.0
    seed: int = 42
    n_bags: int = 1
    auto_scale_pos_weight: bool = True


def xgboost_scores(
    z: np.ndarray, n_lnc: int,
    train_pos: np.ndarray, train_neg: np.ndarray,
    test_lnc_idx: np.ndarray, test_dis_idx: np.ndarray,
    config: Optional[XGBConfig] = None,
    topo: Optional[Dict[str, np.ndarray]] = None,
    decoder_logits_train: Optional[np.ndarray] = None,
    decoder_logits_test: Optional[np.ndarray] = None,
    decoder_head_features_train: Optional[np.ndarray] = None,
    decoder_head_features_test: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Train an XGBoost classifier and return predicted probabilities on test pairs.

    With ``n_bags > 1`` predictions are averaged across bags whose tree
    geometry (depth and grow policy) is varied to diversify decision
    boundaries beyond seed-only randomness.
    """
    if xgb is None:
        raise RuntimeError("xgboost is not installed")
    cfg = config or XGBConfig()
    train_pairs = np.concatenate([train_pos, train_neg], axis=0)
    train_labels = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))])
    X_train = pair_features(z, train_pairs[:, 0], train_pairs[:, 1], n_lnc,
                            cfg.feature_mode, topo=topo,
                            decoder_logits=decoder_logits_train,
                            decoder_head_features=decoder_head_features_train)
    X_test = pair_features(z, test_lnc_idx, test_dis_idx, n_lnc,
                           cfg.feature_mode, topo=topo,
                           decoder_logits=decoder_logits_test,
                           decoder_head_features=decoder_head_features_test)

    n_pos = int(train_labels.sum())
    n_neg = int(len(train_labels) - n_pos)
    spw = float(n_neg) / float(max(1, n_pos)) if cfg.auto_scale_pos_weight else 1.0

    n_bags = max(1, int(cfg.n_bags))
    if n_bags == 1:
        clf = xgb.XGBClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            min_child_weight=cfg.min_child_weight,
            reg_lambda=cfg.reg_lambda,
            scale_pos_weight=spw,
            eval_metric="logloss",
            tree_method="hist",
            random_state=cfg.seed,
            n_jobs=4,
        )
        clf.fit(X_train, train_labels)
        return clf.predict_proba(X_test)[:, 1]

    bag_subsample = float(min(0.9, cfg.subsample))
    bag_colsample = float(min(0.9, cfg.colsample_bytree))
    bag_specs: List[Dict[str, object]] = [
        {"max_depth": max(1, cfg.max_depth - 1), "grow_policy": "depthwise"},
        {"max_depth": cfg.max_depth,             "grow_policy": "depthwise"},
        {"max_depth": cfg.max_depth,             "grow_policy": "depthwise"},
        {"max_depth": cfg.max_depth + 1,         "grow_policy": "depthwise"},
        {"max_depth": cfg.max_depth,             "grow_policy": "lossguide",
         "max_leaves": 64},
    ]
    bag_probs: List[np.ndarray] = []
    for b in range(n_bags):
        spec = dict(bag_specs[b % len(bag_specs)])
        clf = xgb.XGBClassifier(
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            subsample=bag_subsample,
            colsample_bytree=bag_colsample,
            min_child_weight=cfg.min_child_weight,
            reg_lambda=cfg.reg_lambda,
            scale_pos_weight=spw,
            eval_metric="logloss",
            tree_method="hist",
            random_state=cfg.seed + b * 17,
            n_jobs=4,
            **spec,
        )
        clf.fit(X_train, train_labels)
        bag_probs.append(clf.predict_proba(X_test)[:, 1])
    return np.mean(bag_probs, axis=0)
