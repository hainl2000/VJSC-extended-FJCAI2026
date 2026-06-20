"""K-fold training loop for the dual-stream LDA model.

Usage:
    python -m src.train --config configs/default.yaml [--preset NAME]
"""

from __future__ import annotations

import argparse
import copy
import heapq
import time
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .data.load import load_dataset, describe
from .data.similarity import build_similarity_views
from .data.splits import make_kfold, FoldData, positive_index_set
from .data.sampling import make_negative_sampler, torch_pair_scorer
from .evaluate import compute_metrics, Metrics
from .inference import (
    XGBConfig,
    build_topology_cache,
    decoder_scores,
    xgboost_scores,
)
from .losses import (
    bce_pair_loss,
    bpr_loss,
    contrastive_stream_loss,
    margin_ranking_loss,
    mixed_recon_loss,
)
from .models.model import DualStreamLDA
from .utils import apply_preset, load_yaml, select_device, set_seed


def _to_tensor_views(views: List[np.ndarray], device: torch.device) -> List[torch.Tensor]:
    return [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]


def _get_decoder_logits(model, z_torch, lnc_idx, dis_idx, mode):
    if not ("+dec" in mode or "+dech" in mode):
        return None
    device = z_torch.device
    with torch.no_grad():
        li = torch.as_tensor(lnc_idx, dtype=torch.long, device=device)
        di = torch.as_tensor(dis_idx, dtype=torch.long, device=device)
        return model.score_pairs(z_torch, li, di).detach().cpu().numpy()


def _get_decoder_head_features(model, z_torch, lnc_idx, dis_idx, mode):
    if "+dech" not in mode:
        return None
    device = z_torch.device
    with torch.no_grad():
        li = torch.as_tensor(lnc_idx, dtype=torch.long, device=device)
        di = torch.as_tensor(dis_idx, dtype=torch.long, device=device)
        hf = model.head_features_pairs(z_torch, li, di)
        return hf.detach().cpu().numpy() if hf is not None else None


def _selection_score(metrics: Metrics, cfg: dict) -> float:
    m = cfg["training"].get("select_metric", "auc").lower()
    if m == "aupr":
        return metrics.aupr
    if m == "composite":
        alpha = float(cfg["training"].get("composite_alpha", 0.5))
        return alpha * metrics.auc + (1.0 - alpha) * metrics.aupr
    return metrics.auc


def _build_classifier_scores(model, z_torch, z_np, n_lnc, train_pos, train_neg,
                             test_lnc, test_dis, classifier, xgb_cfg,
                             topo=None, train_neg_xgb=None, fusion="none"):
    out: Dict[str, np.ndarray] = {}
    if classifier in ("decoder", "both"):
        out["decoder"] = decoder_scores(model, z_torch, test_lnc, test_dis)
    if classifier in ("xgboost", "both"):
        xgb_train_neg = train_neg_xgb if train_neg_xgb is not None else train_neg
        all_train = np.concatenate([train_pos, xgb_train_neg], axis=0)
        dl_train = _get_decoder_logits(model, z_torch, all_train[:, 0], all_train[:, 1], xgb_cfg.feature_mode)
        dl_test = _get_decoder_logits(model, z_torch, test_lnc, test_dis, xgb_cfg.feature_mode)
        dh_train = _get_decoder_head_features(model, z_torch, all_train[:, 0], all_train[:, 1], xgb_cfg.feature_mode)
        dh_test = _get_decoder_head_features(model, z_torch, test_lnc, test_dis, xgb_cfg.feature_mode)
        out["xgboost"] = xgboost_scores(
            z_np, n_lnc, train_pos, xgb_train_neg,
            test_lnc, test_dis, config=xgb_cfg, topo=topo,
            decoder_logits_train=dl_train, decoder_logits_test=dl_test,
            decoder_head_features_train=dh_train, decoder_head_features_test=dh_test,
        )
    if classifier == "both" and fusion in ("rank", "mean"):
        d = out["decoder"]
        x = out["xgboost"]
        if fusion == "rank":
            from scipy.stats import rankdata
            n = len(d)
            ens = (rankdata(d) + rankdata(x)) / (2.0 * max(n, 1))
        else:
            ens = 0.5 * d + 0.5 * x
        out["ensemble"] = ens.astype(np.float64)
    return out


def _build_xgb_config(cfg, fold_id: int, n_estimators: Optional[int] = None,
                      n_bags: Optional[int] = None) -> XGBConfig:
    return XGBConfig(
        n_estimators=n_estimators if n_estimators is not None else cfg["inference"]["xgb_n_estimators"],
        max_depth=cfg["inference"]["xgb_max_depth"],
        learning_rate=cfg["inference"]["xgb_learning_rate"],
        feature_mode=cfg["inference"]["pair_features"],
        subsample=cfg["inference"].get("xgb_subsample", 1.0),
        colsample_bytree=cfg["inference"].get("xgb_colsample_bytree", 1.0),
        min_child_weight=cfg["inference"].get("xgb_min_child_weight", 1),
        reg_lambda=cfg["inference"].get("xgb_reg_lambda", 1.0),
        seed=cfg["cv"]["seed"] + fold_id,
        n_bags=n_bags if n_bags is not None else int(cfg["inference"].get("xgb_n_bags", 1)),
    )


def _train_one_fold(cfg, data, fold: FoldData, device) -> Tuple[Dict[str, Metrics], Dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(cfg["cv"]["seed"] + fold.fold_id)
    set_seed(cfg["cv"]["seed"] + fold.fold_id)

    train_pos = fold.train_pos.astype(np.int64)
    n_train_pos = len(train_pos)
    epochs = cfg["training"]["epochs"]
    warmup = cfg["training"]["warmup_epochs"]
    patience = cfg["training"]["early_stop_patience"]

    val_fraction = float(cfg["training"].get("val_fraction", 0.1))
    val_size = max(1, int(round(n_train_pos * val_fraction)))
    val_perm = rng.permutation(n_train_pos)
    val_pos = train_pos[val_perm[:val_size]]
    train_pos = train_pos[val_perm[val_size:]]

    train_adj = fold.masked_lnc_di.copy()
    train_adj[val_pos[:, 0], val_pos[:, 1]] = 0.0

    pre_dsm = data.extra.get("dis_semantic")
    views = build_similarity_views(
        train_adj, data.lnc_mi, data.mi_di, precomputed_dsm=pre_dsm
    )
    views_lnc = _to_tensor_views(views["lnc"], device)
    views_dis = _to_tensor_views(views["dis"], device)
    views_mi = _to_tensor_views(views["mi"], device)

    ld = torch.as_tensor(train_adj, dtype=torch.float32, device=device)
    lm = torch.as_tensor(data.lnc_mi, dtype=torch.float32, device=device)
    md = torch.as_tensor(data.mi_di, dtype=torch.float32, device=device)

    model = DualStreamLDA(
        n_lnc=data.n_lnc, n_dis=data.n_dis, n_mi=data.n_mi,
        feat_dim=cfg["model"]["feat_dim"],
        latent_dim=cfg["model"]["latent_dim"],
        gnn_layers=cfg["model"]["gnn_layers"],
        dropout=cfg["model"]["dropout"],
        fusion_view=cfg["model"]["fusion_view"],
        fusion_stream=cfg["model"]["fusion_stream"],
        decoder=cfg["model"]["decoder"],
        decoder_n_heads=int(cfg["model"].get("decoder_n_heads", 4)),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    forbidden = positive_index_set(fold.test_pos, data.n_dis) if cfg["sampling"].get("exclude_test_pos", True) else set()
    forbidden.update(positive_index_set(fold.test_neg, data.n_dis))
    forbidden.update(positive_index_set(val_pos, data.n_dis))
    sampler = make_negative_sampler(
        cfg["sampling"]["neg_strategy"], rng, train_adj,
        pool_multiplier=max(2, cfg["sampling"]["hard_top_k"] // max(1, cfg["cv"]["pos_neg_ratio"])),
        forbidden=forbidden,
    )

    val_neg = sampler(val_size)
    forbidden.update(positive_index_set(val_neg, data.n_dis))
    val_lnc = np.concatenate([val_pos[:, 0], val_neg[:, 0]])
    val_dis = np.concatenate([val_pos[:, 1], val_neg[:, 1]])
    val_y = np.concatenate([np.ones(len(val_pos)), np.zeros(len(val_neg))])

    topo_cache = build_topology_cache(train_adj, data.lnc_mi, data.mi_di)

    early_stop_by = cfg["training"].get("early_stop_by", "decoder")
    xgb_val_freq = int(cfg["training"].get("xgb_val_freq", 10))

    val_xgb_cfg = _build_xgb_config(
        cfg, fold.fold_id,
        n_estimators=int(cfg["training"].get("xgb_probe_estimators", 50)),
        n_bags=int(cfg["training"].get("xgb_probe_bags", 1)),
    )
    val_train_neg = sampler(len(train_pos))

    top_k = max(1, int(cfg["training"].get("ckpt_top_k", 1)))
    ckpt_heap: List[Tuple[float, int, dict]] = []
    best_val = -1.0
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        out = model(views_lnc, views_dis, views_mi, ld, lm, md)

        l_contrast = (
            contrastive_stream_loss(
                out.h_gcn, out.h_lnc, out.h_dis, out.h_mi,
                tau=cfg["contrastive"]["tau"],
                alpha=cfg["contrastive"]["alpha"],
                beta=cfg["contrastive"]["beta"],
                margin=cfg["contrastive"]["margin"],
            )
            + contrastive_stream_loss(
                out.h_sage, out.h_lnc, out.h_dis, out.h_mi,
                tau=cfg["contrastive"]["tau"],
                alpha=cfg["contrastive"]["alpha"],
                beta=cfg["contrastive"]["beta"],
                margin=cfg["contrastive"]["margin"],
            )
        )

        l_recon = mixed_recon_loss(
            out.a_hat, out.a_target,
            n_lnc=data.n_lnc, n_dis=data.n_dis, n_mi=data.n_mi,
            binary_loss=cfg["losses"]["loss_binary"],
            focal_gamma=cfg["losses"]["focal_gamma"],
            pos_weight=cfg["losses"]["bce_pos_weight"],
            use_mixed=cfg["losses"].get("use_mixed_recon", True),
        )

        if cfg["losses"]["lambda_sup"] > 0:
            n_neg = max(1, cfg["cv"]["pos_neg_ratio"]) * len(train_pos)
            if epoch < warmup or cfg["sampling"]["neg_strategy"] == "random":
                neg_pairs = sampler(n_neg)
            else:
                scorer = torch_pair_scorer(model, out.z.detach(), data.n_lnc)
                neg_pairs = sampler(n_neg, scorer=scorer)
            pos_lnc = torch.as_tensor(train_pos[:, 0], dtype=torch.long, device=device)
            pos_dis = torch.as_tensor(train_pos[:, 1], dtype=torch.long, device=device)
            neg_lnc = torch.as_tensor(neg_pairs[:, 0], dtype=torch.long, device=device)
            neg_dis = torch.as_tensor(neg_pairs[:, 1], dtype=torch.long, device=device)
            pos_logits = model.score_pairs(out.z, pos_lnc, pos_dis)
            neg_logits = model.score_pairs(out.z, neg_lnc, neg_dis)
            l_sup = bce_pair_loss(pos_logits, neg_logits)
            lambda_bpr = float(cfg["losses"].get("lambda_bpr", 0.0))
            lambda_margin = float(cfg["losses"].get("lambda_margin", 0.0))
            if lambda_bpr > 0.0:
                l_sup = l_sup + lambda_bpr * bpr_loss(pos_logits, neg_logits)
            if lambda_margin > 0.0:
                margin = float(cfg["losses"].get("margin", 0.5))
                l_sup = l_sup + lambda_margin * margin_ranking_loss(
                    pos_logits, neg_logits, margin=margin
                )
        else:
            l_sup = torch.zeros((), device=device)

        loss = (
            cfg["losses"]["lambda_recon"] * l_recon
            + cfg["losses"]["lambda_contrast"] * l_contrast
            + cfg["losses"]["lambda_sup"] * l_sup
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            v_out = model(views_lnc, views_dis, views_mi, ld, lm, md)
            v_z_np = v_out.z.detach().cpu().numpy()

        if early_stop_by == "xgboost" and epoch % xgb_val_freq == 0:
            feat_mode = cfg["inference"]["pair_features"]
            probe_train_pairs = np.concatenate([train_pos, val_train_neg], axis=0)
            dl_probe_train = _get_decoder_logits(
                model, v_out.z, probe_train_pairs[:, 0], probe_train_pairs[:, 1], feat_mode
            )
            dl_probe_val = _get_decoder_logits(model, v_out.z, val_lnc, val_dis, feat_mode)
            dh_probe_train = _get_decoder_head_features(
                model, v_out.z, probe_train_pairs[:, 0], probe_train_pairs[:, 1], feat_mode
            )
            dh_probe_val = _get_decoder_head_features(model, v_out.z, val_lnc, val_dis, feat_mode)
            v_scores = xgboost_scores(
                v_z_np, data.n_lnc,
                train_pos, val_train_neg,
                val_lnc, val_dis,
                config=val_xgb_cfg,
                topo=topo_cache,
                decoder_logits_train=dl_probe_train,
                decoder_logits_test=dl_probe_val,
                decoder_head_features_train=dh_probe_train,
                decoder_head_features_test=dh_probe_val,
            )
        else:
            v_scores = decoder_scores(model, v_out.z, val_lnc, val_dis)

        v_metrics = compute_metrics(val_y, v_scores)
        v_sel_score = _selection_score(v_metrics, cfg)

        if cfg["logging"]["verbose"] and (epoch % 10 == 0 or epoch == epochs - 1):
            mode_tag = "xgb" if (early_stop_by == "xgboost" and epoch % xgb_val_freq == 0) else "dec"
            sel_metric_name = cfg["training"].get("select_metric", "auc").lower()
            print(
                f"  fold {fold.fold_id} epoch {epoch:03d} | "
                f"loss={loss.item():.4f} l_rec={l_recon.item():.4f} "
                f"l_con={l_contrast.item():.4f} l_sup={l_sup.item():.4f} | "
                f"val_{sel_metric_name}[{mode_tag}]={v_sel_score:.4f}"
            )

        if early_stop_by == "xgboost" and epoch % xgb_val_freq != 0:
            continue

        if v_sel_score > best_val:
            best_val = v_sel_score
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if cfg["logging"]["verbose"]:
                    sel_metric_name = cfg["training"].get("select_metric", "auc").lower()
                    print(f"  fold {fold.fold_id}: early stop @ epoch {epoch} "
                          f"(best val_{sel_metric_name}={best_val:.4f}, by={early_stop_by})")
                break

        state_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if len(ckpt_heap) < top_k:
            heapq.heappush(ckpt_heap, (v_sel_score, epoch, state_snapshot))
        elif v_sel_score > ckpt_heap[0][0]:
            heapq.heapreplace(ckpt_heap, (v_sel_score, epoch, state_snapshot))

    test_lnc = np.concatenate([fold.test_pos[:, 0], fold.test_neg[:, 0]]).astype(np.int64)
    test_dis = np.concatenate([fold.test_pos[:, 1], fold.test_neg[:, 1]]).astype(np.int64)
    test_y = np.concatenate([np.ones(len(fold.test_pos)), np.zeros(len(fold.test_neg))])

    n_neg = max(1, cfg["cv"]["pos_neg_ratio"]) * len(train_pos)
    train_neg = sampler(n_neg)

    xgb_neg_ratio = max(1, int(cfg["inference"].get("xgb_neg_ratio", 1)))
    if xgb_neg_ratio > cfg["cv"]["pos_neg_ratio"]:
        train_neg_xgb = sampler(xgb_neg_ratio * len(train_pos))
    else:
        train_neg_xgb = train_neg

    xgb_cfg = _build_xgb_config(cfg, fold.fold_id)

    if not ckpt_heap:
        ckpt_heap = [(0.0, 0, {k: v.detach().clone() for k, v in model.state_dict().items()})]

    if top_k == 1 and early_stop_by != "xgboost":
        ckpt_heap.sort(key=lambda t: t[0], reverse=True)
        model.load_state_dict(ckpt_heap[0][2])
    else:
        # Re-rank top-K probe checkpoints with the full XGB head so the chosen
        # snapshot matches the final evaluation metric.
        best_full_auc = -1.0
        best_full_state: Optional[dict] = None
        rescore_feat_mode = cfg["inference"]["pair_features"]
        rescore_cfg = _build_xgb_config(cfg, fold.fold_id)
        for _probe_sc, _ep, state in ckpt_heap:
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                rs_out = model(views_lnc, views_dis, views_mi, ld, lm, md)
                z_rs = rs_out.z.detach().cpu().numpy()
            rs_train_pairs = np.concatenate([train_pos, val_train_neg], axis=0)
            dl_rs_train = _get_decoder_logits(
                model, rs_out.z, rs_train_pairs[:, 0], rs_train_pairs[:, 1], rescore_feat_mode
            )
            dl_rs_val = _get_decoder_logits(model, rs_out.z, val_lnc, val_dis, rescore_feat_mode)
            dh_rs_train = _get_decoder_head_features(
                model, rs_out.z, rs_train_pairs[:, 0], rs_train_pairs[:, 1], rescore_feat_mode
            )
            dh_rs_val = _get_decoder_head_features(model, rs_out.z, val_lnc, val_dis, rescore_feat_mode)
            sc = xgboost_scores(
                z_rs, data.n_lnc,
                train_pos, val_train_neg,
                val_lnc, val_dis,
                config=rescore_cfg,
                topo=topo_cache,
                decoder_logits_train=dl_rs_train,
                decoder_logits_test=dl_rs_val,
                decoder_head_features_train=dh_rs_train,
                decoder_head_features_test=dh_rs_val,
            )
            full_sc = _selection_score(compute_metrics(val_y, sc), cfg)
            if full_sc > best_full_auc:
                best_full_auc = full_sc
                best_full_state = state

        if best_full_state is not None:
            model.load_state_dict(best_full_state)
            if cfg["logging"]["verbose"]:
                sel_metric_name = cfg["training"].get("select_metric", "auc").lower()
                print(f"  fold {fold.fold_id}: top-{top_k} rescore -> best val_{sel_metric_name}={best_full_auc:.4f}")

    model.eval()
    with torch.no_grad():
        t_out = model(views_lnc, views_dis, views_mi, ld, lm, md)
    z_np = t_out.z.detach().cpu().numpy()

    classifier = cfg["inference"]["classifier"]
    fusion = cfg["inference"].get("fusion", "none")
    scores = _build_classifier_scores(
        model, t_out.z.detach(), z_np, data.n_lnc, train_pos, train_neg,
        test_lnc, test_dis, classifier, xgb_cfg, topo=topo_cache,
        train_neg_xgb=train_neg_xgb, fusion=fusion,
    )

    metrics: Dict[str, Metrics] = {}
    for name, sc in scores.items():
        m = compute_metrics(test_y, sc)
        if cfg["logging"]["verbose"]:
            print(f"  fold {fold.fold_id} [{name}] auc={m.auc:.4f} aupr={m.aupr:.4f} f1={m.f1:.4f}")
        metrics[name] = m
    return metrics, scores, test_y


def run(cfg) -> Dict[str, Dict[str, float]]:
    from scipy.stats import rankdata

    set_seed(cfg["cv"]["seed"])
    device = select_device(cfg["training"]["device"])
    if cfg["logging"]["verbose"]:
        print(f"[device] {device}")

    data = load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"])
    if cfg["logging"]["verbose"]:
        print(f"[data] {describe(data)}")

    folds = make_kfold(data.lnc_di, k=cfg["cv"]["k_folds"], seed=cfg["cv"]["seed"])

    n_seeds = int(cfg["cv"].get("multi_seed_n", 1))
    base_seed = cfg["cv"]["seed"]
    seeds = [base_seed + i * 1000 for i in range(n_seeds)]

    per_fold: Dict[str, List[Metrics]] = {}
    for fold in folds:
        if cfg["logging"]["verbose"]:
            print(f"--- fold {fold.fold_id} ---")
        t0 = time.time()

        if n_seeds <= 1:
            m, _, _ = _train_one_fold(cfg, data, fold, device)
            for name, val in m.items():
                per_fold.setdefault(name, []).append(val)
        else:
            seed_raw: Dict[str, List[np.ndarray]] = {}
            fold_test_y: Optional[np.ndarray] = None
            for s in seeds:
                cfg_s = copy.deepcopy(cfg)
                cfg_s["cv"]["seed"] = s
                if cfg["logging"]["verbose"]:
                    print(f"  [multi-seed] seed={s}")
                _, raw_s, ty = _train_one_fold(cfg_s, data, fold, device)
                fold_test_y = ty
                for name, sc in raw_s.items():
                    seed_raw.setdefault(name, []).append(sc)
            for name, sc_list in seed_raw.items():
                n_pairs = len(sc_list[0])
                avg_ranks = np.mean(
                    [rankdata(sc) / float(n_pairs) for sc in sc_list], axis=0
                )
                m_ens = compute_metrics(fold_test_y, avg_ranks)
                if cfg["logging"]["verbose"]:
                    print(
                        f"  fold {fold.fold_id} [{name}] ensemble({n_seeds} seeds) "
                        f"auc={m_ens.auc:.4f} aupr={m_ens.aupr:.4f}"
                    )
                per_fold.setdefault(name, []).append(m_ens)

        if cfg["logging"]["verbose"]:
            print(f"  fold {fold.fold_id} done in {time.time()-t0:.1f}s")

    summary: Dict[str, Dict[str, float]] = {}
    for name, vals in per_fold.items():
        arr = np.asarray([list(asdict(v).values()) for v in vals])
        keys = list(asdict(vals[0]).keys())
        summary[name] = {f"{k}_mean": float(arr[:, i].mean()) for i, k in enumerate(keys)}
        summary[name].update({f"{k}_std": float(arr[:, i].std()) for i, k in enumerate(keys)})

    if cfg["logging"]["verbose"]:
        print("\n=== Summary ===")
        for name, stats in summary.items():
            print(f"[{name}] AUC={stats['auc_mean']:.4f}+-{stats['auc_std']:.4f} "
                  f"AUPR={stats['aupr_mean']:.4f}+-{stats['aupr_std']:.4f} "
                  f"F1={stats['f1_mean']:.4f}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--preset", default=None,
                   help="Optional ablation preset from configs/ablation_presets.yaml")
    p.add_argument("--dataset", default=None, help="Override dataset.name")
    p.add_argument("--epochs", type=int, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    cfg = apply_preset(cfg, "configs/ablation_presets.yaml", args.preset or cfg.get("ablation", {}).get("preset"))
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    run(cfg)


if __name__ == "__main__":
    main()
