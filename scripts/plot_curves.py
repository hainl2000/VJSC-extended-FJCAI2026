"""Plot AUC / AUPR curves from saved predictions.

Loads per-fold ``fold_*_predictions.csv`` files (written by train.py) from
a prediction directory and draws per-fold ROC and Precision-Recall curves,
plus the mean curve.

Usage::

    python scripts/plot_curves.py \\
        --pred  runs/default \\
        --out   runs/default/curves.png \\
        [--clf  xgboost_ensemble]       # column to plot (default: auto-detect)
        [--title "My experiment"]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend, safe on headless servers
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_clf_col(columns: list[str]) -> str:
    """Pick the best classifier column from a CSV header (excluding y_true)."""
    for candidate in ("xgboost_ensemble", "xgboost", "ensemble", "decoder"):
        if candidate in columns:
            return candidate
    # Fall back to first non-y_true column
    for c in columns:
        if c != "y_true":
            return c
    raise ValueError(f"Cannot detect classifier column from: {columns}")


def load_predictions(pred_dir: str, clf_suffix: str | None = None):
    """Load per-fold (y_true, scores) pairs from fold_*_predictions.csv files.

    Parameters
    ----------
    pred_dir:   Directory containing fold_*_predictions.csv files.
    clf_suffix: Column name to use as scores (auto-detected if None).

    Returns
    -------
    list of (y_true, y_score) tuples, one per fold.
    clf_suffix : str — the column that was used.
    """
    csv_files = sorted(Path(pred_dir).glob("fold_*_predictions.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No fold_*_predictions.csv files found in: {pred_dir}"
        )

    folds = []
    detected_suffix = clf_suffix
    for csv_path in csv_files:
        data = np.genfromtxt(str(csv_path), delimiter=",", names=True)
        columns = list(data.dtype.names)

        if detected_suffix is None:
            detected_suffix = _detect_clf_col(columns)

        if detected_suffix not in columns:
            raise ValueError(
                f"Column '{detected_suffix}' not found in {csv_path.name}.\n"
                f"Available columns: {columns}"
            )

        y_true  = data["y_true"].astype(float)
        y_score = data[detected_suffix].astype(float)
        folds.append((y_true, y_score))

    return folds, detected_suffix



def mean_curve(curves: list[tuple]) -> tuple:
    """Interpolate and average a list of (x, y) curves onto a common x grid."""
    x_grid = np.linspace(0, 1, 500)
    ys = []
    for x, y in curves:
        ys.append(np.interp(x_grid, x, y))
    return x_grid, np.mean(ys, axis=0), np.std(ys, axis=0)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_curves(
    pred_dir: str,
    out_path: str,
    clf_suffix: str | None = None,
    title: str | None = None,
) -> None:
    folds, clf_used = load_predictions(pred_dir, clf_suffix)
    n_folds = len(folds)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#1a1d27")
        for spine in ax.spines.values():
            spine.set_edgecolor("#3a3d4d")
        ax.tick_params(colors="#c0c4d6")
        ax.xaxis.label.set_color("#c0c4d6")
        ax.yaxis.label.set_color("#c0c4d6")
        ax.title.set_color("#e8ecf5")

    palette = cm.get_cmap("plasma", n_folds)

    # ---- ROC curves --------------------------------------------------------
    ax_roc = axes[0]
    roc_curves = []
    roc_aucs = []
    for i, (y_true, y_score) in enumerate(folds):
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        roc_aucs.append(roc_auc)
        roc_curves.append((fpr, tpr))
        ax_roc.plot(fpr, tpr, color=palette(i), alpha=0.5, lw=1.2,
                    label=f"Fold {i}  (AUC={roc_auc:.4f})")

    fpr_m, tpr_m, tpr_sd = mean_curve(roc_curves)
    mean_auc = np.mean(roc_aucs)
    ax_roc.plot(fpr_m, tpr_m, color="#f5a623", lw=2.5,
                label=f"Mean  (AUC={mean_auc:.4f})")
    ax_roc.fill_between(fpr_m, tpr_m - tpr_sd, tpr_m + tpr_sd,
                        color="#f5a623", alpha=0.15)
    ax_roc.plot([0, 1], [0, 1], "--", color="#555870", lw=1)
    ax_roc.set_xlim([-0.01, 1.01])
    ax_roc.set_ylim([-0.01, 1.01])
    ax_roc.set_xlabel("False Positive Rate", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate", fontsize=11)
    ax_roc.set_title("ROC Curve", fontsize=13, fontweight="bold")
    ax_roc.legend(fontsize=8, framealpha=0.25,
                  labelcolor="#c0c4d6", facecolor="#1a1d27",
                  edgecolor="#3a3d4d")
    ax_roc.grid(True, color="#2a2d3a", linewidth=0.5)

    # ---- PR curves ---------------------------------------------------------
    ax_pr = axes[1]
    pr_curves = []
    pr_aucs = []
    for i, (y_true, y_score) in enumerate(folds):
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        # sklearn returns arrays in reverse recall order — flip for interp
        prec = prec[::-1]
        rec  = rec[::-1]
        pr_auc = average_precision_score(y_true, y_score)
        pr_aucs.append(pr_auc)
        pr_curves.append((rec, prec))
        ax_pr.plot(rec, prec, color=palette(i), alpha=0.5, lw=1.2,
                   label=f"Fold {i}  (AUPR={pr_auc:.4f})")

    rec_m, prec_m, prec_sd = mean_curve(pr_curves)
    mean_aupr = np.mean(pr_aucs)
    ax_pr.plot(rec_m, prec_m, color="#50e3c2", lw=2.5,
               label=f"Mean  (AUPR={mean_aupr:.4f})")
    ax_pr.fill_between(rec_m, prec_m - prec_sd, prec_m + prec_sd,
                       color="#50e3c2", alpha=0.15)
    pos_rate = float(np.concatenate([y for y, _ in folds]).mean())
    ax_pr.axhline(pos_rate, ls="--", color="#555870", lw=1,
                  label=f"Random  ({pos_rate:.3f})")
    ax_pr.set_xlim([-0.01, 1.01])
    ax_pr.set_ylim([-0.01, 1.01])
    ax_pr.set_xlabel("Recall", fontsize=11)
    ax_pr.set_ylabel("Precision", fontsize=11)
    ax_pr.set_title("Precision-Recall Curve", fontsize=13, fontweight="bold")
    ax_pr.legend(fontsize=8, framealpha=0.25,
                 labelcolor="#c0c4d6", facecolor="#1a1d27",
                 edgecolor="#3a3d4d")
    ax_pr.grid(True, color="#2a2d3a", linewidth=0.5)

    # ---- Super title -------------------------------------------------------
    experiment_name = Path(pred_dir).name
    sup = title or f"{experiment_name}  [{clf_used}]"
    fig.suptitle(
        f"{sup}\nAUC={mean_auc:.4f}  |  AUPR={mean_aupr:.4f}  "
        f"({n_folds}-fold CV)",
        fontsize=13, fontweight="bold", color="#e8ecf5", y=1.02,
    )

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred",  required=True,
                   help="Directory containing fold_*_predictions.csv files "
                        "(e.g. runs/default)")
    p.add_argument("--out",   default=None,
                   help="Output image path (default: {pred_dir}/curves.png)")
    p.add_argument("--clf",   default=None,
                   help="Score column to plot.  Examples: xgboost_ensemble, xgboost, decoder")
    p.add_argument("--title", default=None, help="Custom super-title for the figure")
    args = p.parse_args()

    out = args.out or str(Path(args.pred) / "curves.png")
    plot_curves(args.pred, out, clf_suffix=args.clf, title=args.title)


if __name__ == "__main__":
    main()
