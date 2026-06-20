"""Evaluation helpers (AUC, AUPR, F1, precision, recall)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class Metrics:
    auc: float
    aupr: float
    f1: float
    precision: float
    recall: float

    def as_dict(self) -> Dict[str, float]:
        return {"auc": self.auc, "aupr": self.aupr, "f1": self.f1,
                "precision": self.precision, "recall": self.recall}


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Metrics:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return Metrics(0.5, float(y_true.mean()), 0.0, 0.0, 0.0)
    y_pred = (y_score >= threshold).astype(int)
    return Metrics(
        auc=float(roc_auc_score(y_true, y_score)),
        aupr=float(average_precision_score(y_true, y_score)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
    )


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pick the score threshold that maximises F1 on a held-out set."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    candidates = np.unique(np.quantile(y_score, np.linspace(0.05, 0.95, 19)))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        f = f1_score(y_true, (y_score >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_t, best_f1 = float(t), f
    return best_t
