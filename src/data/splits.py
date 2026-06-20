"""K-fold cross-validation splits for the lncRNA-disease task.

The positive pairs of the ``LD`` matrix are partitioned into ``k`` folds.
For fold ``i`` the training matrix is ``LD`` with the positives of fold ``i``
zeroed out, and similarity matrices are recomputed on top of this masked
matrix to prevent leakage.

Evaluation uses the held-out positives plus a deterministic subset of
unobserved pairs (default 1:1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class FoldData:
    fold_id: int
    train_pos: np.ndarray            # [P_train, 2] (lnc_idx, dis_idx)
    test_pos: np.ndarray             # [P_test,  2]
    test_neg: np.ndarray             # [P_test,  2]
    masked_lnc_di: np.ndarray        # LD with test positives set to 0


def _all_unobserved(lnc_di: np.ndarray) -> np.ndarray:
    rows, cols = np.where(lnc_di == 0)
    return np.stack([rows, cols], axis=1)


def make_kfold(
    lnc_di: np.ndarray,
    k: int = 5,
    seed: int = 42,
    test_neg_ratio: int = 1,
) -> List[FoldData]:
    """Return ``k`` :class:`FoldData` objects with strict positive-pair masking."""
    if k < 2:
        raise ValueError("k must be >= 2")

    rng = np.random.default_rng(seed)

    pos_pairs = np.argwhere(lnc_di > 0)
    if pos_pairs.size == 0:
        raise ValueError("LD matrix has no positive pairs")
    perm = rng.permutation(len(pos_pairs))
    pos_pairs = pos_pairs[perm]
    folds_pos = np.array_split(pos_pairs, k)

    unobserved = _all_unobserved(lnc_di)
    rng.shuffle(unobserved)
    folds_neg = np.array_split(unobserved, k)

    out: List[FoldData] = []
    for i in range(k):
        test_pos = folds_pos[i]
        train_pos_parts = [folds_pos[j] for j in range(k) if j != i]
        train_pos = np.concatenate(train_pos_parts, axis=0)

        masked = lnc_di.copy()
        masked[test_pos[:, 0], test_pos[:, 1]] = 0.0

        n_neg = max(1, test_neg_ratio) * len(test_pos)
        test_neg = folds_neg[i][:n_neg]

        out.append(
            FoldData(
                fold_id=i,
                train_pos=train_pos,
                test_pos=test_pos,
                test_neg=test_neg,
                masked_lnc_di=masked.astype(np.float32),
            )
        )
    return out


def positive_index_set(pairs: np.ndarray, n_cols: int) -> set:
    """Return ``{i * n_cols + j}`` for the given pairs (fast membership test).

    ``n_cols`` must match the stride used by the negative sampler so that
    flattened keys agree.
    """
    if pairs.size == 0:
        return set()
    flat = pairs[:, 0].astype(np.int64) * np.int64(n_cols) + pairs[:, 1].astype(np.int64)
    return set(flat.tolist())
