"""Negative sampling strategies for lncRNA-disease pair training.

* ``random`` - uniform over unobserved cells of the masked LD matrix.
* ``hard``   - rank a candidate pool by the model's current pair score and
               return the top-K hardest negatives.
* ``pu``     - Positive-Unlabeled style: sample inversely proportional to
               row and column degree.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch


PairScorer = Callable[[np.ndarray], np.ndarray]


def _candidate_pool(
    rng: np.random.Generator,
    train_lnc_di: np.ndarray,
    pool_size: int,
    forbidden: Optional[set] = None,
) -> np.ndarray:
    """Sample ``pool_size`` candidate negative cells from the train matrix."""
    n_lnc, n_dis = train_lnc_di.shape
    chosen = []
    seen: set = set()
    attempts = 0
    max_attempts = pool_size * 50
    while len(chosen) < pool_size and attempts < max_attempts:
        i = int(rng.integers(0, n_lnc))
        j = int(rng.integers(0, n_dis))
        attempts += 1
        if train_lnc_di[i, j] > 0:
            continue
        key = i * n_dis + j
        if key in seen:
            continue
        if forbidden is not None and key in forbidden:
            continue
        seen.add(key)
        chosen.append((i, j))
    return np.asarray(chosen, dtype=np.int64)


def sample_random(
    rng: np.random.Generator,
    train_lnc_di: np.ndarray,
    n_samples: int,
    forbidden: Optional[set] = None,
) -> np.ndarray:
    return _candidate_pool(rng, train_lnc_di, n_samples, forbidden=forbidden)


def sample_pu(
    rng: np.random.Generator,
    train_lnc_di: np.ndarray,
    n_samples: int,
    forbidden: Optional[set] = None,
) -> np.ndarray:
    """Inverse-degree weighted sampling: rare entities are over-represented."""
    n_lnc, n_dis = train_lnc_di.shape
    deg_lnc = train_lnc_di.sum(axis=1) + 1.0
    deg_dis = train_lnc_di.sum(axis=0) + 1.0
    p_lnc = (1.0 / deg_lnc); p_lnc /= p_lnc.sum()
    p_dis = (1.0 / deg_dis); p_dis /= p_dis.sum()

    out: list = []
    seen: set = set()
    attempts = 0
    while len(out) < n_samples and attempts < n_samples * 50:
        i = int(rng.choice(n_lnc, p=p_lnc))
        j = int(rng.choice(n_dis, p=p_dis))
        attempts += 1
        if train_lnc_di[i, j] > 0:
            continue
        key = i * n_dis + j
        if key in seen:
            continue
        if forbidden is not None and key in forbidden:
            continue
        seen.add(key)
        out.append((i, j))
    return np.asarray(out, dtype=np.int64)


def sample_hard(
    rng: np.random.Generator,
    train_lnc_di: np.ndarray,
    n_samples: int,
    scorer: PairScorer,
    pool_multiplier: int = 5,
    forbidden: Optional[set] = None,
) -> np.ndarray:
    """Pick the highest-scoring unobserved candidates as hard negatives.

    The scorer should accept an array of pairs ``[N, 2]`` and return scores
    of shape ``[N]``. Higher score = harder negative."""
    pool = _candidate_pool(
        rng, train_lnc_di, n_samples * pool_multiplier, forbidden=forbidden
    )
    if pool.size == 0:
        return pool
    scores = scorer(pool)
    order = np.argsort(-scores)[:n_samples]
    return pool[order]


def make_negative_sampler(
    strategy: str,
    rng: np.random.Generator,
    train_lnc_di: np.ndarray,
    pool_multiplier: int = 5,
    forbidden: Optional[set] = None,
):
    """Build a negative sampler ``sampler(n, scorer=None) -> [n, 2]``.

    ``forbidden`` is an optional set of flattened ``i * n_dis + j`` keys that
    must never be returned (typically the held-out test positives).
    """
    strategy = strategy.lower()

    def _sampler(n: int, scorer: Optional[PairScorer] = None) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 2), dtype=np.int64)
        if strategy == "random" or scorer is None:
            return sample_random(rng, train_lnc_di, n, forbidden=forbidden)
        if strategy == "pu":
            return sample_pu(rng, train_lnc_di, n, forbidden=forbidden)
        if strategy == "hard":
            return sample_hard(
                rng, train_lnc_di, n, scorer,
                pool_multiplier=pool_multiplier, forbidden=forbidden,
            )
        raise ValueError(f"Unknown negative sampling strategy: {strategy}")

    return _sampler


def torch_pair_scorer(model, embeddings: torch.Tensor, n_lnc: int) -> PairScorer:
    """Wrap the trained decoder as a pair scorer used by hard mining.

    ``embeddings`` is the concatenated [lncRNA; disease] embedding stack
    (lncRNAs first, diseases follow).
    """
    model.eval()

    def _scorer(pairs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            lnc_idx = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=embeddings.device)
            dis_idx = torch.as_tensor(pairs[:, 1] + n_lnc, dtype=torch.long, device=embeddings.device)
            zi = embeddings[lnc_idx]
            zj = embeddings[dis_idx]
            score = model.decoder.score(zi, zj).detach().cpu().numpy()
        return np.asarray(score, dtype=np.float32)

    return _scorer
