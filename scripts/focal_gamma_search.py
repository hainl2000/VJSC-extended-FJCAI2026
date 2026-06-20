"""Adaptive focal_gamma search for mixed_recon_loss.

Strategy
--------
* Seeds the history with the already-known gamma=2.0 result so no time is wasted
  re-running it.
* Each loop picks the **next gamma** to evaluate using a hybrid rule:
    1. Compute the *composite* score = (AUC + AUPR) / 2 for every evaluated point.
    2. Build candidate probes for every gap between consecutive evaluated gammas
       (including the bounds):
         - midpoint of the gap  (exploration)
         - golden-section points inside the gap (refinement)
    3. Score each candidate by:
         ``priority = gap_width * (left_score + right_score) / 2``
       This biases towards wide gaps that are adjacent to high-scoring regions
       (UCB-style 1-D acquisition).
    4. Pick the candidate with the highest priority.
* After all loops, print the full history sorted by composite score and announce
  the winner.

Usage::

    cd /workspace/FJCAI2026
    python scripts/focal_gamma_search.py [--config configs/default.yaml] [--loops 5]
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from src.train import run  # noqa: E402
from src.utils import load_yaml  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GAMMA_MIN = 0.5     # lower bound of search space
GAMMA_MAX = 5.0     # upper bound of search space
PHI = (math.sqrt(5) - 1) / 2   # golden ratio ≈ 0.618

# Seed: known result from gamma=2.0 (so we don't re-run it)
SEED_GAMMA = 2.0
SEED_AUC   = 0.9546
SEED_AUPR  = 0.9556


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def composite(auc: float, aupr: float) -> float:
    return (auc + aupr) / 2.0


def _gap_candidates(lo: float, hi: float) -> list[float]:
    """Return candidate probe points for a gap [lo, hi]."""
    mid = (lo + hi) / 2.0
    gs1 = hi - PHI * (hi - lo)
    gs2 = lo + PHI * (hi - lo)
    return [mid, gs1, gs2]


def pick_next_gamma(
    evaluated: dict[float, tuple[float, float, float]],   # gamma -> (auc, aupr, composite)
    lo: float = GAMMA_MIN,
    hi: float = GAMMA_MAX,
) -> float:
    """Choose the next gamma to evaluate using UCB-style 1-D acquisition."""
    sorted_gammas = sorted(evaluated.keys())
    boundaries = [lo] + sorted_gammas + [hi]

    # boundary scores: use the nearest real score (or 0 for the domain edges)
    def boundary_score(g: float) -> float:
        if g in evaluated:
            return evaluated[g][2]
        # clamp to nearest known point
        if not evaluated:
            return 0.0
        nearest = min(evaluated.keys(), key=lambda k: abs(k - g))
        return evaluated[nearest][2]

    best_priority = -1.0
    best_candidate = None

    for i in range(len(boundaries) - 1):
        gap_lo = boundaries[i]
        gap_hi = boundaries[i + 1]
        gap_width = gap_hi - gap_lo
        if gap_width < 1e-4:
            continue
        left_score  = boundary_score(gap_lo)
        right_score = boundary_score(gap_hi)
        avg_score   = (left_score + right_score) / 2.0

        for cand in _gap_candidates(gap_lo, gap_hi):
            cand = round(cand, 4)
            if cand in evaluated or cand <= lo or cand >= hi:
                continue
            # Acquisition = gap_width * avg_adjacent_score
            priority = gap_width * avg_score
            if priority > best_priority:
                best_priority = priority
                best_candidate = cand

    if best_candidate is None:
        # Fallback: midpoint of the whole range
        best_candidate = round((lo + hi) / 2.0, 4)

    return best_candidate


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def evaluate_gamma(cfg: dict, gamma: float) -> tuple[float, float, float]:
    """Run one full 5-fold CV with the given focal_gamma. Returns (auc, aupr, composite)."""
    cfg = copy.deepcopy(cfg)
    cfg["losses"]["focal_gamma"] = float(gamma)
    cfg["losses"]["loss_binary"] = "focal"
    cfg["logging"]["experiment"] = f"focal_gamma_{gamma:.4f}"

    print(f"\n{'='*65}")
    print(f"  Evaluating  focal_gamma = {gamma:.4f}")
    print(f"{'='*65}")

    summary = run(cfg)
    stats = summary.get("xgboost", next(iter(summary.values())))
    auc  = float(stats["auc_mean"])
    aupr = float(stats["aupr_mean"])
    comp = composite(auc, aupr)

    print(f"\n  >> gamma={gamma:.4f}  AUC={auc:.4f}  AUPR={aupr:.4f}  composite={comp:.4f}")
    return auc, aupr, comp


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--loops", type=int, default=5,
                   help="Number of NEW gamma values to evaluate (seed not counted).")
    p.add_argument("--gamma-min", type=float, default=GAMMA_MIN)
    p.add_argument("--gamma-max", type=float, default=GAMMA_MAX)
    args = p.parse_args()

    base_cfg = load_yaml(args.config)

    # Seed history with known gamma=2.0 result
    history: list[tuple[float, float, float, float]] = []   # (gamma, auc, aupr, composite)
    evaluated: dict[float, tuple[float, float, float]] = {}

    seed_comp = composite(SEED_AUC, SEED_AUPR)
    history.append((SEED_GAMMA, SEED_AUC, SEED_AUPR, seed_comp))
    evaluated[SEED_GAMMA] = (SEED_AUC, SEED_AUPR, seed_comp)

    print(f"\n[SEED]  gamma={SEED_GAMMA:.4f}  AUC={SEED_AUC:.4f}  "
          f"AUPR={SEED_AUPR:.4f}  composite={seed_comp:.4f}")

    for loop_i in range(1, args.loops + 1):
        next_gamma = pick_next_gamma(evaluated, args.gamma_min, args.gamma_max)

        print(f"\n{'*'*65}")
        print(f"  Loop {loop_i}/{args.loops}  →  next focal_gamma = {next_gamma:.4f}")
        print(f"{'*'*65}")

        auc, aupr, comp = evaluate_gamma(base_cfg, next_gamma)
        history.append((next_gamma, auc, aupr, comp))
        evaluated[next_gamma] = (auc, aupr, comp)

        # Show running leader-board
        print(f"\n  [Leaderboard after loop {loop_i}]")
        print(f"  {'gamma':>7}  {'AUC':>7}  {'AUPR':>7}  {'composite':>10}")
        for g, a, ap, s in sorted(history, key=lambda x: x[3], reverse=True):
            marker = " ◀ best" if s == max(h[3] for h in history) else ""
            print(f"  {g:>7.4f}  {a:>7.4f}  {ap:>7.4f}  {s:>10.4f}{marker}")

    # -----------------------------------------------------------------------
    # Final report
    # -----------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("  FINAL REPORT  —  focal_gamma adaptive search")
    print(f"{'='*65}")
    print(f"  {'gamma':>7}  {'AUC':>7}  {'AUPR':>7}  {'composite':>10}  {'rank':>5}")
    ranked = sorted(history, key=lambda x: x[3], reverse=True)
    for rank, (g, a, ap, s) in enumerate(ranked, 1):
        marker = " ◀ WINNER" if rank == 1 else ""
        print(f"  {g:>7.4f}  {a:>7.4f}  {ap:>7.4f}  {s:>10.4f}  {rank:>5}{marker}")

    best = ranked[0]
    print(f"\n  Best focal_gamma = {best[0]:.4f}  "
          f"(AUC={best[1]:.4f}, AUPR={best[2]:.4f}, composite={best[3]:.4f})")
    print(f"\n  To use this gamma, set in configs/default.yaml:")
    print(f"    losses:")
    print(f"      focal_gamma: {best[0]:.4f}")


if __name__ == "__main__":
    main()
