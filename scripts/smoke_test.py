"""Single-fold sanity run on dataset2 with a reduced epoch count.

Usage::

    python -m scripts.smoke_test
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from src.data.load import load_dataset, describe  # noqa: E402
from src.data.splits import make_kfold  # noqa: E402
from src.train import _train_one_fold  # noqa: E402
from src.utils import load_yaml, select_device, set_seed  # noqa: E402


def main():
    cfg = load_yaml("configs/default.yaml")
    cfg["training"]["epochs"] = 30
    cfg["training"]["early_stop_patience"] = 30
    cfg["cv"]["multi_seed_n"] = 1
    cfg["logging"]["verbose"] = True

    device = select_device(cfg["training"]["device"])
    set_seed(cfg["cv"]["seed"])

    print(f"[device] {device}")
    data = load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"])
    print(f"[data] {describe(data)}")

    folds = make_kfold(data.lnc_di, k=cfg["cv"]["k_folds"], seed=cfg["cv"]["seed"])
    fold = folds[0]

    t0 = time.time()
    metrics, _scores, _test_y = _train_one_fold(cfg, data, fold, device)
    print(f"\n[smoke] fold-0 done in {time.time()-t0:.1f}s")
    for clf, m in metrics.items():
        print(f"[smoke] [{clf}] auc={m.auc:.4f} aupr={m.aupr:.4f} f1={m.f1:.4f}")


if __name__ == "__main__":
    main()
