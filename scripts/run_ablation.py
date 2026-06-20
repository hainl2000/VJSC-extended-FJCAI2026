"""Run every ablation preset and print the comparison table.

Usage::

    python -m scripts.run_ablation [--config configs/default.yaml] [--dataset dataset2]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from src.train import run  # noqa: E402
from src.utils import apply_preset, load_yaml  # noqa: E402


PRESETS = ["plus_multiseed"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--presets-file", default="configs/ablation_presets.yaml")
    p.add_argument("--dataset", default=None)
    p.add_argument("--epochs", type=int, default=None)
    args = p.parse_args()

    base_cfg = load_yaml(args.config)
    if args.dataset:
        base_cfg["dataset"]["name"] = args.dataset
    if args.epochs:
        base_cfg["training"]["epochs"] = args.epochs

    table = {}
    for name in PRESETS:
        cfg = apply_preset(base_cfg, args.presets_file, name)
        cfg["logging"]["experiment"] = name
        print(f"\n############### Preset: {name} ###############")
        summary = run(cfg)
        table[name] = summary

    print("\n############### Ablation summary ###############")
    print(f"{'preset':<18}{'classifier':<12}{'AUC':>8}{'AUPR':>8}{'F1':>8}")
    for name, summary in table.items():
        for clf_name, stats in summary.items():
            print(f"{name:<18}{clf_name:<12}{stats['auc_mean']:>8.4f}"
                  f"{stats['aupr_mean']:>8.4f}{stats['f1_mean']:>8.4f}")


if __name__ == "__main__":
    main()
