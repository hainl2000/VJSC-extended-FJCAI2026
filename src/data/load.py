"""Dataset loaders for the benchmark folders under ``our_dataset/``.

Each dataset on disk has the layout::

    basic/lncRNA.csv               # list of lncRNA names (column 0)
    basic/disease.csv              # list of disease identifiers (column 0)
    basic/miRNA.csv                # list of miRNA names (column 0)
    interaction/lnc_di.csv         # row id (col 0), col ids (row 0)
    interaction/lnc_mi.csv
    interaction/mi_di.csv
    interaction/di_di_semantics.csv  # optional precomputed disease DSM

:func:`load_dataset` returns a :class:`HeteroData` whose matrix rows and
columns are aligned with the entity lists in ``basic/``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class HeteroData:
    name: str
    lnc_names: List[str]
    dis_names: List[str]
    mi_names: List[str]
    lnc_di: np.ndarray            # [n_lnc, n_dis], 0/1
    lnc_mi: np.ndarray            # [n_lnc, n_mi],  0/1
    mi_di: np.ndarray             # [n_mi,  n_dis], 0/1
    extra: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_lnc(self) -> int:
        return len(self.lnc_names)

    @property
    def n_dis(self) -> int:
        return len(self.dis_names)

    @property
    def n_mi(self) -> int:
        return len(self.mi_names)


def _read_basic(path: str) -> List[str]:
    """Read an entity list from the first column of ``path``."""
    df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    return df.iloc[:, 0].astype(str).tolist()


def _read_interaction(path: str, row_names: List[str], col_names: List[str]) -> np.ndarray:
    """Read a labelled interaction CSV and reindex it to ``row_names`` x ``col_names``."""
    df = pd.read_csv(path, header=0, index_col=0, dtype=str, keep_default_na=False)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    missing_rows = [n for n in row_names if n not in df.index]
    missing_cols = [n for n in col_names if n not in df.columns]
    if missing_rows:
        raise ValueError(f"{path}: rows missing {missing_rows[:5]}{'...' if len(missing_rows)>5 else ''}")
    if missing_cols:
        raise ValueError(f"{path}: cols missing {missing_cols[:5]}{'...' if len(missing_cols)>5 else ''}")

    aligned = df.loc[row_names, col_names]
    arr = aligned.to_numpy(dtype=np.float32)
    arr = (arr > 0.5).astype(np.float32)
    return arr


def load_dataset(name: str, root: str = "our_dataset") -> HeteroData:
    """Load a benchmark dataset (e.g. ``dataset1``, ``dataset2``, ``dataset3``)."""
    base = os.path.join(root, name)
    if not os.path.isdir(base):
        raise FileNotFoundError(f"Dataset directory not found: {base}")

    lnc = _read_basic(os.path.join(base, "basic", "lncRNA.csv"))
    dis = _read_basic(os.path.join(base, "basic", "disease.csv"))
    mi = _read_basic(os.path.join(base, "basic", "miRNA.csv"))

    lnc_di = _read_interaction(os.path.join(base, "interaction", "lnc_di.csv"), lnc, dis)
    lnc_mi = _read_interaction(os.path.join(base, "interaction", "lnc_mi.csv"), lnc, mi)
    mi_di = _read_interaction(os.path.join(base, "interaction", "mi_di.csv"), mi, dis)

    extra: Dict[str, np.ndarray] = {}
    semantic_path = os.path.join(base, "interaction", "di_di_semantics.csv")
    if os.path.isfile(semantic_path):
        df = pd.read_csv(semantic_path, header=0, index_col=0, dtype=str, keep_default_na=False)
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)
        if set(dis).issubset(df.index) and set(dis).issubset(df.columns):
            df = df.loc[dis, dis]
        extra["dis_semantic"] = df.to_numpy(dtype=np.float32)

    return HeteroData(
        name=name,
        lnc_names=lnc,
        dis_names=dis,
        mi_names=mi,
        lnc_di=lnc_di,
        lnc_mi=lnc_mi,
        mi_di=mi_di,
        extra=extra,
    )


def describe(data: HeteroData) -> str:
    return (
        f"{data.name}: lnc={data.n_lnc} dis={data.n_dis} mi={data.n_mi} | "
        f"LD pos={int(data.lnc_di.sum())} "
        f"LM pos={int(data.lnc_mi.sum())} "
        f"MD pos={int(data.mi_di.sum())}"
    )
