"""Compute Wang Disease Semantic Similarity from the Disease Ontology.

Downloads ``doid.obo`` from the official Disease Ontology release, parses
the ``is_a`` DAG and computes pairwise semantic similarity for every DOID
in the requested datasets. The resulting matrix is written to::

    our_dataset/{name}/interaction/di_di_semantics.csv

:func:`src.data.load.load_dataset` reads this file automatically when
present.

Wang formula (Wang et al., 2007). For term ``t`` let ``D(t)`` be the set of
ancestors in the ``is_a`` DAG (including ``t`` itself). The contribution of
an ancestor ``a`` to ``t`` is ``c(a, t) = delta ^ hop_distance(t -> a)``
with ``delta = 0.5``. The semantic value is ``SV(t) = sum c(a, t)`` over
``a in D(t)``, and the pairwise similarity is::

    Sim(t1, t2) = sum_{a in D(t1) ∩ D(t2)} (c(a, t1) + c(a, t2))
                  / (SV(t1) + SV(t2))

Usage::

    python scripts/compute_dsm.py                          # dataset1 + dataset2
    python scripts/compute_dsm.py --datasets dataset2      # dataset2 only
    python scripts/compute_dsm.py --obo path/to/doid.obo   # skip download
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from collections import defaultdict, deque
from typing import Dict, List, Set

import numpy as np
import pandas as pd

OBO_URL = "https://purl.obolibrary.org/obo/doid.obo"
DELTA = 0.5  # contribution decay per hop in the Wang formulation


def download_obo(url: str, cache_path: str) -> str:
    """Download OBO file if not already cached; return path to local file."""
    if os.path.isfile(cache_path):
        print(f"[DSM] Using cached OBO: {cache_path}")
        return cache_path
    print(f"[DSM] Downloading Disease Ontology from {url} ...")
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    urllib.request.urlretrieve(url, cache_path)
    size_mb = os.path.getsize(cache_path) / 1e6
    print(f"[DSM] Downloaded {size_mb:.1f} MB -> {cache_path}")
    return cache_path


def _iter_obo_terms(obo_path: str):
    """Yield a dict for every ``[Term]`` block in an OBO file.

    Extracted keys: ``id``, ``name``, ``is_a`` (list of parent IDs),
    ``is_obsolete``. Trailing OBO comments (``DOID:123 ! label``) are stripped.
    """
    in_term = False
    term: dict = {}
    with open(obo_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            if line == "[Term]":
                if in_term and term:
                    yield term
                in_term = True
                term = {"is_a": [], "is_obsolete": False}
            elif line.startswith("[") and line.endswith("]"):
                if in_term and term:
                    yield term
                in_term = False
                term = {}
            elif in_term and ":" in line:
                key, _, val = line.partition(":")
                key = key.strip()
                val = val.strip()
                val = val.split(" !")[0].strip()
                if key == "id":
                    term["id"] = val
                elif key == "name":
                    term["name"] = val
                elif key == "is_a":
                    term["is_a"].append(val)
                elif key == "is_obsolete" and val == "true":
                    term["is_obsolete"] = True
    if in_term and term:
        yield term


def build_dag(obo_path: str) -> Dict[str, List[str]]:
    """Return {child_id: [parent_id, ...]} for all non-obsolete DOID terms."""
    parents: Dict[str, List[str]] = defaultdict(list)
    nodes: Set[str] = set()
    for term in _iter_obo_terms(obo_path):
        if term.get("is_obsolete") or "id" not in term:
            continue
        tid = term["id"]
        if not tid.startswith("DOID:"):
            continue
        nodes.add(tid)
        for p in term.get("is_a", []):
            if p.startswith("DOID:"):
                parents[tid].append(p)
                nodes.add(p)
    for n in list(nodes):
        if n not in parents:
            parents[n] = []
    return dict(parents)


def _ancestors_with_contribution(
    term_id: str,
    parents: Dict[str, List[str]],
    delta: float,
) -> Dict[str, float]:
    """Return ``{ancestor_id: contribution}`` for ``term_id`` via BFS up the DAG.

    The contribution of an ancestor at hop distance ``d`` is ``delta ** d``;
    when multiple paths reach the same ancestor, the largest contribution
    (shortest path) is kept.
    """
    contrib: Dict[str, float] = {}
    queue: deque = deque()
    queue.append((term_id, 0))
    visited = {term_id}
    while queue:
        node, depth = queue.popleft()
        c = delta ** depth
        if node not in contrib or contrib[node] < c:
            contrib[node] = c
        for parent in parents.get(node, []):
            if parent not in visited:
                visited.add(parent)
                queue.append((parent, depth + 1))
            elif delta ** (depth + 1) > contrib.get(parent, 0.0):
                queue.append((parent, depth + 1))
    return contrib


def compute_sv_map(
    doids: List[str],
    parents: Dict[str, List[str]],
    delta: float = DELTA,
) -> Dict[str, Dict[str, float]]:
    """Precompute ``{doid: {ancestor: contribution}}`` for each query DOID.

    Unknown terms map to an empty dict, yielding zero similarity with every
    other term.
    """
    sv_map: Dict[str, Dict[str, float]] = {}
    for doid in doids:
        if doid in parents:
            sv_map[doid] = _ancestors_with_contribution(doid, parents, delta)
        else:
            sv_map[doid] = {}
    return sv_map


def wang_similarity_matrix(
    doids: List[str],
    parents: Dict[str, List[str]],
    delta: float = DELTA,
) -> np.ndarray:
    """Compute the N x N Wang semantic similarity matrix for ``doids``."""
    n = len(doids)
    print(f"[DSM]   Computing semantic values for {n} terms ...")
    sv_map = compute_sv_map(doids, parents, delta)

    sv_scalar = {d: sum(sv_map[d].values()) for d in doids}

    print(f"[DSM]   Building {n}x{n} similarity matrix ...")
    sim = np.zeros((n, n), dtype=np.float32)
    for i, d1 in enumerate(doids):
        c1 = sv_map[d1]
        sv1 = sv_scalar[d1]
        if sv1 == 0.0:
            continue
        for j in range(i, n):
            d2 = doids[j]
            c2 = sv_map[d2]
            sv2 = sv_scalar[d2]
            if sv2 == 0.0:
                continue
            shared = 0.0
            if len(c1) <= len(c2):
                for a, ca1 in c1.items():
                    if a in c2:
                        shared += ca1 + c2[a]
            else:
                for a, ca2 in c2.items():
                    if a in c1:
                        shared += c1[a] + ca2
            s = shared / (sv1 + sv2)
            sim[i, j] = s
            sim[j, i] = s
        if i % 50 == 0:
            print(f"[DSM]     row {i}/{n} done")
    for i, d in enumerate(doids):
        if sv_scalar[d] > 0.0:
            sim[i, i] = 1.0
    return sim


def process_dataset(
    dataset_name: str,
    root: str,
    parents: Dict[str, List[str]],
    force: bool = False,
) -> None:
    base = os.path.join(root, dataset_name)
    disease_path = os.path.join(base, "basic", "disease.csv")
    out_path = os.path.join(base, "interaction", "di_di_semantics.csv")

    if not os.path.isfile(disease_path):
        print(f"[DSM] {dataset_name}: disease.csv not found, skipping.")
        return
    if os.path.isfile(out_path) and not force:
        print(f"[DSM] {dataset_name}: {out_path} already exists (use --force to recompute).")
        return

    doids = pd.read_csv(disease_path, header=None, dtype=str).iloc[:, 0].astype(str).tolist()
    print(f"[DSM] {dataset_name}: {len(doids)} disease IDs loaded.")

    n_known = sum(1 for d in doids if d in parents)
    print(f"[DSM] {dataset_name}: {n_known}/{len(doids)} DOIDs found in Disease Ontology.")

    sim = wang_similarity_matrix(doids, parents)

    n_doid = sum(1 for d in doids if d.startswith("DOID:"))
    if n_doid == 0:
        print(
            f"[DSM] WARNING: {dataset_name} disease IDs are not DOIDs "
            f"(first id is '{doids[0]}'). The similarity matrix will be all-zero; "
            f"only datasets indexed by DOID benefit from this script."
        )

    df = pd.DataFrame(sim, index=doids, columns=doids)
    df.index.name = "dis"
    df.to_csv(out_path, float_format="%.9f")
    print(f"[DSM] {dataset_name}: saved -> {out_path}  (shape {sim.shape})")
    nonzero = int((sim > 1e-6).sum())
    print(f"[DSM] {dataset_name}: non-zero entries: {nonzero} / {sim.size}  "
          f"({100*nonzero/max(sim.size,1):.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Wang DSM for LDA datasets")
    parser.add_argument(
        "--datasets", nargs="+", default=["dataset1", "dataset2"],
        help="Dataset folder names under --root (default: dataset1 dataset2)"
    )
    parser.add_argument(
        "--root", default="our_dataset",
        help="Parent directory containing dataset folders (default: our_dataset)"
    )
    parser.add_argument(
        "--obo", default=None,
        help="Path to a local doid.obo file (skips download if provided)"
    )
    parser.add_argument(
        "--cache", default="our_dataset/doid.obo",
        help="Where to cache the downloaded OBO file (default: our_dataset/doid.obo)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute even if di_di_semantics.csv already exists"
    )
    args = parser.parse_args()

    obo_path = args.obo if args.obo else download_obo(OBO_URL, args.cache)

    print("[DSM] Parsing Disease Ontology DAG ...")
    parents = build_dag(obo_path)
    print(f"[DSM] DAG has {len(parents)} non-obsolete DOID nodes.")

    for ds in args.datasets:
        print(f"\n[DSM] === Processing {ds} ===")
        process_dataset(ds, args.root, parents, force=args.force)

    print("\n[DSM] Done.")


if __name__ == "__main__":
    main()
