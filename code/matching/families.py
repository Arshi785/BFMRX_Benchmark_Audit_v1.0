"""Image-family graph and family-disjoint partitioning."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SIZE_EDGES = (1, 2, 10, 50)  # family-size strata: 1, 2-9, 10-49, 50+


def components(n_nodes: int, edges: Iterable[tuple[int, int]]) -> np.ndarray:
    """Connected-component label for each node."""
    arr = np.asarray(list(edges), dtype=np.int64).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(arr)), (arr[:, 0], arr[:, 1])), shape=(n_nodes, n_nodes))
    return connected_components(graph, directed=False)[1]


def link_reason(
    tier: str, rho: float, same_lineage: bool, inliers: int, grid_cells: int, reg_ncc: float, rho_min: float = 0.98
) -> str:
    """Reason two different files are linked, or '' if they are not.

    A shared filename never links on its own: it needs partial geometric support.
    """
    if tier == "CONFIRMED_IDENTITY":
        return "exact"
    if rho >= rho_min:
        return "ncc64"
    if tier == "VERIFIED_CANDIDATE":
        return "sift_registered"
    if same_lineage and inliers >= 12 and grid_cells >= 4 and reg_ncc >= 0.65:
        return "lineage_plus_sift"
    return ""


def assign_families(
    class_counts: np.ndarray, quotas: np.ndarray, time_limit: float = 120.0
) -> tuple[np.ndarray, float, str]:
    """Assign whole families to partitions with exact class quotas.

    class_counts: (K, C) images of each class in each family.
    quotas: (S, C) images of each class in each partition.
    The objective balances the number of families of each size stratum over partitions.
    Returns (partition per family, objective, solver message).
    """
    k, n_cls = class_counts.shape
    n_split = quotas.shape[0]
    if not np.array_equal(class_counts.sum(0), quotas.sum(0)):
        raise ValueError("Quotas must sum to the class totals.")
    stratum = np.digitize(class_counts.sum(1), SIZE_EDGES) - 1
    main_class = class_counts.argmax(1)
    cells = sorted(set(zip(stratum.tolist(), main_class.tolist())))
    n_x, n_dev = k * n_split, len(cells) * n_split
    rows, lower, upper = [], [], []

    def add(coefs: dict[int, float], lo: float, hi: float) -> None:
        row = np.zeros(n_x + n_dev)
        for idx, val in coefs.items():
            row[idx] = val
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    for j in range(k):
        add({j * n_split + s: 1.0 for s in range(n_split)}, 1, 1)
    for s in range(n_split):
        for c in range(n_cls):
            add({j * n_split + s: float(class_counts[j, c]) for j in range(k)}, quotas[s, c], quotas[s, c])
    share = quotas.sum(1) / quotas.sum()
    for ci, cell in enumerate(cells):
        members = [j for j in range(k) if (stratum[j], main_class[j]) == cell]
        for s in range(n_split):
            dev = n_x + ci * n_split + s
            target = share[s] * len(members)
            coefs = {j * n_split + s: 1.0 for j in members}
            add({**coefs, dev: -1.0}, -np.inf, target)
            add({**coefs, dev: 1.0}, target, np.inf)
    cost = np.r_[np.zeros(n_x), np.ones(n_dev)]
    res = milp(
        cost,
        integrality=np.r_[np.ones(n_x), np.zeros(n_dev)],
        bounds=Bounds(0, np.r_[np.ones(n_x), np.full(n_dev, np.inf)]),
        constraints=LinearConstraint(np.array(rows), lower, upper),
        options={"time_limit": time_limit},
    )
    if res.x is None:
        raise RuntimeError(f"No feasible family assignment: {res.message}")
    return res.x[:n_x].reshape(k, n_split).argmax(1), float(res.fun), str(res.message)


def crossing_edges(edges: Sequence[tuple[int, int]], split: np.ndarray) -> int:
    """Number of links whose two images sit in different partitions."""
    return sum(split[a] != split[b] for a, b in edges)
