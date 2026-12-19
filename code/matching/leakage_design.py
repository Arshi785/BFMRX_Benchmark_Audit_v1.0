"""Controlled leakage design: identical training sets except for one replaced block."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHARES = {"base": 0.45, "val": 0.10, "unrelated": 0.15, "test": 0.30}


@dataclass(frozen=True)
class Design:
    """Node indices (distinct files). test[i] and transformed[i] are verified copies of one radiograph."""

    base: np.ndarray
    val: np.ndarray
    test: np.ndarray
    transformed: np.ndarray
    unrelated: np.ndarray
    n_family_only: int

    def block(self, condition: str, seed: int = 0) -> np.ndarray:
        """Training images that replace each other between conditions; always the same size and class mix."""
        if condition == "C0_unrelated":
            return self.unrelated
        if condition == "C1_exact":
            return self.test
        if condition == "C2_transformed":
            return self.transformed
        if condition == "C4_mixed":
            pick = np.random.default_rng(seed).permutation(len(self.test)) % 2 == 0
            return np.where(pick, self.test, self.transformed)
        raise ValueError(condition)


def allocate_families(family: np.ndarray, label: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Give whole families to the four pools, filling the largest class-wise deficit first."""
    pools: dict[str, list[int]] = {k: [] for k in SHARES}
    filled = {k: np.zeros(2) for k in SHARES}
    totals = np.bincount(label, minlength=2)
    ids = rng.permutation(np.unique(family))
    sizes = {f: np.bincount(label[family == f], minlength=2) for f in ids}
    for f in sorted(ids, key=lambda g: -sizes[g].sum()):
        main = int(sizes[f].argmax())
        # A random factor keeps large families from always landing in the same pool.
        need = {k: (SHARES[k] - filled[k][main] / totals[main]) * rng.uniform(0.5, 1.5) for k in SHARES}
        pool = max(need, key=need.get)
        pools[pool].append(f)
        filled[pool] += sizes[f]
    return {k: np.flatnonzero(np.isin(family, v)) for k, v in pools.items()}


def match_copies(nodes: np.ndarray, links: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Greedy disjoint pairing of linked files inside the test pool; random orientation."""
    inside = np.isin(links, nodes).all(1)
    used: set[int] = set()
    pairs = []
    for a, b in rng.permutation(links[inside]):
        if a not in used and b not in used:
            used |= {int(a), int(b)}
            pairs.append((a, b) if rng.random() < 0.5 else (b, a))
    return np.array(pairs, dtype=int).reshape(-1, 2)


def build_design(family: np.ndarray, label: np.ndarray, links: np.ndarray, seed: int) -> Design:
    """Build one design. `links` holds verified same-class copies that are not exact duplicates."""
    rng = np.random.default_rng(seed)
    pool = allocate_families(family, label, rng)
    pairs = match_copies(pool["test"], links, rng)
    keep, unrelated = [], []
    for c in (0, 1):
        p = pairs[label[pairs[:, 0]] == c]
        u = rng.permutation(pool["unrelated"][label[pool["unrelated"]] == c])
        k = min(len(p), len(u))
        keep.append(p[:k])
        unrelated.append(u[:k])
    chosen = np.concatenate(keep)
    touching = np.unique(links[np.isin(links, chosen[:, 0]).any(1)])
    rest = np.setdiff1d(pool["test"], np.r_[chosen.ravel(), touching])
    n_family_only = int(np.isin(family[rest], family[chosen[:, 0]]).sum())
    return Design(pool["base"], pool["val"], chosen[:, 0], chosen[:, 1], np.concatenate(unrelated), n_family_only)
