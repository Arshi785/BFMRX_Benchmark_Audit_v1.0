#!/usr/bin/env python3
"""Apply each candidate link rule to the existing splits. Reads splits; never writes them.

'direct' = evaluation image has a linked copy in training.
'family' = evaluation image shares a connected component with a training image.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from matching.families import components, link_reason

SPLITS = {"original": "original_split", "literature_reconstructed": "new_split",
          "naive": "exact_leakfree_split", "family_disjoint_v1": "unified_leakfree_split"}


def reasons(c: pd.DataFrame, tau: float, lineage: bool) -> pd.Series:
    same = (c.class_a == c.class_b) & (c.stem_v2_a == c.stem_v2_b) & lineage
    return pd.Series([link_reason(t, r, s, n, g, q, tau) for t, r, s, n, g, q in
                      zip(c.evidence_tier, c.ncc64, same, c.n_inliers, c.inlier_grid_cells_4x4, c.reg_ncc)], index=c.index)


def complete_link(n: int, edges: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """Split each component so that every pair inside a group is directly linked."""
    out, nxt, adj = np.zeros(n, int), 0, set(map(tuple, np.sort(edges, axis=1)))
    for label in np.unique(comp):
        m = np.flatnonzero(comp == label)
        if len(m) == 1:
            sub = np.array([1])
        else:
            d = np.array([[0.0 if a == b or (min(a, b), max(a, b)) in adj else 1.0 for b in m] for a in m])
            sub = fcluster(linkage(squareform(d), "complete"), 0.5, "distance")
        out[m] = nxt + sub
        nxt += sub.max()
    return out


def main() -> None:
    d = pd.read_csv(ROOT.parent / "unified_zero_leakage_split/dataset_unified_zero_leakage_split.csv")
    uniq = d.drop_duplicates("md5").md5.to_numpy()
    pos = {m: k for k, m in enumerate(uniq)}
    node = d.md5.map(pos).to_numpy()
    c = pd.read_csv(ROOT / "rebuild_v2/candidate_pairs.csv", low_memory=False)
    c["ni"], c["nj"] = c.md5_a.map(pos), c.md5_b.map(pos)
    rows = []
    for name, tau, sift, lineage in (("ncc>=0.98 only", 0.98, False, False), ("ncc>=0.98 or sift", 0.98, True, False),
                                     ("ncc>=0.95 or sift", 0.95, True, False), ("ncc>=0.995 or sift", 0.995, True, False),
                                     ("ncc>=0.98 or sift or filename+partial sift", 0.98, True, True)):
        why = reasons(c, tau, lineage)
        if not sift:
            why = why.where(c.ncc64 >= tau, "")
        e = c.loc[why != "", ["ni", "nj"]].to_numpy()
        comp = components(len(uniq), map(tuple, e))
        size = np.bincount(comp[node])
        row = {"rule": name, "links": len(e), "cross_class_links": int((c.class_a != c.class_b)[why != ""].sum()),
               "families": comp.max() + 1, "largest": int(size.max())}
        if lineage:
            row["complete_link_groups"] = len(np.unique(complete_link(len(uniq), e, comp)))
            c.assign(reason=why)[why != ""].to_csv(ROOT / "rebuild_v2/links.csv", index=False)
        for s, col in SPLITS.items():
            tr = d[col].to_numpy() == "train"
            in_train = np.zeros(len(uniq), bool)
            in_train[node[tr]] = True
            direct = in_train.copy()
            direct[e[in_train[e[:, 1]], 0]] = True
            direct[e[in_train[e[:, 0]], 1]] = True
            for ev in ("test", "val"):
                k = node[d[col].to_numpy() == ev]
                row[f"{s}_{ev}_direct"] = int(direct[k].sum())
                row[f"{s}_{ev}_family"] = int(np.isin(comp[k], comp[node[tr]]).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "gate/split_audit.csv", index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()
