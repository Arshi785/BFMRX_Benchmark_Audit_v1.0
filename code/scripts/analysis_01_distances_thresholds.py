#!/usr/bin/env python3
"""Within-family distances, and families and leakage per dHash threshold. Distinct files only."""

from __future__ import annotations

import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gate_03_audit_splits import SPLITS
from gate_04_cross_class import describe
from matching.dhash import pairwise_full_8x8_distance
from matching.ncc64 import max_pose_ncc


def main() -> None:
    n = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    d = pd.read_csv(ROOT.parent / "unified_zero_leakage_split/dataset_unified_zero_leakage_split.csv")
    with get_context("spawn").Pool(4) as pool:
        desc = pool.map(describe, n.full_path, chunksize=16)
    dh, poses = np.stack([x[0] for x in desc]), np.stack([x[1] for x in desc])
    dist = np.concatenate([pairwise_full_8x8_distance(dh[i:i + 100], dh) for i in range(0, len(n), 100)]).astype(np.int16)
    dist = np.minimum(dist, dist.T)
    rho = max_pose_ncc(poses, poses)
    rho = np.maximum(rho, rho.T)
    iu = np.triu_indices(len(n), 1)
    fam, y = n.family_strict.to_numpy(), n.label.to_numpy()
    same, cls = fam[iu[0]] == fam[iu[1]], y[iu[0]] == y[iu[1]]
    dv, rv = dist[iu], rho[iu]
    fin = pd.read_csv(ROOT / "rebuild_v2/links_final.csv", low_memory=False)
    prim = fin[fin.reason.isin(["exact", "ncc64", "sift_registered"])]
    link = np.zeros((len(n), len(n)), bool)
    link[prim.ni, prim.nj] = link[prim.nj, prim.ni] = True
    direct = link[iu]
    rows = []
    for name, m in (("within family, directly linked", same & direct), ("within family, linked only through others", same & ~direct),
                    ("different families, same class", ~same & cls), ("different families, different class", ~cls)):
        q, r = np.percentile(dv[m], [5, 50, 95]), np.percentile(rv[m], [5, 50, 95])
        rows.append({"pairs": name, "n": int(m.sum()), "dHash p5": q[0], "dHash median": q[1], "dHash p95": q[2], "dHash<=5 %": round(100 * (dv[m] <= 5).mean(), 2),
                     "NCC p5": r[0], "NCC median": r[1], "NCC p95": r[2]})
    w = pd.DataFrame(rows).round(3)
    w.to_csv(ROOT / "analysis/within_family_distances.csv", index=False)
    print(w.to_string(index=False))

    node = d.md5.map({m: k for k, m in enumerate(n.md5)}).to_numpy()
    known = pd.read_csv(ROOT / "gate/controlled_pairs.csv").query("truth == 1")
    fp = pd.read_csv(ROOT / "diagnostics/corpus_fingerprints.csv", low_memory=False).drop_duplicates("md5").set_index("md5").stem_v1.reindex(n.md5).to_numpy()
    same_stem = (fp[:, None] == fp[None]) & (y[:, None] == y[None])
    graphs = {f"dHash<={t}": dist <= t for t in range(11)}
    graphs["Algorithm 1 as printed (<=5, or 6-10 with same filename stem)"] = (dist <= 5) | ((dist <= 10) & same_stem)
    graphs["final duplicate rule"] = link
    out = []
    for name, g in graphs.items():
        k, comp = connected_components(csr_matrix(g), directed=False)
        images = np.bincount(comp[node])
        row = {"rule": name, "families": k, "largest family (images)": int(images.max()), "% of images in largest": round(100 * images.max() / len(d), 1),
               "families with both classes": int((np.bincount(comp, weights=y) % np.bincount(comp) > 0).sum()), "cross-class pairs": int((g[iu] & ~cls).sum())}
        if name.startswith("dHash"):
            row["known copies found %"] = round(100 * (known.dhash <= int(name[7:])).mean(), 1)
        for s, col in SPLITS.items():
            tr, te = comp[node[(d[col] == "train").to_numpy()]], comp[node[(d[col] == "test").to_numpy()]]
            row[f"{s} test overlap %"] = round(100 * np.isin(te, tr).mean(), 1)
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(ROOT / "analysis/dhash_threshold_sensitivity.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
