#!/usr/bin/env python3
"""Build families with the frozen rule, then a fixed split and 5 family-grouped folds.

Writes only to rebuild_v2/. The v1 split is not modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gate_03_audit_splits import complete_link, reasons
from matching.families import assign_families, components

OUT = ROOT / "rebuild_v2"
QUOTAS = np.array([[3780, 3626], [541, 519], [1079, 1036]])  # train, val, test x (normal, fractured)


def main() -> None:
    d = pd.read_csv(ROOT.parent / "unified_zero_leakage_split/dataset_unified_zero_leakage_split.csv")
    nodes = d.drop_duplicates("md5")[["md5", "label", "full_path", "filename"]].reset_index(drop=True)
    pos = {m: k for k, m in enumerate(nodes.md5)}
    c = pd.read_csv(OUT / "candidate_pairs.csv", low_memory=False)
    c["ni"], c["nj"] = c.md5_a.map(pos), c.md5_b.map(pos)
    c["reason"] = reasons(c, 0.98, True)
    # Grouping only (Amendment 2): strong keypoint agreement without full registration, e.g. two views of one exam.
    c.loc[(c.reason == "") & (c.n_inliers >= 60) & (c.reg_ncc >= 0.60), "reason"] = "possible_same_exam"
    links = c[c.reason != ""].reset_index(drop=True)
    strict = links[~links.reason.isin(["lineage_plus_sift", "possible_same_exam"])]
    n = len(nodes)
    nodes["family_strict"] = components(n, map(tuple, strict[["ni", "nj"]].to_numpy()))
    nodes["family_v2"] = components(n, map(tuple, links[["ni", "nj"]].to_numpy()))
    links.to_csv(OUT / "links_final.csv", index=False)
    nodes.to_csv(OUT / "nodes.csv", index=False)
    size = nodes.family_strict.value_counts()
    within = int((size * (size - 1) // 2).sum())
    print(f"links {len(strict)} of {within} within-family pairs ({len(strict) / within:.1%}); reasons {links.reason.value_counts().to_dict()}")
    print("complete-link groups", len(np.unique(complete_link(n, strict[["ni", "nj"]].to_numpy(), nodes.family_strict.to_numpy()))),
          "components", nodes.family_strict.nunique())

    d["family_v2"] = d.md5.map(nodes.set_index("md5").family_v2)
    counts = pd.crosstab(d.family_v2, d.label).reindex(columns=[0, 1]).to_numpy()
    part, obj, msg = assign_families(counts, QUOTAS)
    d["split_v2"] = np.array(["train", "val", "test"])[part[d.family_v2]]
    tot, folds = counts.sum(0), []
    for k in range(5):
        folds.append((tot * (k + 1)) // 5 - (tot * k) // 5)
    fold, obj5, msg5 = assign_families(counts, np.array(folds))
    d["fold_v2"] = fold[d.family_v2]
    cols = ["image_id", "filename", "relative_path", "class", "label", "md5", "family_v2", "split_v2", "fold_v2"]
    d[cols].to_csv(OUT / "split_manifest_v2.csv", index=False)

    i, j = links.md5_a.to_numpy(), links.md5_b.to_numpy()
    for col in ("split_v2", "fold_v2"):
        m = d.groupby("md5")[col].agg(["nunique", "first"])
        assert (m["nunique"] == 1).all(), "identical files split"
        assert (m["first"][i].to_numpy() == m["first"][j].to_numpy()).all(), "linked files split"
        t = d.groupby([col, "class"]).size().unstack()
        t["families"], t["distinct_files"] = d.groupby(col).family_v2.nunique(), d.groupby(col).md5.nunique()
        t["largest_family"] = d.groupby(col).family_v2.agg(lambda s: s.value_counts().iloc[0])
        print(t.to_string())
    info = {"solver": "HiGHS via scipy.optimize.milp", "objective": "L1 deviation of family counts per size stratum and class",
            "split": [obj, msg], "folds": [obj5, msg5], "time_limit_s": 120, "families": int(len(counts))}
    (OUT / "solver.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
