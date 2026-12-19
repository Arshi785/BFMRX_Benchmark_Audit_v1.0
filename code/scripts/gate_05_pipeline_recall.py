#!/usr/bin/env python3
"""Recall of the complete search on the 240 constructed copies: candidate screen first, then the link rule.

gate_01 applied the link rule to every constructed pair. The dataset search applies it only to candidates
(correlation >= 0.95 or >= 12 screen inliers). Filename candidates are not counted, because copies have no real filename.
Both image orders are tested, because the screen fits the first image to the second.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gate_01_controlled import cluster_ci
from rebuild_01_search_pairs import NCC_CANDIDATE, SCREEN_INLIERS, describe, screen_inliers


def screen(a: tuple, b: tuple, bf: cv2.BFMatcher, seed: int) -> int:
    cv2.setRNGSeed(seed)
    return max(screen_inliers(a[1], b[1], bf), screen_inliers(a[2], b[1], bf))


def main() -> None:
    old = pd.read_csv(ROOT / "diagnostics/controlled_benchmark/controlled_benchmark_results.csv")
    d = pd.read_csv(ROOT / "gate/controlled_pairs.csv").merge(old[["pair_tag", "path_a", "path_b"]], on="pair_tag", validate="1:1")
    d, bf = d[d.truth == 1].reset_index(drop=True), cv2.BFMatcher()
    assert len(d) == 240
    for k, r in d.iterrows():
        a, b = describe(r.path_a), describe(r.path_b)
        d.loc[k, "screen_ab"], d.loc[k, "screen_ba"] = screen(a, b, bf, k), screen(b, a, bf, k)
    rule = (d.ncc64 >= 0.98) | (d.sift == 1)
    out = []
    for name, s in (("screen a to b", d.screen_ab), ("screen b to a", d.screen_ba)):
        cand = (d.ncc64 >= NCC_CANDIDATE) | (s >= SCREEN_INLIERS)
        for what, hit in ((f"{name}: candidate", cand), (f"{name}: candidate and link rule", cand & rule)):
            lo, hi = cluster_ci(hit.to_numpy(), d.source_id.to_numpy())
            out.append({"test": what, "found": int(hit.sum()), "recall": round(100 * hit.mean(), 1), "ci_low": lo, "ci_high": hi,
                        **(100 * hit.groupby(d.category).mean()).round(0).astype(int).to_dict()})
    d["missed_by_search"] = ~(((d.ncc64 >= NCC_CANDIDATE) | (d.screen_ab >= SCREEN_INLIERS)) & rule)
    pd.DataFrame(out).to_csv(ROOT / "gate/pipeline_recall.csv", index=False)
    d.drop(columns=["path_a", "path_b"]).to_csv(ROOT / "gate/pipeline_pairs.csv", index=False)
    print("link rule alone:", int(rule.sum()), "of 240")
    print(pd.DataFrame(out).to_string(index=False))
    print(d[d.missed_by_search | ~rule][["pair_tag", "ncc64", "sift", "n_inliers", "screen_ab", "screen_ba"]].to_string(index=False))


if __name__ == "__main__":
    main()
