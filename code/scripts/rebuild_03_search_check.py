#!/usr/bin/env python3
"""Repeat the duplicate search, then search again with a wider screen (search_check/PROTOCOL.md). Writes only to search_check/."""

from __future__ import annotations

import sys
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import rebuild_01_search_pairs as first
from gate_03_audit_splits import SPLITS, reasons
from matching.families import components

OUT = ROOT / "search_check"
RATIO, MIN_INLIERS, MIN_SHARE = 0.80, 10, 0.40
DUPLICATE = ["exact", "ncc64", "sift_registered"]


def agree(a: tuple | None, b: tuple | None, matcher: cv2.BFMatcher) -> bool:
    if a is None or b is None:
        return False
    good = [p[0] for p in matcher.knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return False
    model, mask = cv2.estimateAffine2D(a[0][[m.queryIdx for m in good]], b[0][[m.trainIdx for m in good]], ransacReprojThreshold=5)
    return model is not None and int(mask.sum()) >= MIN_INLIERS and float(mask.mean()) >= MIN_SHARE


def init_wide(plain: list, mirrored: list) -> None:
    cv2.setNumThreads(1)
    globals().update(PLAIN=plain, MIRRORED=mirrored, BF=cv2.BFMatcher())


def wide_row(i: int) -> list[tuple[int, int]]:
    cv2.setRNGSeed(i)
    return [(i, j) for j in range(i + 1, len(PLAIN))
            if agree(PLAIN[i], PLAIN[j], BF) or agree(MIRRORED[i], PLAIN[j], BF) or agree(PLAIN[j], PLAIN[i], BF) or agree(MIRRORED[j], PLAIN[i], BF)]


def label(c: pd.DataFrame) -> pd.DataFrame:
    """Same link reasons as rebuild_02_split.py."""
    c = c.copy()
    c["reason"] = reasons(c, 0.98, True)
    c.loc[(c.reason == "") & (c.n_inliers >= 60) & (c.reg_ncc >= 0.60), "reason"] = "possible_same_exam"
    return c


def wide(uniq: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    t0, n, ctx = time.time(), len(uniq), get_context("spawn")
    with ctx.Pool(first.WORKERS) as pool:
        desc = pool.map(first.describe, uniq.full_path, chunksize=16)
    with ctx.Pool(first.WORKERS, init_wide, ([d[1] for d in desc], [d[2] for d in desc])) as pool:
        hits = {h for rows in pool.imap_unordered(wide_row, range(n), chunksize=8) for h in rows}
    new = sorted(hits - set(zip(base.i, base.j)))
    print(f"wide screen: {len(hits)} pairs, {len(new)} new, {time.time() - t0:.0f}s", flush=True)
    with ctx.Pool(first.WORKERS) as pool:
        rows = list(pool.imap_unordered(first.verify, [(i, j, uniq.full_path[i], uniq.full_path[j]) for i, j in new], chunksize=32))
    out = pd.DataFrame(rows, columns=["i", "j", *first.KEEP]).sort_values(["i", "j"])
    rho = np.load(OUT / "ncc64_unique.npy", mmap_mode="r")
    out["ncc64"], out["screen_inliers"] = [float(rho[i, j]) for i, j in zip(out.i, out.j)], 0
    for side, col in (("a", "i"), ("b", "j")):
        for f in ("image_id", "md5", "class", "filename", "stem_v2"):
            out[f"{f}_{side}"] = uniq.loc[out[col], f].to_numpy()
    out.to_csv(OUT / "wide_new_candidates.csv", index=False)
    print(f"checked {len(out)} new pairs, {time.time() - t0:.0f}s", flush=True)
    return out


def affected(links: pd.DataFrame, d: pd.DataFrame, col: str, part: str) -> int:
    """Images of `part` that are in training or directly linked to a training image."""
    train = set(d.md5[d[col] == "train"])
    touch = train | set(links.md5_a[links.md5_b.isin(train)]) | set(links.md5_b[links.md5_a.isin(train)])
    return int(d.md5[d[col] == part].isin(touch).sum())


def report(repeat: pd.DataFrame, new: pd.DataFrame, uniq: pd.DataFrame) -> None:
    old = label(pd.read_csv(ROOT / "rebuild_v2/candidate_pairs.csv", low_memory=False))
    man = pd.read_csv(ROOT / "rebuild_v2/split_manifest_v2.csv")
    d = pd.read_csv(ROOT.parent / "unified_zero_leakage_split/dataset_unified_zero_leakage_split.csv")
    d["split_v2"] = man.split_v2
    rep, extra = label(repeat), label(new)
    both = pd.concat([rep, extra], ignore_index=True)
    key = lambda c: set(zip(c.md5_a, c.md5_b, c.reason))
    print("== Stage 1: repeat")
    print("candidates old", len(old), "repeat", len(rep), "in one only", len(set(zip(old.md5_a, old.md5_b)) ^ set(zip(rep.md5_a, rep.md5_b))))
    diff = key(old[old.reason != ""]) ^ key(rep[rep.reason != ""])
    print("links that differ in presence or reason:", len(diff))
    pd.DataFrame(sorted(diff), columns=["md5_a", "md5_b", "reason"]).to_csv(OUT / "repeat_differences.csv", index=False)
    part = man.drop_duplicates("md5").set_index("md5")
    for name, c in (("first search", old), ("repeat", rep), ("repeat + wide", both)):
        dup, every = c[c.reason.isin(DUPLICATE)], c[c.reason != ""]
        count = [components(len(uniq), x[["i", "j"]].to_numpy()).max() + 1 for x in (dup, every)]
        print(f"== {name}: reasons {every.reason.value_counts().to_dict()}; families {count[0]}, units {count[1]}; cross-class duplicate links {int((dup.class_a != dup.class_b).sum())}")
        for kind, x in (("duplicate", dup), ("grouping only", every[~every.reason.isin(DUPLICATE)])):
            print(f"   {kind} links crossing:", {col: int((part[col].loc[x.md5_a].to_numpy() != part[col].loc[x.md5_b].to_numpy()).sum()) for col in ("split_v2", "fold_v2")})
        print("   affected images:", {f"{s}_{p}": affected(dup, d, col, p) for s, col in {**SPLITS, "new": "split_v2"}.items() for p in ("test", "val")})
    fresh = extra[extra.reason != ""]
    fresh.assign(**{f"{c}_{s}": part[c].loc[fresh[f"md5_{s}"]].to_numpy() for c in ("split_v2", "fold_v2", "family_v2") for s in "ab"}).to_csv(OUT / "wide_new_links.csv", index=False)
    print("== Stage 2 new links:", fresh.reason.value_counts().to_dict())


def main() -> None:
    OUT.mkdir(exist_ok=True)
    first.OUT = OUT
    uniq = first.load_unique()
    if "--limit" in sys.argv:  # quick test on a few files
        k = int(sys.argv[sys.argv.index("--limit") + 1])
        uniq = uniq.sample(k, random_state=1).sort_index().reset_index(drop=True)
        first.load_unique = lambda: uniq
    if not (OUT / "candidate_pairs.csv").exists():
        first.main()
    repeat = pd.read_csv(OUT / "candidate_pairs.csv", low_memory=False)
    done = OUT / "wide_new_candidates.csv"
    new = pd.read_csv(done, low_memory=False) if done.exists() else wide(uniq, repeat)
    report(repeat, new, uniq)


if __name__ == "__main__":
    main()
