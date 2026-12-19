#!/usr/bin/env python3
"""Final evaluation (experiments/final/PROTOCOL.md). Uses the E4 training code unchanged. Finished runs are skipped."""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import e4_run_leakage_experiment as e4

OUT, EPOCHS, SEEDS = ROOT / "experiments/final", 30, 5
COLUMNS = {"new": "split_v2", "literature": "new_split", "original": "original_split", "naive": "exact_leakfree_split"}


def load_table() -> pd.DataFrame:
    """One row per image (10,581), with node index, label, families and every partition."""
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    d = pd.read_csv(ROOT.parent / "unified_zero_leakage_split/dataset_unified_zero_leakage_split.csv")
    v = pd.read_csv(ROOT / "rebuild_v2/split_manifest_v2.csv")
    assert (d.md5 == v.md5).all() and (d.relative_path == v.relative_path).all() and len(d) == 10581
    t = v[["image_id", "relative_path", "md5", "label", "family_v2", "split_v2", "fold_v2"]].copy()
    for c in ("new_split", "original_split", "exact_leakfree_split"):
        t[c] = d[c]
    node = {m: k for k, m in enumerate(nodes.md5)}
    t["node"] = t.md5.map(node)
    t["duplicate_family"] = nodes.family_strict.to_numpy()[t.node]
    assert (nodes.label.to_numpy()[t.node] == t.label).all()
    return t


def partitions(t: pd.DataFrame) -> dict[str, pd.Series]:
    """Configuration name -> train/val/test label per image."""
    out = {k: t[c] for k, c in COLUMNS.items()}
    for k in range(5):
        rng = np.random.default_rng([2026, k])
        rest, part = t[t.fold_v2 != k], pd.Series("train", index=t.index)
        part[t.fold_v2 == k] = "test"
        major = rest.groupby("family_v2").label.mean().round()
        for c in (0, 1):
            goal, got = 0.12 * (rest.label == c).sum(), 0
            for f in rng.permutation(major[major == c].index):
                size = int((rest.family_v2 == f).sum())
                if got + size <= goal * 1.05:
                    part[t.family_v2 == f] = "val"
                    got += size
        out[f"cv{k}"] = part
    return out


def main() -> None:
    t, nodes = load_table(), pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    images, label = e4.load_images(nodes), nodes.label.to_numpy()
    for sub in ("image_lists", "predictions", "histories", "weights"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    built: list[torch.nn.Module] = []
    make = e4.make_model

    def keep_model(arch: str) -> torch.nn.Module:
        built[:] = [make(arch)]
        return built[0]

    e4.make_model = keep_model
    for config, part in partitions(t).items():
        sizes = part.value_counts()
        shared = len(set(t.family_v2[part == "test"]) & set(t.family_v2[part == "train"]))
        print(f"{config}: {sizes.to_dict()} units shared by train and test: {shared}", flush=True)
        if config == "new" or config.startswith("cv"):
            assert shared == 0 and not set(t.family_v2[part == "val"]) & set(t.family_v2[part != "val"])
        lst = OUT / f"image_lists/{config}.csv"
        t.assign(part=part)[["image_id", "md5", "label", "part"]].to_csv(lst, index=False)
        digest = hashlib.sha256(lst.read_bytes()).hexdigest()
        if "--check" in sys.argv:
            continue
        tr, va, te = (t.node[part == s].to_numpy() for s in ("train", "val", "test"))
        for seed in range(SEEDS):
            name = f"{config}_s{seed}"
            if (OUT / f"predictions/{name}.csv").exists():
                continue
            t0 = time.time()
            p_best, p_last, hist = e4.train("resnet18", images, label, tr, va, te, seed, EPOCHS)
            torch.save(built[0].state_dict(), OUT / f"weights/{name}.pt")
            pd.DataFrame(hist).to_csv(OUT / f"histories/{name}.csv", index=False)
            t[part == "test"][["image_id", "md5", "label", "duplicate_family", "family_v2"]].assign(
                config=config, seed=seed, p_last=p_last, p_best=p_best, image_list_sha256=digest).to_csv(OUT / f"predictions/{name}.csv", index=False)
            print(f"  {name} saved {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
