#!/usr/bin/env python3
"""E4_v2: one exact or one altered copy per test image. Uses the E4 training code unchanged.

Saves for every run: training list and checksum, predictions, history, final weights. Finished runs are skipped.
"""

from __future__ import annotations

import argparse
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

DESIGN = ROOT / "audit/readonly_2026-12-16"
BLOCKS = {"unrelated": "unrelated_md5", "exact": "exact_md5", "altered": "altered_md5"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many runs (for testing)")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/e4v2")
    a = ap.parse_args()
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    pos, label = {m: k for k, m in enumerate(nodes.md5)}, nodes.label.to_numpy()
    images = e4.load_images(nodes)
    pairs, member = pd.read_csv(DESIGN / "C1_E4v2_pairs_manifest.csv"), pd.read_csv(DESIGN / "C2_E4v2_base_val_manifest.csv")
    for sub in ("training_lists", "predictions", "histories", "weights"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    built: list[torch.nn.Module] = []
    make = e4.make_model

    def keep_model(arch: str) -> torch.nn.Module:
        built[:] = [make(arch)]
        return built[0]

    e4.make_model = keep_model
    done = 0
    for (r, q), p in pairs.groupby(["rotation", "fold"]):
        m = member[(member.rotation == r) & (member.fold == q)]
        base, val = (m[m.part == s].md5.map(pos).to_numpy() for s in ("base", "val"))
        test = p.test_md5.map(pos).to_numpy()
        for seed in range(a.seeds):
            for cond, col in BLOCKS.items():
                name = f"resnet18_r{r}_f{q}_s{seed}_{cond}"
                if (a.out / f"predictions/{name}.csv").exists():
                    continue
                t0 = time.time()
                tr = np.r_[base, p[col].map(pos).to_numpy()]
                lst = a.out / f"training_lists/{name}.csv"
                pd.DataFrame({"order": range(len(tr)), "part": ["base"] * len(base) + ["block"] * len(p), "md5": nodes.md5[tr].to_numpy(), "label": label[tr]}).to_csv(lst, index=False)
                digest = hashlib.sha256(lst.read_bytes()).hexdigest()
                p_best, p_last, hist = e4.train("resnet18", images, label, tr, val, test, seed, a.epochs)
                torch.save(built[0].state_dict(), a.out / f"weights/{name}.pt")
                pd.DataFrame(hist).to_csv(a.out / f"histories/{name}.csv", index=False)
                pd.DataFrame({"rotation": r, "fold": q, "seed": seed, "condition": cond, "family": p.family, "test_md5": p.test_md5, "label": p.label, "alteration": p.alteration,
                              "p_last": p_last, "p_best": p_best, "training_list_sha256": digest}).to_csv(a.out / f"predictions/{name}.csv", index=False)
                print(f"{name} n={len(tr)} acc={((p_last > 0.5) == p.label).mean():.3f} {time.time() - t0:.0f}s", flush=True)
                done += 1
                if a.limit and done >= a.limit:
                    return


if __name__ == "__main__":
    main()
