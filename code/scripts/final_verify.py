#!/usr/bin/env python3
"""Integrity gate for the 45 final runs. Prints no accuracy. Writes experiments/final/INTEGRITY.txt."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import e4_run_leakage_experiment as e4
from final_run import EPOCHS, OUT, ROOT, SEEDS, load_table, partitions


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    frozen = subprocess.run(["shasum", "-a", "256", "-c", str(OUT / "FROZEN_INPUTS_SHA256.txt")], cwd=ROOT, capture_output=True, text=True)
    bad = [] if frozen.returncode == 0 else ["a frozen input changed:\n" + frozen.stdout]
    t, nodes = load_table(), pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    images, digests, expected, gaps = e4.load_images(nodes), [], set(), []
    folder = t.relative_path.str.contains("not fractured", case=False)
    if not ((~folder).astype(int) == t.label).all():
        bad.append("label 1 is not always the fractured folder")
    parts = partitions(t)
    if not (sum((parts[f"cv{k}"] == "test").astype(int) for k in range(5)) == 1).all():
        bad.append("cross-validation folds do not test every image exactly once")
    for config, part in parts.items():
        lst = pd.read_csv(OUT / f"image_lists/{config}.csv")
        if lst.md5.tolist() != t.md5.tolist() or lst.part.tolist() != part.tolist() or lst.label.tolist() != t.label.tolist():
            bad.append(f"{config}: saved image list differs from the split")
        if config == "new" or config.startswith("cv"):
            for col in ("family_v2", "duplicate_family"):
                if (t.assign(part=part).groupby(col).part.nunique() > 1).any():
                    bad.append(f"{config}: a {col} is in more than one part")
        te = t[part == "test"]
        for seed in range(SEEDS):
            name = f"{config}_s{seed}"
            expected.add(name)
            f = {k: OUT / k / f"{name}.{x}" for k, x in (("predictions", "csv"), ("histories", "csv"), ("weights", "pt"))}
            if not all(p.exists() for p in f.values()):
                bad.append(f"{name}: missing files")
                continue
            pr, hi = pd.read_csv(f["predictions"]), pd.read_csv(f["histories"])
            same = all(pr[c].tolist() == te[c].tolist() for c in ("image_id", "md5", "label", "duplicate_family", "family_v2"))
            if not same or set(pr.config) != {config} or set(pr.seed) != {seed} or set(pr.image_list_sha256) != {sha(OUT / f"image_lists/{config}.csv")}:
                bad.append(f"{name}: test list or metadata differs")
                continue
            p = pr[["p_last", "p_best"]].to_numpy()
            if hi.epoch.tolist() != list(range(1, EPOCHS + 1)) or not np.isfinite(hi.to_numpy()).all() or not ((p >= 0) & (p <= 1)).all():
                bad.append(f"{name}: incomplete history or invalid values")
            model = e4.make_model("resnet18")
            model.load_state_dict(torch.load(f["weights"], map_location=e4.DEVICE, weights_only=True))
            gaps.append(float(np.abs(e4.predict(model, images[te.node.to_numpy()]) - pr.p_last).max()))
            if not gaps[-1] < 1e-3:
                bad.append(f"{name}: weights do not reproduce predictions (gap {gaps[-1]:.4f})")
            digests.append((name, sha(f["weights"])))
    extra = {x.stem for x in (OUT / "predictions").glob("*.csv")} - expected
    bad += [f"unexpected run {x}" for x in sorted(extra)]
    if len({d for _, d in digests}) != len(digests):
        bad.append("two runs have identical weights")
    pd.DataFrame(digests, columns=["run", "weights_sha256"]).to_csv(OUT / "weights_sha256.csv", index=False)
    (OUT / "INTEGRITY.txt").write_text("PASS\n" if not bad else "FAIL\n" + "\n".join(bad) + "\n")
    print(f"checked {len(digests)} of {len(expected)} runs; largest prediction gap {max(gaps):.1e}; problems: {len(bad)}")
    if bad:
        sys.exit("\n".join(bad))


if __name__ == "__main__":
    main()
