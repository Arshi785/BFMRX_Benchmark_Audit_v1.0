#!/usr/bin/env python3
"""Integrity gate for E4_v2. Reports no accuracy. Exits with an error if any run is missing or inconsistent."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import e4_run_leakage_experiment as e4
from e4v2_run import BLOCKS, DESIGN


def verify(out: Path, epochs: int = 30, seeds: int = 2, only: tuple[int, int] | None = None) -> list[str]:
    """Return a list of problems; empty means every expected run is complete and reproducible."""
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    pos, label = {m: k for k, m in enumerate(nodes.md5)}, nodes.label.to_numpy()
    images = e4.load_images(nodes)
    pairs, member = pd.read_csv(DESIGN / "C1_E4v2_pairs_manifest.csv"), pd.read_csv(DESIGN / "C2_E4v2_base_val_manifest.csv")
    bad, expected, digests = [], set(), []
    for (r, q), p in pairs.groupby(["rotation", "fold"]):
        if only and (r, q) != only:
            continue
        base = member[(member.rotation == r) & (member.fold == q) & (member.part == "base")].md5.tolist()
        for seed in range(seeds):
            order = {}
            for cond, col in BLOCKS.items():
                name = f"resnet18_r{r}_f{q}_s{seed}_{cond}"
                expected.add(name)
                f = {k: out / k / f"{name}.{x}" for k, x in (("training_lists", "csv"), ("predictions", "csv"), ("histories", "csv"), ("weights", "pt"))}
                missing = [k for k, v in f.items() if not v.exists()]
                if missing:
                    bad.append(f"{name}: missing {missing}")
                    continue
                tl, pr, hi = (pd.read_csv(f[k]) for k in ("training_lists", "predictions", "histories"))
                order[cond] = tl.label.tolist()
                if tl.md5.tolist() != base + p[col].tolist():
                    bad.append(f"{name}: training list differs from the manifest")
                if set(pr.training_list_sha256) != {hashlib.sha256(f["training_lists"].read_bytes()).hexdigest()}:
                    bad.append(f"{name}: training list checksum differs")
                if pr.test_md5.tolist() != p.test_md5.tolist() or pr.label.tolist() != p.label.tolist():
                    bad.append(f"{name}: test list differs from the manifest")
                if len(hi) != epochs or not np.isfinite(hi.to_numpy()).all() or not pr[["p_last", "p_best"]].apply(lambda s: s.between(0, 1)).all().all():
                    bad.append(f"{name}: incomplete history or invalid values")
                model = e4.make_model("resnet18")
                model.load_state_dict(torch.load(f["weights"], map_location=e4.DEVICE, weights_only=True))
                gap = np.abs(e4.predict(model, images[p.test_md5.map(pos).to_numpy()]) - pr.p_last).max()
                if not gap < 1e-3:
                    bad.append(f"{name}: saved weights do not reproduce the predictions (max gap {gap:.4f})")
                digests.append((name, hashlib.sha256(f["weights"].read_bytes()).hexdigest()))
            if len(order) == 3 and not order["unrelated"] == order["exact"] == order["altered"]:
                bad.append(f"r{r} f{q} s{seed}: label order differs between conditions")
    extra = {x.stem for x in (out / "predictions").glob("*.csv")} - expected
    bad += [f"unexpected run {x}" for x in sorted(extra)]
    if len({d for _, d in digests}) != len(digests):
        bad.append("two runs have identical weights")
    pd.DataFrame(digests, columns=["run", "weights_sha256"]).to_csv(out / "weights_sha256.csv", index=False)
    print(f"checked {len(digests)} of {len(expected)} expected runs; problems: {len(bad)}")
    return bad


def main() -> None:
    out = ROOT / "experiments/e4v2"
    frozen = subprocess.run(["shasum", "-a", "256", "-c", str(out / "FROZEN_INPUTS_SHA256.txt")], cwd=ROOT, capture_output=True, text=True)
    bad = verify(out) + ([] if frozen.returncode == 0 else ["a frozen input changed:\n" + frozen.stdout])
    (out / "INTEGRITY.txt").write_text("PASS\n" if not bad else "FAIL\n" + "\n".join(bad) + "\n")
    if bad:
        sys.exit("\n".join(bad))


if __name__ == "__main__":
    main()
