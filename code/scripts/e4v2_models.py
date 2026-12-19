#!/usr/bin/env python3
"""E4_v2 repeated with MobileNetV3-Large and DenseNet-121 (experiments/e4v2_models/PROTOCOL.md).

Usage: e4v2_models.py run | check | analyze. Finished runs are skipped. Analysis refuses to start until the check passes.
Training code, image pairs and statistics are those of E4_v2, imported unchanged.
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
from e4v2_analyze import analyze
from e4v2_run import BLOCKS, DESIGN

ARCHS, ROTATION, SEEDS, EPOCHS = ("mobilenet_v3_large", "densenet121"), 0, 2, 30
KINDS = {"training_lists": "csv", "predictions": "csv", "histories": "csv", "weights": "pt"}


def plan() -> list[tuple[str, str, int, int, str, pd.DataFrame, list[str], list[str]]]:
    """Every expected run: name, architecture, fold, seed, condition, pairs, training files, validation files."""
    pairs, member = pd.read_csv(DESIGN / "C1_E4v2_pairs_manifest.csv"), pd.read_csv(DESIGN / "C2_E4v2_base_val_manifest.csv")
    out = []
    for arch in ARCHS:
        for seed in range(SEEDS):
            for q, p in pairs[pairs.rotation == ROTATION].groupby("fold"):
                m = member[(member.rotation == ROTATION) & (member.fold == q)]
                base, val = (m.md5[m.part == s].tolist() for s in ("base", "val"))
                out += [(f"{arch}_r{ROTATION}_f{q}_s{seed}_{c}", arch, q, seed, c, p, base + p[col].tolist(), val) for c, col in BLOCKS.items()]
    return out


def run(out: Path, epochs: int, limit: int) -> None:
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    pos, label, images = {m: k for k, m in enumerate(nodes.md5)}, nodes.label.to_numpy(), e4.load_images(nodes)
    for kind in KINDS:
        (out / kind).mkdir(parents=True, exist_ok=True)
    built: list[torch.nn.Module] = []
    make = e4.make_model

    def keep_model(arch: str) -> torch.nn.Module:
        built[:] = [make(arch)]
        return built[0]

    e4.make_model, done = keep_model, {a: 0 for a in ARCHS}
    for name, arch, q, seed, cond, p, train_md5, val_md5 in plan():
        if (out / f"predictions/{name}.csv").exists() or (limit and done[arch] >= limit):
            continue
        t0 = time.time()
        tr, va, te = (np.array([pos[m] for m in s]) for s in (train_md5, val_md5, p.test_md5))
        lst = out / f"training_lists/{name}.csv"
        pd.DataFrame({"md5": train_md5, "label": label[tr]}).to_csv(lst, index=False)
        p_best, p_last, hist = e4.train(arch, images, label, tr, va, te, seed, epochs)
        torch.save(built[0].state_dict(), out / f"weights/{name}.pt")
        pd.DataFrame(hist).to_csv(out / f"histories/{name}.csv", index=False)
        pd.DataFrame({"arch": arch, "rotation": ROTATION, "fold": q, "seed": seed, "condition": cond, "family": p.family, "test_md5": p.test_md5, "label": p.label, "alteration": p.alteration,
                      "p_last": p_last, "p_best": p_best, "training_list_sha256": hashlib.sha256(lst.read_bytes()).hexdigest()}).to_csv(out / f"predictions/{name}.csv", index=False)
        done[arch] += 1
        print(f"{name} saved {time.time() - t0:.0f}s", flush=True)


def check(out: Path, epochs: int) -> None:
    """Confirm every run is complete, uses the planned images, and is reproduced by its saved weights. Shows no accuracy."""
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    pos, images, bad, seen, order = {m: k for k, m in enumerate(nodes.md5)}, e4.load_images(nodes), [], set(), {}
    expected = plan()
    for name, arch, q, seed, cond, p, train_md5, _ in expected:
        f = {k: out / k / f"{name}.{x}" for k, x in KINDS.items()}
        if not all(v.exists() for v in f.values()):
            bad.append(f"{name}: missing files")
            continue
        tl, pr, hi = (pd.read_csv(f[k]) for k in ("training_lists", "predictions", "histories"))
        order.setdefault((arch, q, seed), set()).add(tuple(tl.label))
        model = e4.make_model(arch)
        model.load_state_dict(torch.load(f["weights"], map_location=e4.DEVICE, weights_only=True))
        gap = np.abs(e4.predict(model, images[np.array([pos[m] for m in p.test_md5])]) - pr.p_last).max()
        digest = hashlib.sha256(f["weights"].read_bytes()).hexdigest()
        tests = {"training list": tl.md5.tolist() == train_md5, "list checksum": set(pr.training_list_sha256) == {hashlib.sha256(f["training_lists"].read_bytes()).hexdigest()},
                 "test list": pr.test_md5.tolist() == p.test_md5.tolist() and pr.label.tolist() == p.label.tolist(), "history": len(hi) == epochs and bool(np.isfinite(hi.to_numpy()).all()),
                 "probabilities": bool(pr[["p_last", "p_best"]].apply(lambda s: s.between(0, 1)).all().all()), "weights reproduce predictions": bool(gap < 1e-3), "weights unique": digest not in seen}
        seen.add(digest)
        bad += [f"{name}: {k}" for k, ok in tests.items() if not ok]
    bad += [f"{k}: label order differs between conditions" for k, v in order.items() if len(v) > 1]
    bad += [f"unexpected run {x.stem}" for x in (out / "predictions").glob("*.csv") if x.stem not in {e[0] for e in expected}]
    (out / "INTEGRITY.txt").write_text("PASS\n" if not bad else "FAIL\n" + "\n".join(bad) + "\n")
    print(f"expected {len(expected)} runs; problems {len(bad)}", *bad[:20], sep="\n")


def report(out: Path) -> None:
    gate = out / "INTEGRITY.txt"
    if not gate.exists() or gate.read_text().strip() != "PASS":
        sys.exit("The check has not passed. Run 'check' and inspect the runs first.")
    d = pd.concat([pd.read_csv(f) for f in sorted((out / "predictions").glob("*.csv"))], ignore_index=True)
    t = pd.concat([analyze(g).assign(arch=a) for a, g in d.groupby("arch")], ignore_index=True)
    t.to_csv(out / "results.csv", index=False)
    print(t.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "check", "analyze"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=0, help="runs per architecture (for testing)")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/e4v2_models")
    a = ap.parse_args()
    if a.step == "run":
        run(a.out, a.epochs, a.limit)
    elif a.step == "check":
        check(a.out, a.epochs)
    else:
        report(a.out)


if __name__ == "__main__":
    main()
