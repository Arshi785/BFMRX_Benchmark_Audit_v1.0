#!/usr/bin/env python3
"""E4: controlled effect of exact and transformed copies on test performance.

Usage: e4_run_leakage_experiment.py --arch resnet18 --designs 5 --seeds 3 --epochs 30
Resumable: finished (arch, design, seed, condition) runs are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from matching.leakage_design import build_design

ImageFile.LOAD_TRUNCATED_IMAGES = True
CONDITIONS = ("C0_unrelated", "C1_exact", "C2_transformed", "C4_mixed")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def load_images(nodes: pd.DataFrame, size: int = 128) -> torch.Tensor:
    cache = ROOT / f"experiments/images_{size}.npy"
    if not cache.exists():
        np.save(cache, np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
                                 for p in nodes.full_path]))
    return torch.from_numpy(np.load(cache)).permute(0, 3, 1, 2)


def make_model(arch: str) -> nn.Module:
    if arch == "resnet18":
        m = tvm.resnet18(weights="DEFAULT")
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights="DEFAULT")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    elif arch == "densenet121":
        m = tvm.densenet121(weights="DEFAULT")
        m.classifier = nn.Linear(m.classifier.in_features, 2)
    else:
        raise ValueError(arch)
    return m.to(DEVICE)


def to_input(x: torch.Tensor) -> torch.Tensor:
    return (x.to(DEVICE).float() / 255 - MEAN) / STD


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return np.concatenate([torch.softmax(model(to_input(x[i:i + 256])), 1)[:, 1].cpu().numpy() for i in range(0, len(x), 256)])


def train(arch: str, images: torch.Tensor, label: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray,
          seed: int, epochs: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Return test probabilities at the best validation AUROC and at the last epoch, plus the history."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = make_model(arch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y, tr_t = torch.from_numpy(label).long(), torch.from_numpy(tr)
    best, p_best, hist = -1.0, np.empty(0), []
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = tr_t[torch.randperm(len(tr_t), generator=gen)]
        for i in range(0, len(order) - 1, 64):
            idx = order[i:i + 64]
            if len(idx) < 2:
                continue
            x = to_input(images[idx])
            flip = (torch.rand(len(idx), generator=gen) < 0.5).to(DEVICE)
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            loss = nn.functional.cross_entropy(model(x), y[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        auc = roc_auc_score(label[va], predict(model, images[va]))
        p_last = predict(model, images[te])
        hist.append({"epoch": ep, "train_loss": total / len(order), "val_auroc": auc})
        if auc > best:
            best, p_best = auc, p_last
    return p_best, p_last, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--designs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    links = pd.read_csv(ROOT / "rebuild_v2/links_final.csv")
    links = links[links.reason.isin(["ncc64", "sift_registered"]) & (links.class_a == links.class_b)][["ni", "nj"]].to_numpy()
    images, label, family = load_images(nodes), nodes.label.to_numpy(), nodes.family_v2.to_numpy()
    out = ROOT / "experiments/e4"
    out.mkdir(parents=True, exist_ok=True)
    for k in range(a.designs):
        d = build_design(family, label, links, k)
        print(f"design {k}: base={len(d.base)} val={len(d.val)} test=block={len(d.test)} "
              f"test families={len(set(family[d.test]))} family-only donors={d.n_family_only}", flush=True)
        for seed in range(a.seeds):
            for cond in CONDITIONS:
                f = out / f"{a.arch}_d{k}_s{seed}_{cond}.csv"
                if f.exists():
                    continue
                t0 = time.time()
                tr = np.r_[d.base, d.block(cond, k)]
                p_best, p_last, hist = train(a.arch, images, label, tr, d.val, d.test, seed, a.epochs)
                pd.DataFrame(hist).to_csv(out / f"history_{f.name}", index=False)
                pd.DataFrame({"arch": a.arch, "design": k, "seed": seed, "condition": cond, "node": d.test,
                              "family": family[d.test], "label": label[d.test], "p_best": p_best, "p_last": p_last}).to_csv(f, index=False)
                acc = ((p_best > 0.5) == label[d.test]).mean()
                print(f"  {f.stem}: acc={acc:.3f} last={((p_last > .5) == label[d.test]).mean():.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
