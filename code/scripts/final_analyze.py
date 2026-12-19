#!/usr/bin/env python3
"""Final results as fixed in experiments/final/PROTOCOL.md and ANALYSIS_NOTES.md. Refuses to run before the integrity gate passes."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from final_run import OUT, SEEDS, load_table

N_BOOT = 2000
METRICS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "auroc", "auroc_pooled"]


def weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """AUROC with integer weights (ties count one half)."""
    _, g = np.unique(p, return_inverse=True)
    pos, neg = np.bincount(g, w * (y == 1)), np.bincount(g, w * (y == 0))
    below = np.cumsum(neg) - neg
    return float((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))


def metrics(y: np.ndarray, p: np.ndarray, part: np.ndarray, w: np.ndarray, auc: bool = True) -> list[float]:
    ok = (p > 0.5) == y
    sens, spec = np.average(ok[y == 1], weights=w[y == 1]), np.average(ok[y == 0], weights=w[y == 0])
    by = [weighted_auc(y[part == k], p[part == k], w[part == k]) for k in np.unique(part)]
    return [np.average(ok, weights=w), (sens + spec) / 2, sens, spec, float(np.mean(by)), weighted_auc(y, p, w)]


def load(group: str, col: str) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per test image and a matrix of probabilities, seeds in columns."""
    configs = [f"cv{k}" for k in range(5)] if group == "cv" else [group]
    d = pd.concat([pd.read_csv(OUT / f"predictions/{c}_s{s}.csv") for c in configs for s in range(SEEDS)], ignore_index=True)
    wide = d.pivot(index=["image_id", "label", "duplicate_family", "config"], columns="seed", values=col).reset_index()
    return wide, wide[list(range(SEEDS))].to_numpy()


def summarize(group: str, col: str, rng: np.random.Generator) -> list[dict]:
    x, p = load(group, col)
    y, part = x.label.to_numpy(), x.config.to_numpy()
    _, fam = np.unique(x.duplicate_family, return_inverse=True)
    n = fam.max() + 1
    per = np.array([metrics(y, p[:, s], part, np.ones(len(y))) for s in range(SEEDS)])
    boot = np.empty((N_BOOT, len(METRICS)))
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[fam].astype(float)
        boot[b] = np.mean([metrics(y, p[:, s], part, w) for s in range(SEEDS)], axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return [dict(evaluation=group, checkpoint=col, metric=m, images=len(y), families=n, mean=per[:, i].mean(), sd=per[:, i].std(ddof=1), lo=lo[i], hi=hi[i],
                 majority_baseline=max(y.mean(), 1 - y.mean())) for i, m in enumerate(METRICS)]


def by_size(group: str, size: pd.Series, rng: np.random.Generator) -> list[dict]:
    """Last-epoch accuracy by family size, and the average of family accuracies."""
    x, p = load(group, "p_last")
    ok = ((p > 0.5) == x.label.to_numpy()[:, None]).astype(float)
    f = pd.DataFrame(ok).groupby(x.duplicate_family.to_numpy()).agg(["sum"]).droplevel(1, axis=1)
    cnt, sz, rows = x.groupby("duplicate_family").size(), size.reindex(f.index), []
    for name, keep in (("1", sz == 1), ("2-10", sz.between(2, 10)), (">10", sz > 10), ("all", sz > 0)):
        s, c = f[keep].to_numpy(), cnt[keep].to_numpy()
        if not len(c):
            continue
        take = rng.integers(0, len(c), (10000, len(c)))
        for kind, per, boot in (("image accuracy", s.sum(0) / c.sum(), s.mean(1)[take].sum(1) / c[take].sum(1)),
                                ("family-averaged accuracy", (s / c[:, None]).mean(0), (s.mean(1) / c)[take].mean(1))):
            rows.append(dict(evaluation=group, family_size=name, measure=kind, families=len(c), images=int(c.sum()), mean=per.mean(), sd=per.std(ddof=1),
                             lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
    return rows


def main() -> None:
    if not (OUT / "INTEGRITY.txt").exists() or (OUT / "INTEGRITY.txt").read_text().strip() != "PASS":
        sys.exit("Integrity check has not passed.")
    size = load_table().groupby("duplicate_family").size()
    rng = np.random.default_rng(2026)
    main_rows = [r for c in ("p_last", "p_best") for g in ("cv", "new", "original", "literature", "naive") for r in summarize(g, c, rng)]
    r = pd.DataFrame(main_rows)
    r.to_csv(OUT / "results.csv", index=False)
    s = pd.DataFrame(by_size("cv", size, rng) + by_size("new", size, rng))
    s.to_csv(OUT / "results_by_family_size.csv", index=False)
    per = []
    for c in [f"cv{k}" for k in range(5)] + ["new", "original", "literature", "naive"]:
        for q in range(SEEDS):
            d = pd.read_csv(OUT / f"predictions/{c}_s{q}.csv")
            per.append(dict(config=c, seed=q, images=len(d), accuracy_last=((d.p_last > 0.5) == d.label).mean(), accuracy_best=((d.p_best > 0.5) == d.label).mean()))
    pd.DataFrame(per).to_csv(OUT / "per_run_accuracy.csv", index=False)
    print((r.set_index(["checkpoint", "evaluation", "images", "families", "metric"])[["mean", "sd", "lo", "hi", "majority_baseline"]] * 100).round(1).to_string())
    print((s.set_index(["evaluation", "family_size", "measure", "families", "images"]) * 100).round(1).to_string())
    print((pd.DataFrame(per).groupby("config").accuracy_last.agg(["mean", "std", "min", "max"]) * 100).round(1).to_string())


if __name__ == "__main__":
    main()
