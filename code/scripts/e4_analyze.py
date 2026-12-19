#!/usr/bin/env python3
"""Summarize E4: paired difference of each leakage condition from C0, with design- and family-level bootstrap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CONTROL = "C0_unrelated"


def bootstrap_gap(wide: pd.DataFrame, cond: str, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Accuracy gap in points. Resamples designs, then families within each design; seeds are averaged."""
    parts = []
    for _, g in wide.groupby("design"):
        f = g.assign(gap=g[cond] - g[CONTROL]).groupby("family").gap.agg(["sum", "size"]).to_numpy()
        parts.append(f)
    point = np.mean([p[:, 0].sum() / p[:, 1].sum() for p in parts])
    draws = np.empty(n_boot)
    for b in range(n_boot):
        vals = []
        for k in rng.integers(0, len(parts), len(parts)):
            s = parts[k][rng.integers(0, len(parts[k]), len(parts[k]))].sum(0)
            vals.append(s[0] / s[1])
        draws[b] = np.mean(vals)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return 100 * point, 100 * lo, 100 * hi


def main() -> None:
    files = [f for f in sorted((ROOT / "experiments/e4").glob("*.csv")) if not f.name.startswith("history_")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rng, rows, gaps = np.random.default_rng(0), [], []
    for arch, a in d.groupby("arch"):
        for p in ("p_best", "p_last"):
            a = a.assign(ok=((a[p] > 0.5) == a.label).astype(float))
            per = a.groupby(["condition", "design", "seed"])[[p, "label", "ok"]].apply(lambda g: pd.Series({
                "accuracy": g.ok.mean(), "balanced_accuracy": balanced_accuracy_score(g.label, g[p] > 0.5),
                "auroc": roc_auc_score(g.label, g[p])}))
            s = per.groupby("condition").agg(["mean", "std"])
            s.columns = ["_".join(c) for c in s.columns]
            rows.append(s.assign(arch=arch, epoch=p[2:], runs=per.groupby("condition").size()).reset_index())
            wide = a.pivot_table(index=["design", "family", "node"], columns="condition", values="ok", aggfunc="mean").dropna().reset_index()
            for c in sorted(set(a.condition) - {CONTROL}):
                gaps.append((arch, p[2:], c, wide.design.nunique(), *bootstrap_gap(wide, c, 2000, rng)))
    summary = pd.concat(rows)
    gap = pd.DataFrame(gaps, columns=["arch", "epoch", "condition", "designs", "gap_points", "lo", "hi"])
    summary.to_csv(ROOT / "experiments/e4_summary.csv", index=False)
    gap.to_csv(ROOT / "experiments/e4_gaps.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(gap.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
