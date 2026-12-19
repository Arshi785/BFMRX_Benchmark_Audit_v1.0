#!/usr/bin/env python3
"""Analysis fixed in C_E4V2_PROTOCOL.md: family is the unit; bootstrap CI and sign-flip test; Holm for two primary tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TESTS = (("exact", "unrelated", "primary"), ("altered", "unrelated", "primary"), ("exact", "altered", "secondary"))


def compare(diff: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float, float, float]:
    """Mean family difference (points), 95% bootstrap CI and two-sided sign-flip p-value."""
    boot = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    flip = np.abs((rng.choice([-1.0, 1.0], (n, len(diff))) * diff).mean(1))
    p = (1 + (flip >= abs(diff.mean()) - 1e-12).sum()) / (n + 1)
    return 100 * diff.mean(), *(100 * np.percentile(boot, [2.5, 97.5])), p


def analyze(d: pd.DataFrame) -> pd.DataFrame:
    rng, rows = np.random.default_rng(2026), []
    views = {"last epoch": d.assign(v=((d.p_last > 0.5) == d.label).astype(float)), "best validation epoch": d.assign(v=((d.p_best > 0.5) == d.label).astype(float)),
             "clear alterations only": d[d.alteration == "clear"].assign(v=lambda x: ((x.p_last > 0.5) == x.label).astype(float)),
             "probability of true class": d.assign(v=np.where(d.label == 1, d.p_last, 1 - d.p_last))}
    for view, x in views.items():
        f = x.groupby(["family", "condition"]).v.mean().unstack()
        for a, b, kind in TESTS:
            rows.append((view, f"{a} - {b}", kind, len(f), 100 * f[a].mean(), 100 * f[b].mean(), *compare((f[a] - f[b]).to_numpy(), rng)))
    t = pd.DataFrame(rows, columns=["view", "comparison", "kind", "families", "first %", "second %", "difference", "lo", "hi", "p"])
    t["p_holm"] = np.nan
    for _, g in t[t.kind == "primary"].groupby("view"):
        s = g.p.sort_values()
        t.loc[s.index, "p_holm"] = np.maximum.accumulate(np.minimum(1, s.to_numpy() * np.arange(len(s), 0, -1)))
    return t


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments/e4v2"
    gate = out / "INTEGRITY.txt"
    if not gate.exists() or gate.read_text().strip() != "PASS":
        sys.exit("Integrity check has not passed. Run e4v2_verify.py and inspect the runs first.")
    d = pd.concat([pd.read_csv(f) for f in sorted((out / "predictions").glob("*.csv"))], ignore_index=True)
    runs = d.groupby(["rotation", "fold", "seed"]).condition.nunique()
    if len(runs) != 30 or (runs != 3).any():
        sys.exit(f"Incomplete: {int((runs == 3).sum())} of 30 matched sets finished. No interim analysis by design.")
    t = analyze(d)
    t.to_csv(out / "results.csv", index=False)
    d.assign(ok=(d.p_last > 0.5) == d.label).groupby(["rotation", "fold", "seed", "condition"]).ok.mean().unstack().to_csv(out / "per_run_accuracy.csv")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
