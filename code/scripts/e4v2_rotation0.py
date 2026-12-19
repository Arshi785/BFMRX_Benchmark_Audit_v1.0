#!/usr/bin/env python3
"""ResNet-18 limited to rotation 0, for a like-for-like view beside the two extra models (planned in experiments/e4v2_models/PROTOCOL.md)."""

from __future__ import annotations

import pandas as pd

from e4v2_analyze import ROOT, analyze

src, out = ROOT / "experiments/e4v2", ROOT / "experiments/e4v2_models"
assert (src / "INTEGRITY.txt").read_text().strip() == "PASS"
d = pd.concat([pd.read_csv(f) for f in sorted((src / "predictions").glob("*.csv"))], ignore_index=True)
d = d[d.rotation == 0]
assert d.groupby(["fold", "seed"]).condition.nunique().tolist() == [3] * 10
t = analyze(d)
t.to_csv(out / "resnet18_rotation0.csv", index=False)
print(t.round(3).to_string(index=False))
