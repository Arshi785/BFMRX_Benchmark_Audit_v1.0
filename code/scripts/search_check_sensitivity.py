#!/usr/bin/env python3
"""Rescore saved predictions without the families touched by new links of the wider search. No training. Writes to search_check/."""

from __future__ import annotations

import numpy as np
import pandas as pd

from final_analyze import METRICS, load, metrics
from final_run import SEEDS
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "search_check"


def score(x: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    y, part = x.label.to_numpy(), x.config.to_numpy()
    return np.mean([metrics(y, p[:, s], part, np.ones(len(y))) for s in range(SEEDS)], axis=0)


def main() -> None:
    w = pd.read_csv(OUT / "wide_new_links.csv")
    man = pd.read_csv(OUT.parent / "rebuild_v2/split_manifest_v2.csv").set_index("image_id")
    dup = w[w.reason == "sift_registered"]
    sets = {"all": set(), "without duplicate-link families": set(dup.family_v2_a) | set(dup.family_v2_b),
            "without all new-link families": set(w.family_v2_a) | set(w.family_v2_b)}
    rows = []
    for group in ("cv", "new"):
        x, p = load(group, "p_last")
        fam = man.family_v2.loc[x.image_id].to_numpy()
        for name, out in sets.items():
            keep = ~np.isin(fam, list(out))
            rows.append(dict(evaluation=group, scored=name, images=int(keep.sum()), **dict(zip(METRICS, (score(x[keep], p[keep]) * 100).round(2)))))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sensitivity.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
