#!/usr/bin/env python3
"""Every number used in Results, calculated from saved data. Writes manuscript/results_facts.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from final_analyze import load
from final_run import COLUMNS, SEEDS, load_table, partitions

N_BOOT = 10000


def overlap(t: pd.DataFrame, links: pd.DataFrame, pixel: pd.Series) -> dict:
    """Evaluation images with the same file, the same pixels or a directly linked copy in training."""
    out = {}
    e = links[["ni", "nj"]].to_numpy()
    for name, col in COLUMNS.items():
        tr = t[col] == "train"
        exact = np.zeros(t.node.max() + 1, bool)
        exact[t.node[tr]] = True
        direct = exact.copy()
        direct[e[exact[e[:, 1]], 0]] = True
        direct[e[exact[e[:, 0]], 1]] = True
        out[name] = {}
        for part in ("test", "val"):
            m = t[col] == part
            out[name][part] = dict(n=int(m.sum()), exact=int(exact[t.node[m]].sum()), copy=int(direct[t.node[m]].sum()), fractured=int(t.label[m].sum()),
                                   pixel=int((pixel[m].isin(set(pixel[tr].dropna())) | exact[t.node[m]]).sum()), families=int(t.duplicate_family[m].nunique()))
        out[name]["train"] = dict(n=int(tr.sum()), fractured=int(t.label[tr].sum()))
    return out


def family_boot(value: np.ndarray, fam: np.ndarray, rng: np.random.Generator) -> list[float]:
    """Image-level mean in percent with a 95% CI from resampled families."""
    g = pd.DataFrame({"v": value, "f": fam}).groupby("f").v.agg(["sum", "size"]).to_numpy()
    b = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(1)
    return [100 * value.mean(), *(100 * np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]))]


def same_images(rng: np.random.Generator) -> dict:
    """Test images of a leaky split, scored by its own model and by the cross-validation model that never saw their family."""
    cv, p = load("cv", "p_last")
    c = pd.DataFrame((p > 0.5) == cv.label.to_numpy()[:, None]).set_index(cv.image_id).astype(float)
    out = {}
    for g in ("literature", "original"):
        x, q = load(g, "p_last")
        own, other = ((q > 0.5) == x.label.to_numpy()[:, None]).astype(float), c.loc[x.image_id].to_numpy()
        fam = x.duplicate_family.to_numpy()
        out[g] = dict(images=len(x), families=len(set(fam)), own=100 * own.mean(), own_sd=100 * own.mean(0).std(ddof=1), cv=family_boot(other.mean(1), fam, rng),
                      cv_sd=100 * other.mean(0).std(ddof=1), diff=family_boot((own - other).mean(1), fam, rng))
    return out


def without_copy(t: pd.DataFrame, links: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Accuracy of the two leaky models on test images with and without a detected copy in training."""
    cv, p = load("cv", "p_last")
    clean = pd.DataFrame((p > 0.5) == cv.label.to_numpy()[:, None]).set_index(cv.image_id).astype(float)
    e, x_, out = links[["ni", "nj"]].to_numpy(), t.set_index("image_id"), {}
    for g in ("literature", "original"):
        exact = np.zeros(t.node.max() + 1, bool)
        exact[t.node[t[COLUMNS[g]] == "train"]] = True
        linked = exact.copy()
        linked[e[exact[e[:, 1]], 0]] = True
        linked[e[exact[e[:, 0]], 1]] = True
        x, q = load(g, "p_last")
        ok, has = ((q > 0.5) == x.label.to_numpy()[:, None]).astype(float), linked[x_.loc[x.image_id].node.to_numpy()]
        out[g] = {}
        for name, m in (("copy", has), ("none", ~has)):
            fam = x.duplicate_family[m].to_numpy()
            out[g][name] = dict(images=int(m.sum()), families=len(set(fam)), fractured=int(x.label[m].sum()), errors=int((1 - ok[m]).sum()),
                                own=family_boot(ok[m].mean(1), fam, rng), clean=100 * clean.loc[x.image_id[m]].to_numpy().mean())
    return out


def precision_f1() -> dict:
    out = {}
    for g in ("original", "literature", "naive", "new", "cv"):
        x, p = load(g, "p_last")
        y, h = x.label.to_numpy()[:, None] == 1, p > 0.5
        tp = (h & y).sum(0)
        pr, f1 = tp / h.sum(0), 2 * tp / (h.sum(0) + y.sum())
        out[g] = dict(precision=[100 * pr.mean(), 100 * pr.std(ddof=1)], f1=[100 * f1.mean(), 100 * f1.std(ddof=1)])
    return out


def e4v2(rng: np.random.Generator) -> dict:
    d = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "experiments/e4v2/predictions").glob("*.csv"))], ignore_index=True)
    f = d.assign(ok=((d.p_last > 0.5) == d.label).astype(float)).groupby(["family", "condition"]).ok.mean().unstack()
    r = pd.read_csv(ROOT / "experiments/e4v2/results.csv")
    out = {k: family_boot(f[k].to_numpy(), f.index.to_numpy(), rng) for k in ("unrelated", "altered", "exact")}
    for k in r[r["view"] == "last epoch"].itertuples():
        out[k.comparison] = [k.difference, k.lo, k.hi]
    assert abs(out["altered"][0] - out["unrelated"][0] - out["altered - unrelated"][0]) < 1e-9
    base = pd.read_csv(ROOT / "audit/readonly_2026-12-16/C2_E4v2_base_val_manifest.csv").query("part == 'base'").groupby(["rotation", "fold"]).size()
    return out | {"families": len(f), "runs": int(d.groupby(["rotation", "fold", "seed", "condition"]).ngroups), "base": [int(base.min()), int(base.max())]}


def main() -> None:
    t, rng = load_table(), np.random.default_rng(2026)
    links = pd.read_csv(ROOT / "rebuild_v2/links_final.csv", low_memory=False)
    strict = links[links.reason.isin(["exact", "ncc64", "sift_registered"])]
    fp = pd.read_csv(ROOT / "diagnostics/corpus_fingerprints.csv", low_memory=False)
    pixel = t.md5.map(fp.drop_duplicates("md5").set_index("md5").strict_pixel_sha256_bt601).replace("DECODE_ERROR", np.nan)  # truncated files have no strict hash
    ov = overlap(t, strict, pixel)
    a = pd.read_csv(ROOT / "gate/split_audit.csv").set_index("rule").loc["ncc>=0.98 or sift"]
    for k, s in (("original", "original"), ("literature", "literature_reconstructed"), ("naive", "naive")):
        assert ov[k]["test"]["copy"] == a[f"{s}_test_direct"] and ov[k]["val"]["copy"] == a[f"{s}_val_direct"]
    assert all(ov["new"][p][k] == 0 for p in ("test", "val") for k in ("exact", "copy", "pixel"))
    part = partitions(t)
    size = t.groupby("duplicate_family").size()
    facts = dict(images=len(t), files=t.md5.nunique(), families=t.duplicate_family.nunique(), units=t.family_v2.nunique(), fractured=int(t.label.sum()),
                 single_families=int((size == 1).sum()), large_families=int((size > 10).sum()), large_images=int(size[size > 10].sum()), largest=int(size.max()),
                 overlap=ov, same_images=same_images(rng), precision_f1=precision_f1(), e4v2=e4v2(rng), without_copy=without_copy(t, strict, np.random.default_rng(7)),
                 cv_sizes={s: [int(min((part[f"cv{k}"] == s).sum() for k in range(5))), int(max((part[f"cv{k}"] == s).sum() for k in range(5)))] for s in ("train", "val", "test")})
    (ROOT / "manuscript/results_facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=None))


if __name__ == "__main__":
    main()
