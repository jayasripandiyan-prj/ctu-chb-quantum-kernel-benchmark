"""Run every nested cross-validation configuration of the paper (10 repeats each, split seeds 42-51).

Usage (from the repository root):
    python src/run_all.py --out results --jobs 2

Each (configuration, seed) is saved to <out>/runs/<name>_s<seed>.pkl; finished runs are skipped,
so an interrupted run resumes where it stopped.
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nested  # noqa: E402
import qkern   # noqa: E402

SEEDS = list(range(42, 52))
Q = ["rbf", "zz", "ri"]
CONFIGS = {
    "main":       dict(models=Q + ["lr", "rf", "hgb"]),                 # extended grid, selection inside, C tuned
    "pca":        dict(models=Q, reducer="pca"),                        # PCA-4 instead of MI top-4
    "all28":      dict(models=["lr", "rf", "hgb", "rbf"], reducer="all"),
    "fhrsd":      dict(models=["lr"], reducer="fhr_std"),                # single feature, resolved below
    "y715":       dict(models=Q + ["lr"], y="715"),                      # pH < 7.15 outcome
    "zz_reps2":   dict(models=["zz"], qopts={"reps": 2}),
    "ri_reps2":   dict(models=["ri"], qopts={"reps": 2}),
    "ri_full":    dict(models=["ri"], qopts={"pairs": qkern.ZZ_PAIRS}),
    "main_first": dict(models=Q, grid_name="first", C_mode="grid"),      # first extended grid, s >= pi/96
    "proto_intermediate": dict(models=Q, grid_name="intermediate", C_mode="grid", select="inside"),
    "proto_initial":      dict(models=Q, grid_name="old", C_mode="grid", select="outside"),
}
for sel in ["inside", "outside"]:                                       # 2x2x2 protocol ablation
    for cm in ["fixed", "tuned"]:
        for g in ["old", "ext"]:
            if (sel, cm, g) != ("inside", "tuned", "ext"):              # that cell is "main"
                CONFIGS[f"abl_{sel}_{cm}_{g}"] = dict(models=Q, select=sel, C_mode=cm, grid_name=g)


def load_data(out):
    feat = pd.read_parquet(out / "ctu_chb_features.parquet")
    feat["record"] = feat.record.astype(str); feat = feat.set_index("record").sort_index()
    meta = pd.read_parquet(out / "ctu_chb_meta.parquet"); meta.index = meta.index.astype(str); meta = meta.loc[feat.index]
    feats = list(feat.columns)
    Y = {"705": meta["acidemia_705"].values.astype(int), "715": meta["acidemia_715"].values.astype(int)}
    return feat[feats].values, Y, feats


def job(out, name, seed):
    path = out / "runs" / f"{name}_s{seed}.pkl"
    if path.exists():
        return name, seed, "cached"
    X, Y, feats = load_data(out)
    cfg = dict(CONFIGS[name]); yk = cfg.pop("y", "705"); models = cfg.pop("models")
    if cfg.get("reducer") == "fhr_std":
        cfg["reducer"] = feats.index("fhr_std")
    t = time.time()
    oof, fold, log = nested.run_seed(X, Y[yk], seed, models, feat_names=feats, **cfg)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(name=name, seed=seed, y=yk, oof=oof, fold=fold, log=log), f)
    os.replace(tmp, path)
    return name, seed, round(time.time() - t)


def run(out="results", jobs=2):
    """Run every configuration for seeds 42-51; finished runs already in <out>/runs are skipped."""
    out = Path(out); (out / "runs").mkdir(parents=True, exist_ok=True)
    order = ["main", "pca", "all28", "fhrsd", "y715"] + [k for k in CONFIGS if k.startswith("abl_")] + \
            ["zz_reps2", "ri_reps2", "ri_full", "main_first", "proto_intermediate", "proto_initial"]
    todo = [(n, s) for n in order for s in SEEDS]
    t0 = time.time(); done = 0
    for r in Parallel(n_jobs=jobs, return_as="generator")(delayed(job)(out, n, s) for n, s in todo):
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"{done}/{len(todo)} runs finished ({time.time() - t0:.0f} s)", flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    run(a.out, a.jobs)
