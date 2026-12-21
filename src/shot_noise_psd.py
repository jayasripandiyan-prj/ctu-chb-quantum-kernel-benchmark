"""Exploratory shot-noise check (Section IV-F): negative eigenvalues of noisy training kernels.

Repeats the finite-shot analysis of analysis.py with the same random draws, once with the raw
symmetrized noisy training kernel and once after projecting only the training kernel onto the
positive semidefinite cone (negative eigenvalues set to zero); the test kernel is not transformed,
so this check does not determine how much of the AUC loss is due to indefiniteness.
Writes <out>/tables/shot_noise_psd_check.csv.

Usage (from the repository root, after src/run_all.py and src/features.py):
    python src/shot_noise_psd.py --out results
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nested           # noqa: E402
import qkern            # noqa: E402
import stats_utils as su  # noqa: E402


def noisy(K, shots, rng, sym):
    Kn = rng.binomial(shots, np.clip(K, 0, 1)) / shots
    if sym:
        Kn = np.triu(Kn, 1); Kn = Kn + Kn.T; np.fill_diagonal(Kn, 1.0)
    return Kn


def psd(K):
    w, V = np.linalg.eigh(K)
    return (V * np.clip(w, 0, None)) @ V.T


def run(out):
    warnings.filterwarnings("ignore")
    out = Path(out)
    feat = pd.read_parquet(out / "ctu_chb_features.parquet"); feat["record"] = feat.record.astype(str); feat = feat.set_index("record").sort_index()
    meta = pd.read_parquet(out / "ctu_chb_meta.parquet"); meta.index = meta.index.astype(str); meta = meta.loc[feat.index]
    FEATS = list(feat.columns); X = feat[FEATS].values; y = meta["acidemia_705"].values.astype(int)
    R = su.load(str(out / "runs"), "main")
    rows, neg = [], []
    for sd, d in R.items():
        fold = d["fold"]; logs = {(r["model"], r["fold"]): r for r in d["log"]}
        for m in ["zz", "ri"]:
            oof = {(sh, k): np.full(len(y), np.nan) for sh in [10000, 1000, 100] for k in ["raw", "psd"]}
            for f in range(5):
                tr, va = np.where(fold != f)[0], np.where(fold == f)[0]; r = logs[(m, f)]; Cc, s = r["params"]
                idx = [FEATS.index(q) for q in r["features"]]; P = nested.prep_fit(X[tr]); A, B = P(X[tr])[:, idx], P(X[va])[:, idx]
                fn = nested.STATE_FN[m]; Sa, Sb = fn(qkern.scale_angles(A, s)), fn(qkern.scale_angles(B, s))
                Ktr, Kva = qkern.fidelity_kernel(Sa, Sa), qkern.fidelity_kernel(Sb, Sa)
                for sh in [10000, 1000, 100]:
                    rng = np.random.default_rng(sd * 100 + f)   # same draws as analysis.py
                    Kt = noisy(Ktr, sh, rng, True); Kv = noisy(Kva, sh, rng, False)
                    w = np.linalg.eigvalsh(Kt); neg.append(dict(model=m, shots=sh, neg_mass=float(-w[w < 0].sum() / np.abs(w).sum())))
                    for k, KK in [("raw", Kt), ("psd", psd(Kt))]:
                        mdl = SVC(C=Cc, kernel="precomputed", class_weight="balanced", probability=True, random_state=sd).fit(KK, y[tr])
                        oof[(sh, k)][va] = mdl.predict_proba(Kv)[:, 1]
            for (sh, k), p in oof.items():
                rows.append(dict(seed=sd, model=m, shots=sh, variant=k, auc=su.fold_aucs(y, p, fold).mean()))
    T = pd.DataFrame(rows); N = pd.DataFrame(neg)
    (out / "tables").mkdir(parents=True, exist_ok=True); T.to_csv(out / "tables" / "shot_noise_psd_check.csv", index=False)
    return T.groupby(["model", "shots", "variant"]).auc.mean().unstack(), N.groupby(["model", "shots"]).neg_mass.mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    auc, neg = run(a.out); print(auc.round(3)); print(neg.round(4))
