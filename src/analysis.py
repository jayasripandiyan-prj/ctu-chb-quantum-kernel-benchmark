"""Tables and statistics of the paper, computed from the saved nested-CV runs.

Usage (from the repository root, after src/run_all.py):
    python src/analysis.py --out results
Writes CSV tables to <out>/tables/ and returns a context dict used by figures.py and numbercheck.py.
"""
import argparse
import glob
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nested        # noqa: E402
import qkern         # noqa: E402
import stats_utils as su  # noqa: E402

PI = np.pi
S_NAMES = ["pi/768", "pi/384", "pi/192", "pi/96", "pi/48", "pi/24", "pi/12", "pi/6", "pi/3"]


def holm(p):
    """Holm step-down adjustment; adjusted values are capped at exactly 1."""
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (len(p) - i) * p[idx]); adj[idx] = min(1.0, run)
    return adj


def run(out):
    out = Path(out); runs = out / "runs"; tab = out / "tables"; tab.mkdir(parents=True, exist_ok=True)
    C = {}
    feat = pd.read_parquet(out / "ctu_chb_features.parquet"); feat["record"] = feat.record.astype(str); feat = feat.set_index("record").sort_index()
    meta = pd.read_parquet(out / "ctu_chb_meta.parquet"); meta.index = meta.index.astype(str); meta = meta.loc[feat.index]
    FEATS = list(feat.columns); X = feat[FEATS].values
    y705 = meta["acidemia_705"].values.astype(int); y715 = meta["acidemia_715"].values.astype(int)
    C.update(feat=feat, meta=meta, FEATS=FEATS, X=X, y705=y705, y715=y715)

    names = sorted(set(os.path.basename(f).rsplit("_s", 1)[0] for f in glob.glob(str(runs / "*.pkl"))))
    R = {n: su.load(str(runs), n) for n in names}; C["R"] = R

    # ---- metrics per configuration, model and repeat (Table II) ----
    rows = []
    for n, dd in R.items():
        for sd, d in dd.items():
            yy = y715 if d["y"] == "715" else y705
            for m, p in d["oof"].items():
                rows.append(dict(config=n, seed=sd, model=m, **su.metrics(yy, p, d["fold"])))
    ALL = pd.DataFrame(rows); ALL.to_csv(tab / "all_metrics_per_repeat.csv", index=False)
    S = ALL.groupby(["config", "model"]).agg(
        auc_fold=("auc_fold", "mean"), auc_fold_sd=("auc_fold", "std"), auc_fold_min=("auc_fold", "min"),
        auc_fold_max=("auc_fold", "max"), auc_fold_median=("auc_fold", "median"), auc_pooled=("auc_pooled", "mean"),
        auc_pooled_sd=("auc_pooled", "std"), auc_rank=("auc_rank", "mean"), pr_auc=("pr_auc", "mean"),
        brier=("brier", "mean"), sens90=("sens90", "mean")).reset_index()
    S.to_csv(tab / "summary_by_config.csv", index=False); C.update(ALL=ALL, S=S)

    # ---- paired tests, estimand 1: per-fold ROC-AUC differences (Nadeau-Bengio corrected) ----
    def fold_mat(dd, m):
        return np.concatenate([su.fold_aucs(y705, d["oof"][m], d["fold"]) for sd, d in sorted(dd.items())])
    FA = {m: fold_mat(R["main"], m) for m in ["rbf", "zz", "ri", "lr", "rf", "hgb"]}; FA["fhrsd"] = fold_mat(R["fhrsd"], "lr")
    pairs = [("rbf", "ri"), ("rbf", "zz"), ("ri", "zz"), ("lr", "rbf"), ("lr", "ri"), ("lr", "zz"),
             ("rbf", "fhrsd"), ("ri", "fhrsd"), ("zz", "fhrsd"), ("lr", "fhrsd")]
    rows = []
    for a, b in pairs:
        dl = FA[a] - FA[b]; r = su.nb_corrected(dl, n_train=0.8, n_test=0.2)
        rows.append(dict(pair=f"{a}-{b}", **{k: r[k] for k in ["mean", "se", "p", "ci_lo", "ci_hi", "ci90_lo", "ci90_hi"]},
                         tost_equiv_0p03=bool(r["ci90_lo"] > -0.03 and r["ci90_hi"] < 0.03),
                         folds_a_better=int((dl > 0).sum()), repeats_a_better=int((dl.reshape(10, 5).mean(1) > 0).sum())))
    NB = pd.DataFrame(rows); NB["p_holm"] = np.nan
    NB.loc[:2, "p_holm"] = holm(NB.p[:3]); NB.loc[3:, "p_holm"] = holm(NB.p[3:])
    NB.to_csv(tab / "nb_corrected_tests.csv", index=False); C.update(FA=FA, NB=NB)

    # ---- estimand 2: ROC-AUC of predictions averaged over the 10 repeats, record-level bootstrap ----
    def avgpred(cfg, m):
        return np.mean([d["oof"][m] for d in R[cfg].values()], axis=0)
    preds = {m: avgpred("main", m) for m in ["rbf", "zz", "ri", "lr", "rf", "hgb"]}; preds["fhrsd"] = avgpred("fhrsd", "lr")
    res, _ = su.boot_auc(y705, preds, [("rbf", "ri"), ("rbf", "zz"), ("ri", "zz"), ("lr", "rbf"), ("lr", "ri"), ("lr", "zz"), ("rbf", "fhrsd")],
                         n_boot=5000, seed=42)
    B = pd.DataFrame(res).T
    B["tost_equiv_0p03"] = [(r.lo90 > -0.03 and r.hi90 < 0.03) if "-" in k else None for k, r in B.iterrows()]
    B.to_csv(tab / "bootstrap_main.csv"); C.update(preds=preds, B=B, avgpred=avgpred)

    # ---- selected hyperparameters and features (main protocol) ----
    L = pd.DataFrame([r for d in R["main"].values() for r in d["log"]]); C["L"] = L
    sv = nested.GRIDS["ext"]["s"]; C["sv"] = sv
    sel = []
    for m in ["zz", "ri", "rbf"]:
        sub = L[L.model == m]
        for p in sub.params:
            sel.append(dict(model=m, C=p[0], param=p[1]))
    SEL = pd.DataFrame(sel); SEL.to_csv(tab / "selected_hyperparameters_main.csv", index=False); C["SEL"] = SEL
    Lf = pd.DataFrame([r for d in R["main_first"].values() for r in d["log"]]); C["Lf"] = Lf
    first_min = nested.GRIDS["first"]["s"][0]
    C["first_grid_zz_at_lower_bound"] = int(sum(abs(p[1] - first_min) < 1e-12 for p in Lf[Lf.model == "zz"].params))
    C["first_grid_ri_at_lower_bound"] = int(sum(abs(p[1] - first_min) < 1e-12 for p in Lf[Lf.model == "ri"].params))
    fc = Counter(f for fs in L[L.model == "rbf"].features for f in fs)
    C["feature_counts"] = fc; C["n_distinct_sets"] = len(set(tuple(sorted(f)) for f in L[L.model == "rbf"].features))
    pd.Series(fc).sort_values(ascending=False).to_csv(tab / "mi_feature_selection_counts.csv", header=["outer_folds"])

    # ---- factorial ablation and differences in differences ----
    R["abl_inside_tuned_ext"] = R["main"]
    rows = []
    for sl in ["outside", "inside"]:
        for cm in ["fixed", "tuned"]:
            for g in ["old", "ext"]:
                for sd, d in R[f"abl_{sl}_{cm}_{g}"].items():
                    for m in ["rbf", "zz", "ri"]:
                        rows.append(dict(select=sl, C=cm, grid=g, seed=sd, model=m,
                                         auc_fold=su.fold_aucs(y705, d["oof"][m], d["fold"]).mean(), auc_pooled=roc_auc_score(y705, d["oof"][m])))
    AB = pd.DataFrame(rows); AB.to_csv(tab / "ablation_per_repeat.csv", index=False); C["AB"] = AB

    def did_boot(A_, B_, a, b, n_boot=5000, seed=42):
        pA = {m: avgpred(A_, m) for m in (a, b)}; pB = {m: avgpred(B_, m) for m in (a, b)}
        rng = np.random.RandomState(seed); pos, neg = np.where(y705 == 1)[0], np.where(y705 == 0)[0]; o = []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); yy = y705[idx]
            o.append((roc_auc_score(yy, pA[a][idx]) - roc_auc_score(yy, pA[b][idx])) - (roc_auc_score(yy, pB[a][idx]) - roc_auc_score(yy, pB[b][idx])))
        est = (roc_auc_score(y705, pA[a]) - roc_auc_score(y705, pA[b])) - (roc_auc_score(y705, pB[a]) - roc_auc_score(y705, pB[b]))
        return est, np.percentile(o, 2.5), np.percentile(o, 97.5)

    def did_seed(A_, B_, a, b):
        fa = lambda c, m, sd: su.fold_aucs(y705, R[c][sd]["oof"][m], R[c][sd]["fold"]).mean()
        dd = np.array([(fa(A_, a, sd) - fa(A_, b, sd)) - (fa(B_, a, sd) - fa(B_, b, sd)) for sd in sorted(R[A_])])
        return dd.mean(), dd.std(ddof=1), int((dd > 0).sum()), stats.ttest_1samp(dd, 0).pvalue

    rows = []
    for A_, B_ in [("proto_initial", "main"), ("proto_initial", "proto_intermediate"), ("abl_outside_fixed_old", "abl_outside_fixed_ext"),
                   ("abl_inside_tuned_old", "main"), ("abl_outside_fixed_old", "abl_inside_fixed_old")]:
        for a, b in [("rbf", "ri"), ("rbf", "zz")]:
            e, lo, hi = did_boot(A_, B_, a, b); m_, s_, n_, p_ = did_seed(A_, B_, a, b)
            rows.append(dict(contrast=f"{A_} vs {B_}", pair=f"{a}-{b}", boot_est=e, boot_lo=lo, boot_hi=hi,
                             seed_mean=m_, seed_sd=s_, seeds_pos=n_, seed_t_p=p_))
    DID = pd.DataFrame(rows); DID.to_csv(tab / "did_tests.csv", index=False); C["DID"] = DID

    # ---- kernel statistics on all recordings, 4 most often selected features ----
    F4 = ["fhr_std", "fhr_missing_frac", "fhr_decel_frac", "fhr_longest_gap_min"]
    Xs = nested.prep_fit(X)(X)[:, [FEATS.index(f) for f in F4]]; yy = np.where(y705 == 1, 1.0, -1.0)
    C["Xs"] = Xs

    def kstats(K):
        n = len(K); off = K[~np.eye(n, dtype=bool)]; H = np.eye(n) - 1 / n; Kc = H @ K @ H; Y = np.outer(yy, yy)
        ev = np.linalg.eigvalsh(K / n)[::-1]
        return dict(off_mean=off.mean(), off_sd=off.std(), ckta=(Kc * Y).sum() / np.sqrt((Kc * Kc).sum() * (Y * Y).sum()),
                    eff_rank=ev.sum() ** 2 / (ev ** 2).sum())
    rows = []
    for s in sv:
        A = qkern.scale_angles(Xs, s)
        for nm, fn in [("ZZ", qkern.zz_states), ("RI", qkern.ri_states)]:
            St = fn(A); rows.append(dict(kernel=nm, param=s, **kstats(qkern.fidelity_kernel(St, St))))
    for g in nested.GRIDS["ext"]["gamma"]:
        rows.append(dict(kernel="RBF", param=g, **kstats(rbf_kernel(Xs, gamma=g))))
    KS = pd.DataFrame(rows); KS.to_csv(tab / "kernel_stats.csv", index=False); C["KS"] = KS

    # ---- statistics of the kernel actually selected in each outer fold (training data of that fold) ----
    rows = []
    for sd, d in R["main"].items():
        fold = d["fold"]
        for r in d["log"]:
            if r["model"] not in ("zz", "ri", "rbf"):
                continue
            tr = np.where(fold != r["fold"])[0]; idx = [FEATS.index(f) for f in r["features"]]
            A = nested.prep_fit(X[tr])(X[tr])[:, idx]; Cc, par = r["params"]
            if r["model"] == "rbf":
                K = rbf_kernel(A, gamma=par)
            else:
                St = nested.STATE_FN[r["model"]](qkern.scale_angles(A, par)); K = qkern.fidelity_kernel(St, St)
            off = K[~np.eye(len(K), dtype=bool)]
            rows.append(dict(seed=sd, fold=r["fold"], model=r["model"], C=Cc, param=par, off_mean=off.mean(), off_sd=off.std(), off_min=off.min()))
    SK = pd.DataFrame(rows); SK.to_csv(tab / "selected_kernel_stats_main.csv", index=False); C["SK"] = SK

    # ---- inner-loop ROC-AUC versus bandwidth ----
    curves = []
    for m in ["zz", "ri", "rbf"]:
        for _, r in L[L.model == m].iterrows():
            for p, v in r["all_inner"].items():
                c_, s_ = eval(p); curves.append(dict(model=m, seed=r.seed, fold=r.fold, C=c_, s=s_, inner_auc=v))
    CU = pd.DataFrame(curves); CU.to_csv(tab / "inner_auc_grid.csv", index=False)
    C["best_over_C"] = CU.groupby(["model", "seed", "fold", "s"]).inner_auc.max().groupby(["model", "s"]).mean().unstack(0)

    # ---- finite-shot sensitivity with the noiseless selections held fixed ----
    def noisy(K, shots, rng, sym):
        if shots is None:
            return K
        Kn = rng.binomial(shots, np.clip(K, 0, 1)) / shots
        if sym:
            Kn = np.triu(Kn, 1); Kn = Kn + Kn.T; np.fill_diagonal(Kn, 1.0)
        return Kn
    SH = [None, 10000, 1000, 100]; rows = []
    for sd, d in R["main"].items():
        fold = d["fold"]; logs = {(r["model"], r["fold"]): r for r in d["log"]}
        for m in ["zz", "ri"]:
            oofs = {sh: np.full(len(y705), np.nan) for sh in SH}
            for k in range(5):
                tr, va = np.where(fold != k)[0], np.where(fold == k)[0]; r = logs[(m, k)]; Cc, s = r["params"]
                idx = [FEATS.index(f) for f in r["features"]]; Pk = nested.prep_fit(X[tr]); A, Bv = Pk(X[tr])[:, idx], Pk(X[va])[:, idx]
                fn = nested.STATE_FN[m]; Sa, Sb = fn(qkern.scale_angles(A, s)), fn(qkern.scale_angles(Bv, s))
                Ktr, Kva = qkern.fidelity_kernel(Sa, Sa), qkern.fidelity_kernel(Sb, Sa)
                for sh in SH:
                    rng = np.random.default_rng(sd * 100 + k)
                    mdl = SVC(C=Cc, kernel="precomputed", class_weight="balanced", probability=True, random_state=sd).fit(noisy(Ktr, sh, rng, True), y705[tr])
                    oofs[sh][va] = mdl.predict_proba(noisy(Kva, sh, rng, False))[:, 1]
            for sh in SH:
                rows.append(dict(seed=sd, model=m, shots=("exact" if sh is None else str(sh)), **su.metrics(y705, oofs[sh], fold)))
    SN = pd.DataFrame(rows); SN.to_csv(tab / "shot_noise.csv", index=False); C["SN"] = SN

    # ---- calibration ----
    rows = []; rel = {}
    for m in ["rbf", "zz", "ri", "lr", "rf", "hgb"]:
        sl, ci = [], []
        for d in R["main"].values():
            p = np.clip(d["oof"][m], 1e-4, 1 - 1e-4); lg = np.log(p / (1 - p))
            sl.append(LogisticRegression(C=1e6).fit(lg[:, None], y705).coef_[0, 0]); ci.append(p.mean() - y705.mean())
        rows.append(dict(model=m, cal_slope=np.mean(sl), cal_slope_min=np.min(sl), cal_slope_max=np.max(sl), mean_pred_minus_prev=np.mean(ci)))
        pa = avgpred("main", m); q = np.quantile(pa, [0, .2, .4, .6, .8, 1]); b = np.clip(np.searchsorted(q, pa, side="right") - 1, 0, 4)
        rel[m] = pd.DataFrame(dict(pred=[pa[b == i].mean() for i in range(5)], obs=[y705[b == i].mean() for i in range(5)], n=[int((b == i).sum()) for i in range(5)]))
        rel[m].to_csv(tab / f"reliability_{m}.csv", index=False)
    CAL = pd.DataFrame(rows); CAL.to_csv(tab / "calibration.csv", index=False); C.update(CAL=CAL, rel=rel)

    # ---- signal-source subgroups ----
    rt = meta["Rec. type"].values; rows = []
    for code, lab in [("1", "ultrasound"), ("2", "scalp ECG"), ("12", "ultrasound then scalp ECG")]:
        mk = rt == code
        for m in ["rbf", "zz", "ri", "lr"]:
            a = [roc_auc_score(y705[mk], d["oof"][m][mk]) for d in R["main"].values()]
            rows.append(dict(source=lab, n=int(mk.sum()), pos=int(y705[mk].sum()), model=m, auc_mean=np.mean(a), auc_min=np.min(a), auc_max=np.max(a)))
    SUB = pd.DataFrame(rows); SUB.to_csv(tab / "signal_source_subgroups.csv", index=False); C["SUB"] = SUB
    C["rate_by_source"] = {c: float(y705[rt == c].mean()) for c in ["1", "2", "12"]}
    C["missing_by_source"] = feat.groupby(rt)["fhr_missing_frac"].median().to_dict()
    return C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    run(a.out); print("tables written to", Path(a.out) / "tables")
