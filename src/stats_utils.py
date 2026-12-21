
"""Metrics and statistics for the nested-CV outputs."""
import numpy as np, pandas as pd, pickle, glob, os
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from scipy import stats

def sens_at_spec(y, p, spec=0.90):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= 1 - spec + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0

def rank_within_fold(p, fold):
    r = np.empty_like(p, dtype=float)
    for k in np.unique(fold):
        m = fold == k
        r[m] = stats.rankdata(p[m]) / m.sum()
    return r

def metrics(y, p, fold):
    per = [roc_auc_score(y[fold == k], p[fold == k]) for k in np.unique(fold)]
    perpr = [average_precision_score(y[fold == k], p[fold == k]) for k in np.unique(fold)]
    return dict(auc_pooled=roc_auc_score(y, p), auc_fold=float(np.mean(per)), auc_fold_sd=float(np.std(per, ddof=1)),
                auc_rank=roc_auc_score(y, rank_within_fold(p, fold)), pr_auc=average_precision_score(y, p),
                pr_auc_fold=float(np.mean(perpr)), brier=brier_score_loss(y, p), sens90=sens_at_spec(y, p))

def load(runs_dir, name):
    out = {}
    for f in sorted(glob.glob(os.path.join(runs_dir, f"{name}_s*.pkl"))):
        d = pickle.load(open(f, "rb")); out[d["seed"]] = d
    return out

def fold_aucs(y, p, fold):
    return np.array([roc_auc_score(y[fold == k], p[fold == k]) for k in range(int(fold.max()) + 1)])

def nb_corrected(diffs, n_train, n_test):
    """Nadeau-Bengio corrected repeated-CV t-test on per-fold differences (r*k values)."""
    d = np.asarray(diffs); J = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * v)
    t = m / se; p = 2 * stats.t.sf(abs(t), J - 1)
    ci = (m - stats.t.ppf(0.975, J - 1) * se, m + stats.t.ppf(0.975, J - 1) * se)
    ci90 = (m - stats.t.ppf(0.95, J - 1) * se, m + stats.t.ppf(0.95, J - 1) * se)
    return dict(mean=m, se=se, t=t, p=p, ci_lo=ci[0], ci_hi=ci[1], ci90_lo=ci90[0], ci90_hi=ci90[1])

def boot_auc(y, preds, pairs, n_boot=5000, seed=42):
    """Patient-level bootstrap (stratified by outcome) of AUCs and paired differences on fixed predictions."""
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    names = list(preds); A = {m: [] for m in names}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for m in names: A[m].append(roc_auc_score(y[idx], preds[m][idx]))
    A = {m: np.array(v) for m, v in A.items()}
    res = {}
    for m in names:
        res[m] = dict(est=roc_auc_score(y, preds[m]), lo=np.percentile(A[m], 2.5), hi=np.percentile(A[m], 97.5))
    for a, b in pairs:
        d = A[a] - A[b]
        res[f"{a}-{b}"] = dict(est=roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b]),
                                lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                                lo90=np.percentile(d, 5), hi90=np.percentile(d, 95))
    return res, A
