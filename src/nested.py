
"""Fully nested cross-validation for the CTU-CHB quantum vs classical kernel study.

Everything fitted (imputation, scaling, feature reduction, hyperparameter search)
is fitted on training data only: inner splits for tuning, the outer training fold
for the final model of each outer fold."""
import numpy as np, pandas as pd, warnings
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import qkern
warnings.filterwarnings("ignore")
PI = np.pi

GRIDS = {
    # "intermediate" protocol grid (C tuned over two values, s >= pi/12)
    "intermediate": dict(C=[0.1, 1.0],  gamma=[0.01, 0.1, 1.0],                  s=[PI/12, PI/6]),
    # "old" grid of the initial protocol, C fixed at 1
    "old":     dict(C=[1.0],             gamma=[0.01, 0.03, 0.1, 0.3, 1.0],          s=[PI/12, PI/6, PI/3]),
    # first extended grid (s >= pi/96), widened afterwards because selections piled up at its bounds
    "first":   dict(C=[0.1, 1.0, 10.0],  gamma=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
                    s=[PI/96, PI/48, PI/24, PI/12, PI/6, PI/3]),
    # final extended grid used for all main results
    "ext":     dict(C=[0.1, 1.0, 10.0, 100.0],
                    gamma=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
                    s=[PI/768, PI/384, PI/192, PI/96, PI/48, PI/24, PI/12, PI/6, PI/3]),
}

def prep_fit(Xtr):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    return lambda X: sc.transform(imp.transform(X))

def mi_top4(Xs, y, seed):
    mi = mutual_info_classif(Xs, y, random_state=seed)   # default n_neighbors=3
    return np.argsort(mi)[-4:]

class Reducer:
    """Maps standardized 28-feature data to 4 inputs: 'mi' (MI top-4) or 'pca' (whitened PCA-4)."""
    def __init__(self, kind, seed): self.kind, self.seed = kind, seed
    def fit(self, Xs, y):
        if self.kind == "mi": self.idx = mi_top4(Xs, y, self.seed)
        elif self.kind == "pca": self.pca = PCA(4, whiten=True, random_state=self.seed).fit(Xs)
        elif self.kind == "all": self.idx = np.arange(Xs.shape[1])
        elif isinstance(self.kind, int): self.idx = np.array([self.kind])   # a single fixed feature
        return self
    def transform(self, Xs):
        return self.pca.transform(Xs) if self.kind == "pca" else Xs[:, self.idx]

STATE_FN = {"zz": qkern.zz_states, "ri": qkern.ri_states}

def _svc(C, seed, **kw):
    return SVC(C=C, class_weight="balanced", probability=True, random_state=seed, **kw)

def candidate_scores(model, Xtr4, ytr, Xva4, grid, seed, qopts=None):
    """Return {param_tuple: validation scores} for one split."""
    out = {}
    if model == "rbf":
        for C in grid["C"]:
            for g in grid["gamma"]:
                m = _svc(C, seed, kernel="rbf", gamma=g).fit(Xtr4, ytr)
                out[(C, g)] = m.predict_proba(Xva4)[:, 1]
    elif model in ("zz", "ri"):
        qopts = qopts or {}
        fn = STATE_FN[model]; Ks = {}
        for s in grid["s"]:
            Str = fn(qkern.scale_angles(Xtr4, s), **qopts); Sva = fn(qkern.scale_angles(Xva4, s), **qopts)
            Ks[s] = (qkern.fidelity_kernel(Str, Str), qkern.fidelity_kernel(Sva, Str))
        for C in grid["C"]:          # C outer, s inner: fixes the tie-breaking order of the grid search
            for s in grid["s"]:
                m = _svc(C, seed, kernel="precomputed").fit(Ks[s][0], ytr)
                out[(C, s)] = m.predict_proba(Ks[s][1])[:, 1]
    elif model == "lr":
        for C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Xtr4, ytr)
            out[(C,)] = m.predict_proba(Xva4)[:, 1]
    elif model == "rf":
        for leaf in [3, 10, 30]:
            m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, class_weight="balanced_subsample",
                                       random_state=seed, n_jobs=1).fit(Xtr4, ytr)
            out[(leaf,)] = m.predict_proba(Xva4)[:, 1]
    elif model == "hgb":
        for d in [1, 2, 3]:
            m = HistGradientBoostingClassifier(max_iter=200, max_depth=d, learning_rate=0.05,
                                               class_weight="balanced", random_state=seed).fit(Xtr4, ytr)
            out[(d,)] = m.predict_proba(Xva4)[:, 1]
    return out

def run_seed(X, y, seed, models, grid_name="ext", select="inside", C_mode="tuned", reducer="mi",
             qopts=None, n_outer=5, n_inner=5, feat_names=None):
    """One repeat of nested CV. select: 'inside' (refit selection in each inner split) or
    'outside' (select once on the outer training fold, reuse in inner splits).
    C_mode: 'tuned' (C in {0.1,1,10,100}), 'fixed' (C=1) or 'grid' (the C list of the named grid). Returns OOF dict and a per-fold log."""
    grid = dict(GRIDS[grid_name])
    if C_mode == "fixed": grid["C"] = [1.0]
    elif C_mode == "tuned": grid["C"] = [0.1, 1.0, 10.0, 100.0]     # 'grid' keeps the grid's own C list
    N = len(y)
    skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    fold = np.full(N, -1)
    for k, (_, va) in enumerate(skf.split(np.zeros(N), y)): fold[va] = k
    oof = {m: np.full(N, np.nan) for m in models}
    log = []
    for k in range(n_outer):
        tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
        ytr = y[tr]
        P = prep_fit(X[tr]); Xtr_s, Xva_s = P(X[tr]), P(X[va])
        R_outer = Reducer(reducer, seed).fit(Xtr_s, ytr)
        inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed + k)
        scores = {m: {} for m in models}
        for itr, iva in inner.split(Xtr_s, ytr):
            Pi = prep_fit(X[tr][itr]); Xi_tr, Xi_va = Pi(X[tr][itr]), Pi(X[tr][iva])
            if select == "inside":
                Ri = Reducer(reducer, seed).fit(Xi_tr, ytr[itr])
            else:
                Ri = R_outer
            A, B = Ri.transform(Xi_tr), Ri.transform(Xi_va)
            for m in models:
                for p, sc in candidate_scores(m, A, ytr[itr], B, grid, seed, qopts).items():
                    scores[m].setdefault(p, []).append(roc_auc_score(ytr[iva], sc))
        A, B = R_outer.transform(Xtr_s), R_outer.transform(Xva_s)
        feats = (list(np.array(feat_names)[R_outer.idx]) if (reducer == "mi" and feat_names is not None) else None)
        for m in models:
            best = max(scores[m], key=lambda p: np.mean(scores[m][p]))
            sub = dict(grid)
            if m == "rbf": sub = dict(C=[best[0]], gamma=[best[1]])
            elif m in ("zz", "ri"): sub = dict(C=[best[0]], s=[best[1]])
            pred = candidate_scores(m, A, ytr, B, sub, seed, qopts)
            oof[m][va] = pred[best]
            log.append(dict(seed=seed, fold=k, model=m, params=best, inner_auc=float(np.mean(scores[m][best])),
                            features=feats, all_inner={str(p): float(np.mean(v)) for p, v in scores[m].items()}))
    return oof, fold, log
