"""Check the numbers stated in the manuscript against values recomputed by analysis.run().

Each row: the claim, the value printed in the paper, the recomputed value, and whether they
agree to the paper's rounding. Usage: python src/numbercheck.py --out results
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nested  # noqa: E402


def claims(C):
    S, NB, B, SEL, SK, KS, SN, AB, DID = C["S"], C["NB"], C["B"], C["SEL"], C["SK"], C["KS"], C["SN"], C["AB"], C["DID"]
    g = lambda cfg, m, col="auc_fold": S[(S.config == cfg) & (S.model == m)][col].iloc[0]
    sv = nested.GRIDS["ext"]["s"]; PI = np.pi
    cnt = lambda m, s: int(sum(abs(p - s) < 1e-12 for p in SEL[SEL.model == m].param))
    ge = lambda m, s: int(sum(p >= s - 1e-12 for p in SEL[SEL.model == m].param))
    sn = lambda m, sh: SN[(SN.model == m) & (SN.shots == sh)].auc_fold.mean()
    ab = AB.groupby(["select", "C", "grid", "model"]).auc_fold.mean()
    r = []
    add = lambda name, paper, val, dec=3: r.append(dict(claim=name, paper=paper, recomputed=round(float(val), dec + 2),
                                                        match=bool(round(float(val), dec) == paper)))
    # Table II / abstract
    for m, v in [("rbf", .768), ("zz", .769), ("ri", .765), ("lr", .781), ("rf", .764), ("hgb", .751)]:
        add(f"main per-fold ROC-AUC {m}", v, g("main", m))
    add("FHR SD alone per-fold ROC-AUC", .778, g("fhrsd", "lr"))
    add("all-28 RF per-fold ROC-AUC", .802, g("all28", "rf"))
    add("all-28 RF pooled ROC-AUC", .769, g("all28", "rf", "auc_pooled"))
    # sensitivity at 90% specificity (percent, integer)
    sens = lambda cfg, ms: [100 * g(cfg, m, "sens90") for m in ms]
    mi = sens("main", ["rbf", "zz", "ri", "lr", "rf", "hgb"]); pc = sens("pca", ["rbf", "zz", "ri"])
    add("sens@90 MI 4-feature models min %", 39, min(mi), 0); add("sens@90 MI 4-feature models max %", 43, max(mi), 0)
    add("sens@90 PCA kernels min %", 45, min(pc), 0); add("sens@90 PCA kernels max %", 48, max(pc), 0)
    add("sens@90 LR all-28 %", 54, 100 * g("all28", "lr", "sens90"), 0)
    add("sens@90 FHR SD alone %", 48, 100 * g("fhrsd", "lr", "sens90"), 0)
    # tests
    add("min unadjusted corrected-CV p", .49, NB.p.min(), 2)
    add("all Holm-adjusted p equal 1", 1, float((NB.p_holm == 1.0).all()), 0)
    add("LR-RBF mean per-fold difference", .013, NB.set_index("pair").loc["lr-rbf", "mean"])
    add("LR-RBF bootstrap difference (repeat-averaged)", -.003, B.loc["lr-rbf", "est"])
    # selections
    add("ZZ folds at pi/768", 15, cnt("zz", sv[0]), 0); add("ZZ folds at pi/384", 13, cnt("zz", sv[1]), 0)
    add("ZZ folds at pi/192", 10, cnt("zz", sv[2]), 0); add("ZZ folds with s >= pi/12", 0, ge("zz", PI / 12), 0)
    add("RI folds at pi/192", 15, cnt("ri", sv[2]), 0); add("RI folds at pi/96", 15, cnt("ri", sv[3]), 0)
    add("RI folds with s >= pi/12", 6, ge("ri", PI / 12), 0); add("RI folds with s >= pi/24", 13, ge("ri", PI / 24), 0)
    add("ZZ folds C=100", 27, int((SEL[SEL.model == "zz"].C == 100).sum()), 0)
    add("RI folds C=100", 25, int((SEL[SEL.model == "ri"].C == 100).sum()), 0)
    add("RBF folds C=100", 19, int((SEL[SEL.model == "rbf"].C == 100).sum()), 0)
    add("first grid: ZZ folds at lower bound pi/96", 36, C["first_grid_zz_at_lower_bound"], 0)
    for m, v in [("zz", .764), ("ri", .774), ("rbf", .769)]:
        add(f"first grid per-fold ROC-AUC {m}", v, g("main_first", m))
    add("distinct MI feature sets", 37, C["n_distinct_sets"], 0)
    # ablation
    add("ablation old grid ZZ min", .620, min(ab[(s_, c_, "old", "zz")] for s_ in ["inside", "outside"] for c_ in ["fixed", "tuned"]))
    add("ablation old grid ZZ max", .635, max(ab[(s_, c_, "old", "zz")] for s_ in ["inside", "outside"] for c_ in ["fixed", "tuned"]))
    d = DID.set_index(["contrast", "pair"])
    add("DiD initial vs intermediate RBF-RI per fold", .026, d.loc[("proto_initial vs proto_intermediate", "rbf-ri"), "seed_mean"])
    add("DiD initial vs intermediate repeats >0", 8, d.loc[("proto_initial vs proto_intermediate", "rbf-ri"), "seeds_pos"], 0)
    add("DiD initial vs intermediate p", .008, d.loc[("proto_initial vs proto_intermediate", "rbf-ri"), "seed_t_p"])
    # shot noise
    add("ZZ 10k shots", .728, sn("zz", "10000")); add("RI 10k shots", .740, sn("ri", "10000"))
    add("ZZ 100 shots", .677, sn("zz", "100")); add("RI 100 shots", .707, sn("ri", "100"))
    add("ZZ reps=2", .761, g("zz_reps2", "zz")); add("RI all pairs", .771, g("ri_full", "ri")); add("RI reps=2", .640, g("ri_reps2", "ri"))
    return pd.DataFrame(r)


if __name__ == "__main__":
    import analysis
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    T = claims(analysis.run(a.out)); print(T.to_string()); print("all match:", bool(T.match.all()))
