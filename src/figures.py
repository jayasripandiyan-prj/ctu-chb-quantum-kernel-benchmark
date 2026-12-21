"""Figures 3-8 of the paper (plain matplotlib), drawn from the context returned by analysis.run().

Usage (from the repository root): python src/figures.py --out results --figdir figures
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.ticker as mt           # noqa: E402
import numpy as np                       # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score  # noqa: E402
from sklearn.metrics.pairwise import rbf_kernel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qkern  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "axes.titlelocation": "left", "pdf.fonttype": 42})


def _save(fig, figdir, name, pdf=True, dpi=None):
    fig.savefig(figdir / f"{name}.png", **({"dpi": dpi} if dpi else {}))
    if pdf:
        fig.savefig(figdir / f"{name}.pdf")
    plt.close(fig)


def make_all(C, figdir):
    figdir = Path(figdir); figdir.mkdir(parents=True, exist_ok=True)
    ALL, preds, y705, AB, KS, L, sv = C["ALL"], C["preds"], C["y705"], C["AB"], C["KS"], C["L"], C["sv"]
    best_over_C, Xs, SN, rel = C["best_over_C"], C["Xs"], C["SN"], C["rel"]
    def letter(ax, l, dx=-0.18, dy=1.02):
        ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    QC = {"ZZ kernel": "#d07a00", "RI kernel": "#1f5fa8"}
    COL = {"rbf": "#222222", "ri": "#1f5fa8", "zz": "#d07a00", "lr": "#8a8a8a"}; MK = {"rbf": "s", "ri": "o", "zz": "^", "lr": "D"}
    LAB = {"rbf": "RBF SVM", "ri": "RI kernel", "zz": "ZZ kernel", "lr": "Logistic regression"}

    # Fig. 3: per-fold ROC-AUC of every model
    items = [("fhrsd","lr","FHR SD only (LR)"),("main","lr","LR"),("main","rf","RF"),("main","hgb","GB"),("main","rbf","RBF SVM"),("main","zz","ZZ kernel"),("main","ri","RI kernel"),
             ("pca","rbf","RBF SVM"),("pca","zz","ZZ kernel"),("pca","ri","RI kernel"),("all28","lr","LR"),("all28","rf","RF"),("all28","hgb","GB"),("all28","rbf","RBF SVM")]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    for i, (cfg, m, lab) in enumerate(items):
        v = ALL[(ALL.config == cfg) & (ALL.model == m)].auc_fold.values; rng = np.random.default_rng(i); c = QC.get(lab, "#555555")
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=c, alpha=0.6, marker="o" if lab in QC else "s", lw=0)
        ax.plot([i-0.25, i+0.25], [np.median(v)]*2, color=c if lab in QC else "#222222", lw=2)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([it[2] for it in items], rotation=40, ha="right")
    for a, b, t in [(0,0,"1 feature"),(1,6,"MI top-4 features"),(7,9,"PCA, 4 components"),(10,13,"All 28 features")]:
        ax.plot([a-0.3, b+0.3], [0.86, 0.86], color="#6B6B6B", lw=0.8); ax.text((a+b)/2, 0.864, t, ha="center", va="bottom", fontsize=7, color="#444444")
    for a in [0.5, 6.5, 9.5]: ax.axvline(a, color="#DDDDDD", lw=0.6)
    ax.set_ylim(0.69, 0.885); ax.set_xlim(-0.6, len(items)-0.4); ax.set_ylabel("Per-fold ROC-AUC\n(mean of 5 folds, per repeat)")
    ax.set_title("Quantum kernels fall within the spread of classical models; FHR SD alone is comparable")
    ax.text(0.01, 0.03, "↑ higher = better;  bars: median of 10 repeats", transform=ax.transAxes, fontsize=7, color="#6B6B6B")
    _save(fig, figdir, "fig_models")

    # Fig. 4: ROC and PR curves on repeat-averaged predictions
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for m, ls in [("lr", ":"), ("zz", "--"), ("rbf", "-"), ("ri", "-")]:
        p = preds[m]; f, t, _ = roc_curve(y705, p); pr, rc, _ = precision_recall_curve(y705, p)
        axs[0].plot(f, t, color=COL[m], ls=ls, lw=1.4, label=f"{LAB[m]} ({roc_auc_score(y705, p):.3f})")
        axs[1].plot(rc, pr, color=COL[m], ls=ls, lw=1.4, label=f"{LAB[m]} ({average_precision_score(y705, p):.3f})")
    axs[0].plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8); axs[1].axhline(y705.mean(), color="#BBBBBB", lw=0.8, ls=":")
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC: kernels overlap")
    axs[1].set(xlabel="Recall (sensitivity)", ylabel="Precision", title="Precision–recall at 7% prevalence")
    axs[0].legend(loc="lower right", title="ROC-AUC", title_fontsize=7); axs[1].legend(loc="upper right", title="Average precision", title_fontsize=7)
    letter(axs[0], "a"); letter(axs[1], "b"); fig.tight_layout(); _save(fig, figdir, "fig_roc_pr")

    # Fig. 5: factorial ablation
    combos = [(g, s, c) for g in ["old", "ext"] for s in ["outside", "inside"] for c in ["fixed", "tuned"]]
    summ = AB.groupby(["grid", "select", "C", "model"]).auc_fold.agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for j, m in enumerate(["rbf", "ri", "zz"]):
        for i, (g, s, c) in enumerate(combos):
            r = summ.loc[(g, s, c, m)]; x = i + (j-1)*0.22
            ax.plot([x, x], [r["min"], r["max"]], color=COL[m], lw=1, alpha=0.6)
            ax.plot(x, r["mean"], marker=MK[m], color=COL[m], ms=5, ls="none", label=LAB[m].replace("Logistic regression", "LR") if i == 0 else None)
    ax.set_xticks(range(8)); ax.set_xticklabels([f"{'select in inner' if s == 'inside' else 'select outside'}\n{'C tuned' if c == 'tuned' else 'C = 1'}" for g, s, c in combos], fontsize=7)
    ax.axvline(3.5, color="#BBBBBB", lw=0.8); ax.text(1.5, 0.838, "Old angle grid: s ≥ π/12", ha="center", fontsize=8); ax.text(5.5, 0.838, "Extended grid: s ≥ π/768", ha="center", fontsize=8)
    ax.set_ylim(0.50, 0.86); ax.set_ylabel("Per-fold ROC-AUC\n(mean over 10 repeats)")
    ax.set_title("Widening the angle grid removes the quantum–classical gap in every protocol variant"); ax.legend(loc="lower right", ncol=3)
    fig.tight_layout(); _save(fig, figdir, "fig_ablation")

    # Fig. 6: bandwidth
    KSq = KS[KS.kernel.isin(["ZZ", "RI"])]; sv_ = np.array(sv)
    selfreq = {m: [sum(abs(p[1]-s) < 1e-12 for p in L[L.model == m].params) for s in sv_] for m in ["zz", "ri"]}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for m, K_, c, mk in [("zz", "ZZ", "#d07a00", "^"), ("ri", "RI", "#1f5fa8", "o")]:
        k = KSq[KSq.kernel == K_]; axs[0].plot(k.param, k.off_mean, marker=mk, color=c, ms=4, label=f"{K_} kernel")
        axs[1].plot(sv_, best_over_C[m].loc[sv_].values, marker=mk, color=c, ms=4)
    for j, (m, c) in enumerate([("zz", "#d07a00"), ("ri", "#1f5fa8")]): axs[2].bar(np.arange(9)+(j-0.5)*0.4, selfreq[m], width=0.4, color=c)
    for a in axs[:2]:
        a.set_xscale("log"); a.set_xticks(sv_[::2]); a.set_xticklabels(["π/768", "π/192", "π/48", "π/12", "π/3"]); a.xaxis.set_minor_formatter(mt.NullFormatter())
        a.axvspan(np.pi/12*0.93, np.pi/3*1.2, color="#EEEEEE", zorder=0); a.set_xlabel("Angle scale s")
    axs[0].text(np.pi/12*1.02, 1.02, "old grid", fontsize=7, color="#6B6B6B", va="bottom"); axs[0].set_ylim(0, 1.12)
    axs[0].set_ylabel("Mean off-diagonal kernel"); axs[0].set_title("ZZ concentrates ~4× sooner"); axs[0].legend(loc="lower left")
    axs[1].set_ylabel("Inner ROC-AUC (best C)"); axs[1].set_title("ZZ peaks at smaller s")
    axs[2].set_xticks(range(9)); axs[2].set_xticklabels(["π/768","π/384","π/192","π/96","π/48","π/24","π/12","π/6","π/3"], rotation=60, fontsize=7)
    axs[2].set_ylabel("Folds selecting s (of 50)"); axs[2].set_title("Selected s"); axs[2].set_xlabel("Angle scale s")
    for a, l in zip(axs, "abc"): letter(a, l, dx=-0.30)
    fig.tight_layout(); _save(fig, figdir, "fig_bandwidth")

    # Fig. 7: kernel matrices
    order = np.lexsort((Xs[:, 0], -y705)); npos = int(y705.sum())
    Ks = [("ZZ, s = π/12\n(old-grid edge)", qkern.fidelity_kernel(*(2*[qkern.zz_states(qkern.scale_angles(Xs, np.pi/12))]))),
          ("ZZ, s = π/192\n(often selected)", qkern.fidelity_kernel(*(2*[qkern.zz_states(qkern.scale_angles(Xs, np.pi/192))]))),
          ("RI, s = π/96\n(often selected)", qkern.fidelity_kernel(*(2*[qkern.ri_states(qkern.scale_angles(Xs, np.pi/96))]))),
          ("RBF, γ = 0.001\n(often selected)", rbf_kernel(Xs, gamma=0.001))]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5))
    for a, (t, K), l in zip(axs, Ks, "abcd"):
        lo = np.percentile(K, 1); im = a.imshow(K[np.ix_(order, order)], cmap="viridis", vmin=lo, vmax=1, interpolation="nearest")
        a.axhline(npos-0.5, color="white", lw=0.6); a.axvline(npos-0.5, color="white", lw=0.6); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7, loc="center")
        cb = fig.colorbar(im, ax=a, orientation="horizontal", fraction=0.06, pad=0.05); cb.set_ticks([round(lo, 2), 1.0]); cb.ax.tick_params(labelsize=7)
        letter(a, l, dx=-0.12, dy=1.12)
    axs[0].set_ylabel("40 acidemic first,\nthen by FHR SD", fontsize=7)
    fig.tight_layout(); _save(fig, figdir, "fig_kernels", pdf=False, dpi=250)

    # Fig. 8: calibration and shot noise
    SNs = SN.groupby(["model", "shots"]).auc_fold.agg(["mean", "min", "max"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for m in ["lr", "rbf", "zz", "ri"]: axs[0].plot(rel[m].pred, rel[m].obs, marker=MK[m], color=COL[m], ms=4, label=LAB[m].replace("Logistic regression", "LR (balanced)"))
    x = np.geomspace(0.012, 0.25, 200); axs[0].plot(x, x, color="#BBBBBB", lw=0.8, label="Perfect calibration"); axs[0].set_xscale("log"); axs[0].set_xlim(0.012, 0.8); axs[0].set_ylim(0, 0.25)
    axs[0].xaxis.set_major_locator(mt.FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5])); axs[0].xaxis.set_major_formatter(mt.FixedFormatter(["0.02", "0.05", "0.1", "0.2", "0.5"])); axs[0].xaxis.set_minor_formatter(mt.NullFormatter())
    axs[0].set_xlabel("Mean predicted probability (quintile)"); axs[0].set_ylabel("Observed acidemia rate"); axs[0].set_title("SVMs calibrated; balanced LR overpredicts"); axs[0].legend(loc="upper left")
    for m, off in [("zz", -0.08), ("ri", 0.08)]:
        mm = [SNs.loc[(m, k)] for k in ["100", "1000", "10000", "exact"]]
        axs[1].errorbar(np.arange(4)+off, [v["mean"] for v in mm], yerr=[[v["mean"]-v["min"] for v in mm], [v["max"]-v["mean"] for v in mm]], marker=MK[m], color=COL[m], ms=5, capsize=0, lw=1, label=LAB[m])
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["100", "1k", "10k", "exact"]); axs[1].set_xlabel("Shots per kernel entry"); axs[1].set_ylabel("Per-fold ROC-AUC")
    axs[1].set_title("Shot noise erodes the tuned kernels"); axs[1].legend(loc="lower right")
    letter(axs[0], "a"); letter(axs[1], "b"); fig.tight_layout(); _save(fig, figdir, "fig_calib_shots")
    return sorted(p.name for p in figdir.iterdir())


if __name__ == "__main__":
    import analysis
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--figdir", default="figures"); a = ap.parse_args()
    print(make_all(analysis.run(a.out), a.figdir))
