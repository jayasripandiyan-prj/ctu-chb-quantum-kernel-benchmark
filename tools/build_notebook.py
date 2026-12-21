"""Write notebooks/CTG_Analysis_Reproducible.ipynb (unexecuted). Usage: python tools/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# Protocol sensitivity of quantum–classical kernel comparisons for fetal acidemia prediction from CTG

Reproduces every table, figure and number of the manuscript by **P. Jayasri and Rajkishor Kumar** (Vellore Institute of Technology), from the raw CTU-CHB v1.0.0 records on PhysioNet.

Steps: download data → 28 features and reference split → check NumPy kernels against PennyLane → nested cross-validation runs (all configurations, seeds 42–51) → tables and statistics → figures → check every number stated in the manuscript.

The code lives in `src/`; this notebook only calls it. Runtime on 2 CPU cores: about 30–35 min, almost all in step 4 (finished runs are cached in `results/runs/` and skipped on a rerun).

All paths are relative to the repository root. The evaluation is retrospective: features are computed from each whole recording up to delivery, so this is not an early-warning study."""))

cells.append(md("## 0. Settings"))
cells.append(code("""import os, sys, warnings
from pathlib import Path

# repository root = the folder that contains src/ (works when started from the root or from notebooks/)
PROJECT_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "nested.py").exists())
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)
warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ.get("CTU_DATA_DIR", "data/ctu-chb"))   # PhysioNet records (*.hea, *.dat, RECORDS)
OUT_DIR = Path("results")                                          # tables and cached runs
FIG_DIR = Path("figures")                                          # figure files used in the paper
N_JOBS = int(os.environ.get("CTU_N_JOBS", "2"))
for d in (DATA_DIR, OUT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else "<CTU_DATA_DIR>"

print("data:", rel(DATA_DIR), "| results:", rel(OUT_DIR), "| figures:", rel(FIG_DIR), "| jobs:", N_JOBS)"""))

cells.append(md("## 1. Download CTU-CHB v1.0.0 (skipped if present)\nThe database is not redistributed in this repository; see `data/README.md`."))
cells.append(code("""import wfdb
if not (DATA_DIR / "RECORDS").exists():
    records = wfdb.get_record_list("ctu-uhb-ctgdb")
    wfdb.dl_database("ctu-uhb-ctgdb", str(DATA_DIR))
    (DATA_DIR / "RECORDS").write_text("\\n".join(records) + "\\n")
print(len((DATA_DIR / "RECORDS").read_text().split()), "records")"""))

cells.append(md("""## 2. Features, outcome and reference split
28 recording-level features (6 signal quality, 14 FHR, 8 UC) over the whole recording. Preprocessing: FHR samples equal to 0 are masked as signal loss; **no other artifact correction** (spikes are kept); UC zeros are kept. The split hash checks the reference partition."""))
cells.append(code("""import features
info = features.build(DATA_DIR, OUT_DIR)
print(info)"""))

cells.append(md("## 3. Check the exact NumPy kernels against PennyLane (optional)"))
cells.append(code("""import validate_pennylane
validate_pennylane.main()"""))

cells.append(md("""## 4. Nested cross-validation runs
All configurations for seeds 42–51 (5×5 nested CV): main protocol, PCA, all 28 features, FHR SD alone, pH < 7.15, the 2×2×2 ablation, circuit variants, the **first extended grid** (`main_first`, s ≥ π/96, reported in Section IV-C), and the two protocols of the unpublished preliminary analysis (`proto_initial`, `proto_intermediate`). Runs as a separate process; finished runs are skipped."""))
cells.append(code("""import subprocess
proc = subprocess.run([sys.executable, "src/run_all.py", "--out", str(OUT_DIR), "--jobs", str(N_JOBS)],
                      cwd=PROJECT_ROOT, capture_output=True, text=True)
print("\\n".join(l for l in proc.stdout.splitlines() if "runs finished" in l or "DONE" in l)[-600:])
assert proc.returncode == 0, proc.stderr[-2000:]"""))

cells.append(md("## 5. Tables and statistics\nWrites CSV tables to `results/tables/`."))
cells.append(code("""import numpy as np, pandas as pd
import analysis
C = analysis.run(OUT_DIR)
pd.set_option("display.width", 160)
print(sorted(p.name for p in (OUT_DIR / "tables").iterdir()))"""))

cells.append(md("### Table II — performance (means over 10 repeats; medians shown for Fig. 3)"))
cells.append(code("""S = C["S"]
keep = S[S.config.isin(["main", "pca", "all28", "fhrsd", "y715"])]
print(keep[["config", "model", "auc_fold", "auc_fold_sd", "auc_fold_min", "auc_fold_max", "auc_fold_median",
            "auc_pooled", "pr_auc", "sens90", "brier"]].round(3).to_string(index=False))"""))

cells.append(md("""### Sensitivity at 90% specificity
Ranges used in Sections IV-A and V."""))
cells.append(code("""g = lambda cfg, ms: {m: round(100 * S[(S.config == cfg) & (S.model == m)].sens90.iloc[0], 1) for m in ms}
print("MI top-4  :", g("main", ["rbf", "zz", "ri", "lr", "rf", "hgb"]))
print("PCA-4     :", g("pca", ["rbf", "zz", "ri"]))
print("all 28    :", g("all28", ["lr", "rf", "hgb", "rbf"]))
print("FHR SD    :", g("fhrsd", ["lr"]))"""))

cells.append(md("""### Table III — paired comparisons, two estimands
* **Corrected CV test**: mean of the 50 per-fold ROC-AUC differences (Nadeau–Bengio correction). It averages AUCs computed inside each held-out fold.
* **Bootstrap**: difference in ROC-AUC of predictions first averaged over the 10 repeats, computed once over all 552 recordings, with a record-level bootstrap.

These estimate different quantities, so their signs can differ when the true difference is near zero. LR−RBF is the example: LR is ahead on per-fold AUC, but after averaging over repeats the RBF scores rank recordings across folds slightly better."""))
cells.append(code("""NB = C["NB"]
print(NB[["pair", "mean", "ci_lo", "ci_hi", "ci90_lo", "ci90_hi", "p", "p_holm", "folds_a_better"]].round(4).to_string(index=False))
print("\\nunrounded Holm-adjusted p:", NB.p_holm.tolist())
print("all Holm-adjusted p equal 1:", bool((NB.p_holm == 1.0).all()))
print()
print(C["B"].round(4).to_string())
fa = C["FA"]
print("\\nLR-RBF: per-fold mean difference = %.4f ; repeat-averaged AUC difference = %.4f"
      % ((fa["lr"] - fa["rbf"]).mean(), C["B"].loc["lr-rbf", "est"]))"""))

cells.append(md("### Selected hyperparameters (main protocol, 50 outer folds per model)"))
cells.append(code("""import nested
SEL = C["SEL"]
sv =nested.GRIDS["ext"]["s"]; names = ["pi/768", "pi/384", "pi/192", "pi/96", "pi/48", "pi/24", "pi/12", "pi/6", "pi/3"]
for m in ["zz", "ri"]:
    c = {n: int(sum(abs(p - s) < 1e-12 for p in SEL[SEL.model == m].param)) for n, s in zip(names, sv)}
    print(m, {k: v for k, v in c.items() if v})
print("rbf gamma:", SEL[SEL.model == "rbf"].param.value_counts().sort_index().to_dict())
print("C = 100 chosen:", {m: int((SEL[SEL.model == m].C == 100).sum()) for m in ["zz", "ri", "rbf"]})
print("distinct MI feature sets:", C["n_distinct_sets"])"""))

cells.append(md("""### First extended grid (s ≥ π/96) versus the final grid (s ≥ π/768)
Section IV-C reports how often ZZ selected the lower bound of the first grid and how much widening the grid changed ROC-AUC."""))
cells.append(code("""print("first grid: ZZ at lower bound pi/96 in", C["first_grid_zz_at_lower_bound"], "of 50 folds;",
      "RI in", C["first_grid_ri_at_lower_bound"])
for m in ["zz", "ri", "rbf"]:
    a = S[(S.config == "main_first") & (S.model == m)].auc_fold.iloc[0]; b = S[(S.config == "main") & (S.model == m)].auc_fold.iloc[0]
    print(f"{m}: first grid {a:.3f} -> final grid {b:.3f} (change {b - a:+.3f})")"""))

cells.append(md("""### How constant are the kernels that tuning selected?
For every outer fold: mean and SD of the off-diagonal entries of the selected kernel on that fold's training data (values near 1 = nearly constant kernel)."""))
cells.append(code("""SK = C["SK"]
print(SK.groupby("model").off_mean.describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_string())
for m in ["zz", "ri", "rbf"]:
    x = SK[SK.model == m].off_mean
    print(m, "folds with mean off-diagonal >= 0.9:", int((x >= 0.9).sum()), "| < 0.8:", int((x < 0.8).sum()), "of", len(x))"""))

cells.append(md("### Kernel concentration versus bandwidth, ablation, differences in differences"))
cells.append(code("""print(C["KS"].round(3).to_string(index=False))
print(C["AB"].groupby(["select", "C", "grid", "model"]).auc_fold.mean().unstack().round(3).to_string())
print(C["DID"].round(4).to_string(index=False))"""))

cells.append(md("### Shot noise, calibration, signal source"))
cells.append(code("""print(C["SN"].groupby(["model", "shots"]).auc_fold.mean().unstack().round(3).to_string())
print(C["CAL"].round(3).to_string(index=False))
print(C["SUB"].round(3).to_string(index=False))
print({k: round(v, 3) for k, v in C["rate_by_source"].items()})"""))

cells.append(md("## 6. Figures\nFigures 3–8 (Fig. 3 and Fig. 8 also as vector PDF). Fig. 1 and Fig. 2 are TikZ drawings in `paper/figsrc/`. In Fig. 8a the reference line y = x is drawn as a curve so that it stays the identity on the logarithmic x-axis."))
cells.append(code("""import figures
print(figures.make_all(C, FIG_DIR))"""))

cells.append(md("## 7. Check every number stated in the manuscript"))
cells.append(code("""import numbercheck
T = numbercheck.claims(C)
print(T.to_string(index=False))
print("\\nall numbers match:", bool(T.match.all()))
assert T.match.all()"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "CTG_Analysis_Reproducible.ipynb"; out.parent.mkdir(exist_ok=True)
nbf.write(nb, out); print("written", out.relative_to(ROOT))
