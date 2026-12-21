# Quantum vs classical kernels for fetal acidemia prediction from CTG (CTU-CHB)

Code for the manuscript **"Protocol Sensitivity of Quantum–Classical Kernel Comparisons for Fetal Acidemia Prediction from Cardiotocography"** by P. Jayasri and Rajkishor Kumar (Vellore Institute of Technology, Vellore, India).

It compares two four-qubit fidelity kernels (the ZZ map and a ring-interaction, RI, map; simulated exactly) with an RBF SVM, logistic regression, random forest and gradient boosting for predicting umbilical artery pH < 7.05 from intrapartum cardiotocography in the open CTU-CHB database, using fully nested cross-validation repeated ten times. Everything in the paper (tables, figures and every number in the text) is produced from the raw PhysioNet records by one notebook.

The evaluation is retrospective: features are computed from each whole recording up to delivery. It is not an early-warning study.

## Repository layout

```
notebooks/CTG_Analysis_Reproducible.ipynb   runs everything below, in order (executed copy, with outputs)
src/features.py           metadata, 28 features, outcome labels, reference split (+ hash check)
src/qkern.py              exact 4-qubit state vectors and fidelity kernels (ZZ, RI) in NumPy
src/validate_pennylane.py optional check of qkern.py against PennyLane circuits
src/nested.py             nested CV engine: feature selection, grids, SVM/LR/RF/GB, logging
src/run_all.py            all configurations x seeds 42-51 (cached in results/runs/)
src/stats_utils.py        metrics, corrected repeated-CV test, record-level bootstrap
src/analysis.py           tables and statistics -> results/tables/*.csv
src/figures.py            Figures 3-8 -> figures/
src/numbercheck.py        checks the numbers stated in the manuscript
src/shot_noise_psd.py     exploratory shot-noise check, training-kernel PSD projection (Section IV-F)
tools/build_notebook.py   regenerates the (unexecuted) notebook
data/README.md            how to obtain CTU-CHB (not redistributed here)
results/tables/           CSV outputs of the run reported in the paper
figures/                  figure files used in the paper
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.13 was used
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/CTG_Analysis_Reproducible.ipynb
```

Or open the notebook in Jupyter and run all cells. Order of execution inside the notebook:

1. download CTU-CHB v1.0.0 from PhysioNet into `data/ctu-chb/` (skipped if present; set `CTU_DATA_DIR` to use an existing copy);
2. `features.build` – 552 recordings, 28 features, split hash check;
3. `validate_pennylane` – optional;
4. `run_all.py` – 180 nested-CV runs (18 configurations × 10 seeds);
5. `analysis.run` – tables and tests;
6. `figures.make_all` – figures;
7. `numbercheck.claims` – compares recomputed values with the manuscript.

The shot-noise check of Section IV-F runs separately after step 4: `python src/shot_noise_psd.py --out results` (about 30 s).

Measured runtime: about 31 min on 2 CPU cores (step 4 is almost all of it; `CTU_N_JOBS` sets the number of parallel workers). Finished runs are cached in `results/runs/` and skipped on a rerun.

The configurations include the first extended grid (`main_first`, angle scale s ≥ π/96), whose results are quoted in Section IV-C, and the two protocols of the authors' unpublished preliminary analysis (`proto_initial`, `proto_intermediate`).

## Data

CTU-CHB v1.0.0, PhysioNet: <https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/>. See `data/README.md` for citations. No patient data are included in this repository.

## Preprocessing notes

FHR samples equal to 0 are masked as signal loss; no other artifact correction is applied, so spikes remain and can affect range and dispersion features. UC samples equal to 0 are kept.

## Limitations

Single database with 40 acidemic recordings; four inputs imposed by four qubits; finite hyperparameter grids; shot noise simulated without retuning and without gate or readout noise; quantum circuits simulated exactly on a CPU, so no computational advantage is claimed.

## Licence

The code is released under the MIT License (see `LICENSE`). The CTU-CHB data are not covered by this licence; they are distributed by PhysioNet under their own terms.

## Contact

Rajkishor Kumar (corresponding author): rajkishorkumar88@gmail.com, rajkishor.kumar@vit.ac.in
