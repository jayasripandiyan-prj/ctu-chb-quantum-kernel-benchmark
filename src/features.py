"""Metadata, 28 recording-level features and the reference split for CTU-CHB v1.0.0.

Preprocessing: FHR samples equal to 0 are treated as signal loss and masked (NaN).
No other artifact filtering is applied (nonzero spikes or implausible values are kept).
UC samples equal to 0 are kept as a genuine baseline.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy import signal as scipy_signal
from sklearn.model_selection import StratifiedKFold

EXPECTED_SPLIT_SHA256 = "2c28b7be0994f5668a146b0e18c9fabe6bf46c529ec9f6ab7c60e5f4a7e5a032"

FIELDS = ["pH", "BDecf", "pCO2", "BE", "Apgar1", "Apgar5", "NICU days", "Seizures", "HIE",
          "Intubation", "Main diag.", "Gest. weeks", "Weight(g)", "Sex", "Age", "Gravidity",
          "Parity", "Diabetes", "Hypertension", "Preeclampsia", "Liq. praecox", "Pyrexia",
          "Meconium", "Presentation", "Induced", "I.stage", "NoProgress", "CK/KP",
          "II.stage", "Deliv. type", "dbID", "Rec. type", "Pos. II.st.", "Sig2Birth"]


def read_metadata(data_dir, records):
    rows = []
    for rid in records:
        row = {"record": rid}
        with open(Path(data_dir) / f"{rid}.hea") as f:
            for line in f:
                line = line.rstrip()
                if not line.startswith("#"):
                    continue
                body = line[1:].strip()
                for k in FIELDS:
                    if body.startswith(k + " ") or body.startswith(k + "\t"):
                        row[k] = body[len(k):].strip()
                        break
        rows.append(row)
    meta = pd.DataFrame(rows).set_index("record")
    meta["pH_num"] = pd.to_numeric(meta["pH"], errors="coerce")
    meta["acidemia_705"] = (meta["pH_num"] < 7.05).astype(int)
    meta["acidemia_715"] = (meta["pH_num"] < 7.15).astype(int)
    return meta


def _count_runs(mask, min_length):
    """Number of runs of True of at least min_length samples."""
    c = r = 0
    for v in mask:
        if v:
            r += 1
        else:
            if r >= min_length:
                c += 1
            r = 0
    if r >= min_length:
        c += 1
    return c


def signal_quality(fhr_masked, uc, fs):
    n = len(fhr_masked)
    nan_mask = np.isnan(fhr_masked)
    longest = run = 0
    for is_nan in nan_mask:
        run = run + 1 if is_nan else 0
        longest = max(longest, run)
    n_gaps = int(np.sum(np.diff(nan_mask.astype(int)) == 1)) + (1 if nan_mask[0] else 0)
    uc_zero_frac = float((uc == 0.0).sum()) / n
    return {"fhr_missing_frac": int(nan_mask.sum()) / n,
            "fhr_longest_gap_min": (longest / fs) / 60.0,
            "fhr_n_gaps": n_gaps,
            "uc_zero_frac": uc_zero_frac,
            "uc_active_frac": 1.0 - uc_zero_frac,
            "duration_min": n / fs / 60.0}


def fhr_features(fhr, fs):
    n = len(fhr); valid = ~np.isnan(fhr); nv = int(valid.sum())
    keys = ["fhr_mean", "fhr_median", "fhr_std", "fhr_iqr", "fhr_min", "fhr_max", "fhr_range",
            "fhr_baseline_approx", "fhr_variability_std", "fhr_n_accel", "fhr_accel_frac",
            "fhr_n_decel", "fhr_decel_frac", "fhr_decel_depth_mean"]
    if nv < fs * 60:
        return {k: np.nan for k in keys}
    fv = fhr[valid]
    out = {"fhr_mean": float(np.mean(fv)), "fhr_median": float(np.median(fv)), "fhr_std": float(np.std(fv)),
           "fhr_iqr": float(np.percentile(fv, 75) - np.percentile(fv, 25)),
           "fhr_min": float(np.min(fv)), "fhr_max": float(np.max(fv))}
    out["fhr_range"] = out["fhr_max"] - out["fhr_min"]
    out["fhr_baseline_approx"] = float(np.median(fv))           # equals the median by construction
    w1 = int(fs * 60); vs = []
    for s in range(0, n - w1 + 1, w1):                          # SD in 1-min windows with >= 20 s valid
        w = fhr[s:s + w1]; wv = w[~np.isnan(w)]
        if len(wv) >= fs * 20:
            vs.append(np.std(wv))
    out["fhr_variability_std"] = float(np.mean(vs)) if vs else np.nan
    b = out["fhr_baseline_approx"]
    am = (fhr > b + 15) & valid; dm = (fhr < b - 15) & valid    # +-15 bpm from baseline for >= 15 s
    out["fhr_n_accel"] = _count_runs(am, int(fs * 15)); out["fhr_accel_frac"] = float(am.sum()) / nv
    out["fhr_n_decel"] = _count_runs(dm, int(fs * 15)); out["fhr_decel_frac"] = float(dm.sum()) / nv
    out["fhr_decel_depth_mean"] = float(np.mean(b - fhr[dm])) if dm.sum() else 0.0
    return out


def uc_features(uc, fs):
    keys = ["uc_mean", "uc_std", "uc_max", "uc_p90", "uc_active_mean", "uc_n_peaks", "uc_peak_amp_mean", "uc_peak_amp_max"]
    if len(uc) < fs * 60:
        return {k: np.nan for k in keys}
    out = {"uc_mean": float(np.mean(uc)), "uc_std": float(np.std(uc)), "uc_max": float(np.max(uc)),
           "uc_p90": float(np.percentile(uc, 90))}
    a = uc > 0
    out["uc_active_mean"] = float(np.mean(uc[a])) if a.any() else 0.0
    r = out["uc_max"]
    if r > 0:
        pk, pp = scipy_signal.find_peaks(uc, prominence=max(r * 0.2, 5.0), distance=int(fs * 30))
        out["uc_n_peaks"] = len(pk)
        out["uc_peak_amp_mean"] = float(np.mean(pp["prominences"])) if len(pk) else 0.0
        out["uc_peak_amp_max"] = float(np.max(pp["prominences"])) if len(pk) else 0.0
    else:
        out.update(uc_n_peaks=0, uc_peak_amp_mean=0.0, uc_peak_amp_max=0.0)
    return out


def build(data_dir, out_dir):
    """Write ctu_chb_meta.parquet, ctu_chb_features.parquet and ctu_chb_splits_primary.parquet to out_dir."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [ln.strip() for ln in open(data_dir / "RECORDS") if ln.strip()]
    meta = read_metadata(data_dir, records)
    meta.to_parquet(out_dir / "ctu_chb_meta.parquet")
    rows = []
    for rid in records:
        rec = wfdb.rdrecord(str(data_dir / rid))
        fhr = rec.p_signal[:, 0].astype(float); uc = rec.p_signal[:, 1].astype(float); fs = float(rec.fs)
        fhr[fhr == 0.0] = np.nan                                  # zero FHR = signal loss
        row = {"record": rid}
        row.update(signal_quality(fhr, uc, fs)); row.update(fhr_features(fhr, fs)); row.update(uc_features(uc, fs))
        rows.append(row)
    feat = pd.DataFrame(rows)
    feat.to_parquet(out_dir / "ctu_chb_features.parquet")
    # reference split (seed 42), used to check that the data and code match the published pipeline
    m = meta.reset_index(); m["record"] = m["record"].astype(str); m["fold"] = -1
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for f, (_, te) in enumerate(skf.split(m, m["acidemia_705"])):
        m.iloc[te, m.columns.get_loc("fold")] = f
    m.to_parquet(out_dir / "ctu_chb_splits_primary.parquet")
    h = hashlib.sha256(m[["record", "fold"]].sort_values("record").to_csv(index=False).encode()).hexdigest()
    return dict(n_records=len(records), n_features=feat.shape[1] - 1,
                positives_705=int(meta["acidemia_705"].sum()), positives_715=int(meta["acidemia_715"].sum()),
                split_hash_matches=(h == EXPECTED_SPLIT_SHA256))
