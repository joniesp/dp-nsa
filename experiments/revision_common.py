"""Shared machinery of the revision experiments (exp11-exp16).

Every script reads REV_DATASETS (comma-separated; empty = the ten datasets of
the paper), REV_TAG (name of its partial CSV) and DPNSA_SEEDS, writes
results/runs/<prefix>_<tag>.csv after every finished unit of work, resumes
from that file if it is relaunched, and merges the partial files with
--merge. The ADBench datasets (dpnsa/datasets_extra.py) can be named too.
"""

import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from dpnsa.paths import RUNS_DIR  # noqa: E402
from dpnsa.datasets import (  # noqa: E402
    prepare_creditcard, prepare_annthyroid, prepare_arrhythmia, prepare_mammography,
    prepare_shuttle, prepare_satimage, prepare_musk, prepare_ionosphere,
    prepare_cardiotocography, prepare_ecg5000
)
from dpnsa.datasets_extra import EXTRA_DATASETS  # noqa: E402
from dpnsa.ensemble import NSARepV23Ensemble  # noqa: E402

os.makedirs(RUNS_DIR, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))

CREDIT_PATH = os.path.join(project_root, "data/creditcard.csv")
SEEDS = [int(s) for s in os.environ.get("DPNSA_SEEDS", "100,101,102,103,104").split(",")]
K_GRID = [int(x) for x in os.environ.get("DPNSA_K_GRID", "1,3,5").split(",")]
M_ENS = int(os.environ.get("DPNSA_M", 5))
M_SELECT = int(os.environ.get("DPNSA_M_SELECT", 2))
MIN_ANOM = int(os.environ.get("EXP6_MIN_ANOM", 5))
TAG = os.environ.get("REV_TAG", "all")

PAPER_DATASETS = {
    "Annthyroid": prepare_annthyroid,
    "Arrhythmia": prepare_arrhythmia,
    "Cardio": prepare_cardiotocography,
    "ECG5000": prepare_ecg5000,
    "Ionosphere": prepare_ionosphere,
    "Mammography": prepare_mammography,
    "Musk": prepare_musk,
    "Satimage": prepare_satimage,
    "Shuttle": prepare_shuttle,
    "CreditCard": lambda seed: prepare_creditcard(CREDIT_PATH, seed=seed),
}
ALL_DATASETS = {**PAPER_DATASETS, **EXTRA_DATASETS}


def selected_datasets(default=None):
    names = [d.strip() for d in os.environ.get("REV_DATASETS", "").split(",") if d.strip()]
    names = names or list(default or PAPER_DATASETS)
    unknown = [d for d in names if d not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f"Unknown datasets: {unknown}")
    return names


def env_list(name, default, cast=str):
    return [cast(x.strip()) for x in os.environ.get(name, default).split(",") if x.strip()]


# ----------------------------------------------------------------- metrics
def ap_safe(y, s):
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def auc_safe(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def infer(model, X):
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(X)
        return raw[:, 1] if getattr(raw, "ndim", 1) == 2 else raw
    return model.score(X)


# ------------------------------------------------------------ DP-NSA helpers
def select_k(d_in, Xtr, ytr, Xcal, ycal, seed, **kw):
    """K maximising calibration AUPRC (self-only rule, M_SELECT clones), as in exp1.
    kw are passed to the ensemble, so a variant can select its own K."""
    best_k, best_ap = K_GRID[0], -np.inf
    for k in K_GRID:
        try:
            m = NSARepV23Ensemble(d_in, n_estimators=M_SELECT, k=k, seed_start=seed,
                                  score_mode='self_only', loss_mode='paper', **kw).fit(Xtr, ytr)
            ap = ap_safe(ycal, m.score(Xcal, mode='self_only'))
        except Exception as e:
            print(f"      [K={k}] failed: {type(e).__name__}: {e}")
            ap = -np.inf
        if ap is not None and not np.isnan(ap) and ap > best_ap:
            best_ap, best_k = ap, k
    return best_k


def fit_dpnsa(d_in, X, y, seed, k, **kw):
    return NSARepV23Ensemble(d_in, n_estimators=M_ENS, k=k, seed_start=seed,
                             score_mode='self_only', loss_mode='paper', **kw).fit(X, y)


def both_scores(model, Xte, yte):
    """AUROC/AUPRC of the contrastive (discriminative) and self-only rules."""
    out = {}
    for tag, mode in (("contrastive", "discriminative"), ("self_only", "self_only")):
        s = model.score(Xte, mode=mode)
        out[f"AUROC_{tag}"], out[f"AUPRC_{tag}"] = auc_safe(yte, s), ap_safe(yte, s)
    return out


def subsample_anomalies(y, frac, seed):
    """All normal rows and a seeded subset of anomalies (floor MIN_ANOM), as in exp6."""
    idx_n, idx_a = np.where(y == 0)[0], np.where(y == 1)[0]
    n_keep = min(max(MIN_ANOM, int(round(len(idx_a) * frac))), len(idx_a))
    keep = np.random.RandomState(seed).choice(idx_a, size=n_keep, replace=False)
    mask = np.zeros(len(y), dtype=bool)
    mask[idx_n] = True
    mask[keep] = True
    return mask, n_keep


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __enter__(self):
        sync(); self.t0 = time.time(); return self

    def __exit__(self, *a):
        sync(); self.s = time.time() - self.t0


# --------------------------------------------------------------- results I/O
class Results:
    """Partial CSV with resume: rows are keyed by `key` columns."""

    def __init__(self, prefix, key):
        self.path = os.path.join(RUNS_DIR, f"{prefix}_{TAG}.csv")
        self.prefix, self.key = prefix, key
        self.rows = []
        if os.path.exists(self.path):
            self.rows = pd.read_csv(self.path).to_dict("records")
            print(f"    resuming: {len(self.rows)} rows already in {self.path}")
        self._done = {self._k(r) for r in self.rows if not r.get("Error")
                      or (isinstance(r.get("Error"), float) and np.isnan(r["Error"]))}

    def _k(self, r):
        return tuple(str(r.get(c)) for c in self.key)

    def done(self, **kv):
        return tuple(str(kv.get(c)) for c in self.key) in self._done

    def add(self, **row):
        self.rows.append(row)
        if not row.get("Error"):
            self._done.add(self._k(row))

    def save(self):
        pd.DataFrame(self.rows).to_csv(self.path, index=False)

    def frame(self):
        return pd.DataFrame(self.rows)


def merge(prefix):
    out = os.path.join(RUNS_DIR, f"{prefix}_results.csv")
    files = [f for f in glob.glob(os.path.join(RUNS_DIR, f"{prefix}_*.csv")) if f != out]
    if not files:
        print("No partial files to merge.")
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"Merged {len(files)} files -> {out}  ({len(df)} rows)")
    return df


def load_splits(name):
    return {s: ALL_DATASETS[name](seed=s) for s in SEEDS}
