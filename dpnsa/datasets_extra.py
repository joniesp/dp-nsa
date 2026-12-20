"""Datasets added in the revision (Information Sciences, INS-D-26-15480).

1. Additional independent benchmarks (comment 7): larger and/or
   higher-dimensional tabular sets from ADBench (Han et al., NeurIPS 2022),
   read from the .npz files of its repository (scripts/download_adbench.py,
   pinned commit and SHA256). They go through the same splits and
   preprocessing as the original ten (dpnsa/datasets.py).

2. Distribution shift (comment 6):
   - prepare_with_subtypes: datasets whose anomaly class is a union of
     identifiable types, with the type kept so that one of them can be held
     out of training and calibration (unseen anomaly type).
   - prepare_creditcard_temporal: CreditCard split in time order (train on the
     first 60% of the transactions, calibrate on the next 20%, test on the last
     20%), a natural covariate shift. The seed only changes the initialisation.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

from dpnsa.datasets import (
    DATA_DIR, make_splits, TabularPreprocessor, _read_Xy, _to_numeric_labels,
    _coerce_numeric_df, _drop_leak_columns, load_credit_csv
)

ADBENCH_DIR = os.path.join(DATA_DIR, "adbench")
ADBENCH_FILES = {
    "InternetAds": "17_InternetAds.npz",   # 1,966 x 1,555, 18.7%
    "Speech": "36_speech.npz",             # 3,686 x 400,   1.65%
    "Backdoor": "3_backdoor.npz",          # 95,329 x 196,  2.44%
    "Census": "9_census.npz",              # 299,285 x 500, 6.20%
}


def load_adbench_df(name: str) -> pd.DataFrame:
    path = os.path.join(ADBENCH_DIR, ADBENCH_FILES[name])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run python scripts/download_adbench.py")
    d = np.load(path, allow_pickle=False)
    X = pd.DataFrame(d["X"].astype(np.float32),
                     columns=[f"f{i}" for i in range(d["X"].shape[1])])
    X["Class"] = d["y"].astype(int)
    return X


def _split_and_scale(df: pd.DataFrame, seed: int, name: str, verbose=True):
    feats = df.drop(columns=["Class"])
    nun = feats.nunique(dropna=True)
    df = df[nun.index[nun > 1].tolist() + ["Class"]]
    df_tr, df_cal, df_te = make_splits(df, seed=seed)
    pp = TabularPreprocessor().fit(df_tr)
    Xtr, _, ytr = pp.transform(df_tr)
    Xcal, _, ycal = pp.transform(df_cal)
    Xte, _, yte = pp.transform(df_te)
    if verbose:
        print(f"{name}: N={len(df)} d={Xtr.shape[1]} rho={df['Class'].mean():.4f} "
              f"| Tr={len(ytr)} Cal={len(ycal)} Te={len(yte)} | seed_split={seed}")
    return Xtr, Xcal, Xte, ytr, ycal, yte


def prepare_adbench(name: str, seed: int):
    return _split_and_scale(load_adbench_df(name), seed, name)


EXTRA_DATASETS = {n: (lambda seed, n=n: prepare_adbench(n, seed)) for n in ADBENCH_FILES}


# =============================================================================
# Anomaly types (unseen-type experiment)
# =============================================================================
def _subtype_df(name: str) -> pd.DataFrame:
    """Same rows, features and binary label as dpnsa/datasets.py, plus 'Subtype'
    (the original class of each anomaly; -1 for normal rows)."""
    folder = {"ECG5000": "ecg5000", "Annthyroid": "annthyroid"}.get(name)
    tpath = os.path.join(DATA_DIR, folder, "types.csv") if folder else None
    if tpath and os.path.exists(tpath):
        # original classes recovered by scripts/build_type_labels.py, aligned with X.csv
        X, y, _ = _read_Xy(folder)
        X = _drop_leak_columns(_coerce_numeric_df(X), folder)
        types = pd.read_csv(tpath)["type"].astype(int)
        if len(types) != len(X):
            raise ValueError(f"{name}: types.csv has {len(types)} rows, X.csv {len(X)}")
        normal = 1 if name == "ECG5000" else 3
        cls = (types != normal).astype(int)
        from dpnsa import datasets as _D
        ref = {"ECG5000": _D.load_ecg5000_df, "Annthyroid": _D.load_annthyroid_df}[name]()["Class"]
        if not np.array_equal(ref.astype(int).values, cls.values):
            raise ValueError(f"{name}: types.csv disagrees with the binary label of the loader")
        df = X.copy()
        df["Class"] = cls.values
        df["Subtype"] = np.where(cls.values == 1, types.values, -1).astype(int)
        return df
    if name == "Shuttle":
        X, y, _ = _read_Xy("shuttle")
        y = _to_numeric_labels(y)
        X = _drop_leak_columns(_coerce_numeric_df(X), "shuttle")
        keep = (y != 4).values
        X, y = X.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
        cls = (y != 1).astype(int)
    elif name == "ECG5000":
        X, y, _ = _read_Xy("ecg5000")
        y = _to_numeric_labels(y)
        X = _drop_leak_columns(_coerce_numeric_df(X), "ecg5000")
        cls = (y != 1).astype(int)
    elif name == "Cardio":
        X, y, _ = _read_Xy("cardiotocography")
        y = _to_numeric_labels(y)
        X = _drop_leak_columns(_coerce_numeric_df(X), "cardiotocography")
        cls = (y != 1).astype(int)
    elif name == "Arrhythmia":
        X, y, _ = _read_Xy("arrhythmia")
        y = _to_numeric_labels(y)
        X = _drop_leak_columns(_coerce_numeric_df(X), "arrhythmia")
        cls = y.isin({3, 4, 5, 7, 8, 9, 14, 15}).astype(int)
    elif name == "Annthyroid":
        X, y, _ = _read_Xy("annthyroid")
        if y.dtype.kind in "OUS":
            raise ValueError("Annthyroid: y.csv is binary, the anomaly types are not available")
        y = _to_numeric_labels(y)
        if set(y.unique().tolist()) <= {0, 1}:
            raise ValueError("Annthyroid: y.csv is binary, the anomaly types are not available")
        X = _drop_leak_columns(_coerce_numeric_df(X), "annthyroid")
        cls = (y != y.mode().iloc[0]).astype(int)
    else:
        raise ValueError(f"no anomaly types for {name}")
    df = X.copy()
    df["Class"] = cls.values.astype(int)
    df["Subtype"] = np.where(cls.values == 1, y.values, -1).astype(int)
    return df


def _binary_labels(y):
    """y.csv as 0/1 when it is binary ('normal'/'anomaly' or 0/1); None otherwise."""
    if y.dtype.kind in "OUS":
        m = y.astype(str).str.lower().str.strip().map({"normal": 0, "anomaly": 1})
        return None if m.isna().any() else m.astype(int)
    u = set(pd.Series(y).dropna().unique().tolist())
    return y.astype(int) if u <= {0, 1} else None


SUBTYPE_DATASETS = ["Shuttle", "ECG5000", "Cardio", "Arrhythmia", "Annthyroid"]


def prepare_with_subtypes(name: str, seed: int, verbose=True):
    """Returns dict with Xtr, Xcal, Xte, ytr, ycal, yte and str, scal, ste (the type)."""
    df = _subtype_df(name)
    feats = df.drop(columns=["Class", "Subtype"])
    nun = feats.nunique(dropna=True)
    df = df[nun.index[nun > 1].tolist() + ["Class", "Subtype"]]
    df_tr, df_cal, df_te = make_splits(df, seed=seed)
    sub = {k: d["Subtype"].values for k, d in (("tr", df_tr), ("cal", df_cal), ("te", df_te))}
    df_tr, df_cal, df_te = (d.drop(columns=["Subtype"]) for d in (df_tr, df_cal, df_te))
    pp = TabularPreprocessor().fit(df_tr)
    out = {}
    for k, d in (("tr", df_tr), ("cal", df_cal), ("te", df_te)):
        X, _, y = pp.transform(d)
        out[f"X{k}"], out[f"y{k}"], out[f"s{k}"] = X, y, sub[k]
    if verbose:
        types = pd.Series(df.loc[df.Class == 1, "Subtype"]).value_counts().to_dict()
        print(f"{name}: N={len(df)} d={out['Xtr'].shape[1]} anomaly types={types} "
              f"| seed_split={seed}")
    return out


def prepare_creditcard_temporal(csv_path: str, seed: int = 0, verbose=True):
    """CreditCard in time order: 60% train, 20% calibration, 20% test."""
    raw = pd.read_csv(csv_path)
    order = np.argsort(raw["Time"].values, kind="stable")
    df = load_credit_csv(csv_path).iloc[order].reset_index(drop=True)
    n = len(df)
    a, b = int(0.6 * n), int(0.8 * n)
    df_tr, df_cal, df_te = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    pp = TabularPreprocessor().fit(df_tr)
    Xtr, _, ytr = pp.transform(df_tr)
    Xcal, _, ycal = pp.transform(df_cal)
    Xte, _, yte = pp.transform(df_te)
    if verbose:
        print(f"CreditCard-temporal: rho train={ytr.mean():.4f} cal={ycal.mean():.4f} "
              f"test={yte.mean():.4f} | init seed={seed}")
    return Xtr, Xcal, Xte, ytr, ycal, yte
