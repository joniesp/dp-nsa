"""Recover the original anomaly classes of ECG5000 and Annthyroid for the unseen-type
experiment (exp15), without changing the rows, features or binary labels used everywhere
else.

The copies in data/ecg5000 and data/annthyroid keep only the binary label. This script
reads the original files, matches every row of data/<name>/X.csv to its original row by
its feature values, checks that the binary label agrees, and writes data/<name>/types.csv
(one column, `type`: the original class of each row, in the order of X.csv).

Originals (downloaded into data/raw/ with --download, or placed there by hand):
  ECG5000     UCR archive: ECG5000_TRAIN.tsv and ECG5000_TEST.tsv (or the .txt versions);
              first column = class (1 normal; 2 R-on-T PVC, 3 SP, 4 PVC, 5 UB).
  Annthyroid  UCI Thyroid Disease: ann-train.data and ann-test.data; 21 attributes and
              the class in the last column (3 normal; 1 hyperfunction, 2 subnormal).

Usage:
  python scripts/build_type_labels.py --download     # fetch the originals, then build both
  python scripts/build_type_labels.py                # originals already in data/raw
  python scripts/build_type_labels.py ECG5000        # one

The script refuses to write if any row cannot be matched, or if more than 0.5% of the rows
are duplicates whose anomaly type cannot be told apart (those are reported).
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")


# Public sources of the originals; the first URL that works is used.
SOURCES = {
    "ECG5000": (["https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip",
                 "https://timeseriesclassification.com/aeon-toolkit/ECG5000.zip",
                 "http://www.timeseriesclassification.com/Downloads/ECG5000.zip"],
                ("ECG5000_TRAIN.txt", "ECG5000_TEST.txt", "ECG5000_TRAIN.tsv", "ECG5000_TEST.tsv")),
    "Annthyroid": (["https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip"],
                   ("ann-train.data", "ann-test.data")),
}
DIRECT = {  # single files, used if the archive above is not available
    "ann-train.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-train.data",
    "ann-test.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-test.data",
}


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _extract(zbytes, wanted, dest):
    """Extract the wanted members from a zip (searching nested zips too)."""
    import io
    import zipfile
    got = []
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if base in wanted and not os.path.exists(os.path.join(dest, base)):
                with open(os.path.join(dest, base), "wb") as f:
                    f.write(z.read(info))
                got.append(base)
            elif base.endswith(".zip"):
                got += _extract(z.read(info), wanted, dest)
    return got


def download(name):
    """Fetch the originals of one dataset into data/raw and record their provenance."""
    import json
    import urllib.request
    os.makedirs(RAW, exist_ok=True)
    urls, wanted = SOURCES[name]
    need = [w for w in wanted if not os.path.exists(os.path.join(RAW, w))]
    prov_path = os.path.join(RAW, "SOURCES.json")
    prov = json.load(open(prov_path)) if os.path.exists(prov_path) else {}
    if name == "ECG5000" and any(os.path.exists(os.path.join(RAW, w)) for w in wanted[:2]):
        need = []
    if not need:
        print(f"  {name}: originals already in {RAW}")
        return
    for url in urls:
        try:
            print(f"  {name}: downloading {url}")
            with urllib.request.urlopen(url, timeout=120) as r:
                got = _extract(r.read(), set(wanted), RAW)
            if got:
                for g in got:
                    prov[g] = {"url": url, "sha256": _sha256(os.path.join(RAW, g))}
                print(f"    extracted {got}")
                break
        except Exception as e:  # try the next source
            print(f"    failed: {e}")
    for w in wanted:
        if not os.path.exists(os.path.join(RAW, w)) and w in DIRECT:
            print(f"  {name}: downloading {DIRECT[w]}")
            urllib.request.urlretrieve(DIRECT[w], os.path.join(RAW, w))
            prov[w] = {"url": DIRECT[w], "sha256": _sha256(os.path.join(RAW, w))}
    json.dump(prov, open(prov_path, "w"), indent=2)


def _read_table(paths):
    frames = []
    for p in paths:
        if os.path.exists(p):
            frames.append(pd.read_csv(p, sep=r"[\s,]+", header=None, engine="python"))
    if not frames:
        raise FileNotFoundError(f"none of {paths} found")
    return pd.concat(frames, ignore_index=True)


def _key(row, dec):
    return tuple(np.round(np.asarray(row, dtype=float), dec))


def _match(Xcur, ybin, Xorig, cls_orig, normal, dec):
    """Map every row of Xcur to the class of an original row with identical features and the
    same binary label. Duplicate feature vectors are consumed one by one; a row counts as
    ambiguous only if the remaining candidates carry different anomaly types."""
    pool = defaultdict(list)
    for r, c in zip(Xorig, cls_orig):
        pool[_key(r, dec)].append(int(c))
    types, missing, ambiguous = [], 0, 0
    for r, yb in zip(Xcur, ybin):
        cand = pool.get(_key(r, dec), [])
        ok = [c for c in cand if (c not in normal) == bool(yb)]
        if not ok:
            missing += 1
            types.append(-9)
            continue
        if len(set(ok)) > 1:
            ambiguous += 1
        cand.remove(ok[0])
        types.append(ok[0])
    return np.array(types), missing, ambiguous


def ecg5000():
    ext = ".tsv" if os.path.exists(os.path.join(RAW, "ECG5000_TRAIN.tsv")) else ".txt"
    raw = _read_table([os.path.join(RAW, f"ECG5000_{part}{ext}") for part in ("TRAIN", "TEST")])
    cls = raw.iloc[:, 0].astype(float).astype(int).values
    Xo = raw.iloc[:, 1:].values
    X = pd.read_csv(os.path.join(DATA, "ecg5000", "X.csv")).apply(pd.to_numeric, errors="coerce").values
    if X.shape[1] != Xo.shape[1]:
        raise ValueError(f"ECG5000: {X.shape[1]} features in X.csv vs {Xo.shape[1]} in the originals")
    return X, Xo, cls, {1}, 4


def annthyroid():
    raw = _read_table([os.path.join(RAW, f) for f in ("ann-train.data", "ann-test.data")])
    raw = raw.dropna(axis=1, how="all")
    cls = raw.iloc[:, -1].astype(int).values
    feats = raw.iloc[:, :-1].astype(float)
    X = pd.read_csv(os.path.join(DATA, "annthyroid", "X.csv")).apply(pd.to_numeric, errors="coerce")
    # the ODDS copy keeps a subset of the 21 attributes: find each by its values
    cols = []
    for c in X.columns:
        v = np.sort(np.round(X[c].values.astype(float), 4))
        hit = [j for j in feats.columns
               if j not in cols and np.array_equal(np.sort(np.round(feats[j].values, 4)), v)]
        if len(hit) != 1:
            raise ValueError(f"Annthyroid: column {c!r} matches {len(hit)} original attributes")
        cols.append(hit[0])
    print(f"  Annthyroid: X.csv columns = original attributes {cols}")
    return X.values, feats[cols].values, cls, {3}, 4


BUILDERS = {"ECG5000": ("ecg5000", ecg5000), "Annthyroid": ("annthyroid", annthyroid)}


def build(name):
    folder, fn = BUILDERS[name]
    X, Xo, cls, normal, dec = fn()
    # binary label exactly as the paper's loader defines it (y.csv conventions differ:
    # the ECG5000 copy codes the normal class as 1)
    sys.path.insert(0, ROOT)
    import dpnsa.datasets as D
    D.DATA_DIR = DATA
    loader = {"ECG5000": D.load_ecg5000_df, "Annthyroid": D.load_annthyroid_df}[name]
    ybin = loader()["Class"].astype(int).values
    if len(ybin) != len(X):
        sys.exit(f"{name}: the loader returns {len(ybin)} rows, X.csv has {len(X)}")
    types, missing, ambiguous = _match(X, ybin, Xo, cls, normal, dec)
    print(f"{name}: {len(X)} rows, unmatched {missing}, "
          f"ambiguous anomaly type (duplicates) {ambiguous}")
    if missing or ambiguous > 0.005 * len(X):
        sys.exit(f"{name}: types.csv NOT written (fix the originals or the matching first)")
    counts = pd.Series(types[ybin == 1]).value_counts().sort_index().to_dict()
    print(f"  anomaly types: {counts}")
    out = os.path.join(DATA, folder, "types.csv")
    pd.DataFrame({"type": types}).to_csv(out, index=False)
    print(f"  -> {out}")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    for n in (args or list(BUILDERS)):
        if "--download" in sys.argv:
            download(n)
        build(n)
