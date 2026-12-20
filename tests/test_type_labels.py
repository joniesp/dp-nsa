"""scripts/build_type_labels.py recovers the original classes regardless of row order and
resolves duplicate feature vectors through the binary label."""
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    spec = importlib.util.spec_from_file_location(
        "btl", os.path.join(HERE, "..", "scripts", "build_type_labels.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ecg5000_types_recovered(tmp_path):
    b = _load()
    rng = np.random.default_rng(0)
    (tmp_path / "raw").mkdir()
    (tmp_path / "ecg5000").mkdir()
    cls = rng.choice([1, 2, 3, 4], size=200)
    X = rng.normal(size=(200, 140))
    X[1], cls[0], cls[1] = X[0], 2, 1          # duplicate vector, different binary label
    pd.DataFrame(np.column_stack([cls, X])).to_csv(
        tmp_path / "raw" / "ECG5000_TRAIN.tsv", sep="\t", header=False, index=False)
    perm = rng.permutation(200)
    pd.DataFrame(X[perm]).to_csv(tmp_path / "ecg5000" / "X.csv", index=False)
    # as in the server copy: 1 = normal class, 0 = anomaly (the loader maps y != 1 to anomaly)
    pd.DataFrame({"y": (cls[perm] == 1).astype(int)}).to_csv(tmp_path / "ecg5000" / "y.csv", index=False)
    b.DATA, b.RAW = str(tmp_path), str(tmp_path / "raw")
    b.build("ECG5000")
    got = pd.read_csv(tmp_path / "ecg5000" / "types.csv")["type"].values
    assert (got == cls[perm]).all()
