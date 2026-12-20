"""Create a new frozen result set = the previous frozen set + the final unseen-type runs.

    python scripts/freeze_addendum.py results/runs/frozen_20261201 results/runs/frozen_20261204

1. Verifies the SHA256 of every file of the previous frozen set.
2. Copies it unchanged, except exp15_shift_results.csv, which is rebuilt as
   (previous rows without ECG5000 and Annthyroid, whose earlier runs had no type labels)
   + every partial results/runs/exp15_shift_types_{ECG5000,Annthyroid}_s*.csv.
3. Copies those partials into parciales/ and writes a new SHA256SUMS and a README with
   the row counts, so the provenance of every number stays auditable.

Nothing in the previous frozen set is modified.
"""
import glob
import hashlib
import os
import shutil
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.environ.get("DPNSA_RESULTS", os.path.join(ROOT, "results", "runs"))
NEW_DS = ("ECG5000", "Annthyroid")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(prev, new):
    if os.path.exists(new):
        sys.exit(f"{new} already exists; choose another name")
    sums = {}
    for line in open(os.path.join(prev, "SHA256SUMS"), encoding="utf-8"):
        h, f = line.split()
        if sha(os.path.join(prev, f)) != h:
            sys.exit(f"checksum mismatch in the previous frozen set: {f}")
        sums[f] = h
    print(f"previous frozen set OK ({len(sums)} files)")

    parts = sorted(p for ds in NEW_DS
                   for p in glob.glob(os.path.join(RUNS, f"exp15_shift_types_{ds}_s*.csv")))
    if not parts:
        sys.exit("no exp15_shift_types_{ECG5000,Annthyroid}_s*.csv partials found")
    add = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    err = add["Error"].notna().sum() if "Error" in add else 0
    print(f"new rows: {len(add)} from {len(parts)} partials ({err} with Error)")
    if err:
        print(add.loc[add["Error"].notna(), ["Dataset", "Seed", "Holdout", "Method", "Error"]]
              .head(20).to_string())
        sys.exit("fix or relaunch the failed jobs before freezing")

    shutil.copytree(prev, new)
    old = pd.read_csv(os.path.join(prev, "exp15_shift_results.csv"))
    kept = old[~old.Dataset.isin(NEW_DS)]
    out = pd.concat([kept, add], ignore_index=True)
    out.to_csv(os.path.join(new, "exp15_shift_results.csv"), index=False)
    os.makedirs(os.path.join(new, "parciales"), exist_ok=True)
    for p in parts:
        shutil.copy2(p, os.path.join(new, "parciales", os.path.basename(p)))

    files = sorted(f for f in os.listdir(new)
                   if os.path.isfile(os.path.join(new, f)) and f != "SHA256SUMS")
    with open(os.path.join(new, "SHA256SUMS"), "w", encoding="utf-8") as fh:
        for f in files:
            fh.write(f"{sha(os.path.join(new, f))}  {f}\n")
    with open(os.path.join(new, "README_addendum.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Created {datetime.now():%Y-%m-%d %H:%M} from {os.path.basename(prev)}.\n"
                 f"exp15_shift_results.csv: {len(old)} previous rows, {len(old) - len(kept)} "
                 f"dropped ({', '.join(NEW_DS)} without type labels), {len(add)} added "
                 f"from {len(parts)} partials. Every other file is unchanged.\n")
    print(f"-> {new}  (exp15: {len(out)} rows; types per dataset:")
    print(add.groupby("Dataset").Holdout.unique().to_string(), ")")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
