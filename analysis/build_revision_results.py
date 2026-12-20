"""Assemble the result set of the revised manuscript from the frozen revision runs.

    python analysis/build_revision_results.py --frozen results/runs/frozen_20261201

Writes results/revision/ (or --out), a directory with the same file names as
results/paper/, so that analysis/make_tables.py and analysis/make_figures.py
regenerate every table, figure and in-text number of the revised paper with
DPNSA_PAPER_RESULTS=results/revision. Decisions (fixed on 2026-12-01, before
the grid8 results were seen, and recorded in the revision log):

  exp1_benchmark_results.csv   paper benchmark (10 datasets) + the four ADBench
                               datasets of the revision (InternetAds, Speech,
                               Backdoor, Census), same protocol.
  exp6_escasez_results.csv     label-scarcity sweep REPLACED by the matched
                               protocol of exp10 (calibration subsampled to the
                               training fraction, tuned baselines):
                                 DP-NSA / DP-NSA (self-only) = the 8-configuration
                                   search (grid8), the same search size as XGBoost;
                                 DP-NSA (K grid) / (K grid, self-only) = the
                                   3-configuration search, kept for the supplement;
                                 XGBoost, Tabular ResNet, Deep SAD = tuned, 150 epochs.
                               Label-free references (Deep SVDD, Deep MS-SVDD,
                               iForest, OCSVM) are taken from exp6 for the original
                               datasets and from exp1 for the new ones (identical
                               protocol: fitted once on the full training split).
                               DevNet (untuned) and DP-NSA (lambda=0) (whose K was
                               selected with the full calibration split) are not
                               part of the matched sweep and are left out.
                               The sweep covers the 13 datasets of exp10 (Census
                               was not swept).
  everything else              copied unchanged from results/paper.
"""

import argparse
import ast
import glob
import hashlib
import os
import shutil

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER = os.path.join(ROOT, "results", "paper")
NEW_BENCH = ["InternetAds", "Speech", "Backdoor", "Census"]
INVARIANT = ["Deep SVDD", "Deep MS-SVDD", "iForest", "OCSVM"]
RENAME10 = {"DP-NSA (grid8)": "DP-NSA",
            "DP-NSA (grid8, self-only)": "DP-NSA (self-only)",
            "DP-NSA": "DP-NSA (K grid)",
            "DP-NSA (self-only)": "DP-NSA (K grid, self-only)"}


def ok(df):
    return df[df.Error.fillna("").astype(str) == ""] if "Error" in df else df


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "revision"))
    a = ap.parse_args()
    fz, out = a.frozen, a.out
    os.makedirs(out, exist_ok=True)

    # integrity of the frozen set
    sums = os.path.join(fz, "SHA256SUMS")
    if os.path.exists(sums):
        for line in open(sums):
            h, f = line.split()
            assert sha(os.path.join(fz, f)) == h, f"checksum mismatch: {f}"
        print("frozen set: checksums OK")

    # unchanged paper results
    for f in glob.glob(os.path.join(PAPER, "*.csv")):
        if os.path.basename(f) not in ("exp1_benchmark_results.csv",
                                       "exp6_escasez_results.csv", "exp9_tendencia.csv"):
            shutil.copy(f, out)

    # benchmark: paper + new datasets
    b0 = ok(pd.read_csv(os.path.join(PAPER, "exp1_benchmark_results.csv")))
    b1 = ok(pd.read_csv(os.path.join(fz, "exp1_benchmark_results.csv")))
    b1 = b1[b1.Dataset.isin(NEW_BENCH)]
    bench = pd.concat([b0, b1], ignore_index=True)
    bench.to_csv(os.path.join(out, "exp1_benchmark_results.csv"), index=False)
    print(f"benchmark: {bench.Dataset.nunique()} datasets, {len(bench)} rows")

    # label-scarcity sweep under the matched protocol
    e10 = ok(pd.read_csv(os.path.join(fz, "exp10_tuned_results.csv")))
    e10 = e10.assign(Method=e10.Method.replace(RENAME10))

    def k_of(c):
        try:
            v = ast.literal_eval(c)
            return v.get("k") if isinstance(v, dict) else None
        except Exception:
            return int(str(c).split("=")[1]) if str(c).startswith("K=") else None
    sweep = e10.assign(K=e10.Config.map(k_of), n_P1=None, invariant=False)
    sweep = sweep[["Dataset", "Method", "Frac", "n_anom_train", "Seed", "AUROC", "AUPRC",
                   "K", "n_P1", "d_in", "invariant", "Error"]]

    e6 = ok(pd.read_csv(os.path.join(PAPER, "exp6_escasez_results.csv")))
    inv_old = e6[e6.Method.isin(INVARIANT)]
    new_ds = sorted(set(sweep.Dataset) - set(e6.Dataset))
    rows = []
    for _, r in b1[b1.Dataset.isin(new_ds) &
                   b1.Method.isin(INVARIANT)].iterrows():
        for f in sorted(sweep.Frac.unique()):
            rows.append(dict(Dataset=r.Dataset, Method=r.Method, Frac=f, n_anom_train=None,
                             Seed=r.Seed, AUROC=r.AUROC, AUPRC=r.AUPRC, K=None, n_P1=None,
                             d_in=r.d_in, invariant=True, Error=""))
    inv_new = pd.DataFrame(rows)
    full = pd.concat([sweep, inv_old[sweep.columns], inv_new[sweep.columns]],
                     ignore_index=True)
    full.to_csv(os.path.join(out, "exp6_escasez_results.csv"), index=False)
    cov = full.groupby("Method").Dataset.nunique()
    print(f"sweep: {full.Dataset.nunique()} datasets; datasets per method:\n{cov.to_string()}")
    assert cov.nunique() == 1, "every method of the sweep must cover the same datasets"
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
