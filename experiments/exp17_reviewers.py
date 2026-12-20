"""
EXP-17 — Additional analyses for reviewers 2 and 3 (revision, December 2026).

Part "mincomp" (reviewer 2, comment 9): sensitivity to the minimum size of a
    Self component. The paper estimates a component from as few as 3 latent
    samples in d_lat = 32 dimensions. The run is repeated with the minimum
    raised to d_lat + 1 = 33 and to 100 (env DPNSA_MIN_COMP, read by
    dpnsa.core), with K = 5 forced so that small components actually occur,
    and K = 1 as reference. Records AUPRC for both scoring rules and the sizes
    of the Self components that were estimated.

Part "saliency" (reviewer 2, comment 10): the attribution of Eq. (14)
    computed on the ensemble score (whose input gradient is the mean of the
    clone gradients, since every clone receives the same input), its agreement
    with the single-clone attribution and across seeds, and a deletion test of
    faithfulness: the top-k attributed attributes of each test anomaly are set
    to their training median and the drop of the ensemble score is compared
    with that of k attributes chosen at random.

Usage:
    DPNSA_MIN_COMP=33 REV_DATASETS=Cardio python experiments/exp17_reviewers.py --part mincomp
    python experiments/exp17_reviewers.py --part saliency
Outputs (RUNS_DIR): exp17_mincomp_<tag>.csv, exp17_saliency.csv, exp17_saliency_profiles.csv
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from dpnsa.paths import RUNS_DIR  # noqa: E402
from dpnsa import core  # noqa: E402
from dpnsa.ensemble import NSARepV23Ensemble  # noqa: E402
from experiments.revision_common import (  # noqa: E402
    ALL_DATASETS, selected_datasets, env_list)

SEEDS = env_list("DPNSA_SEEDS", "100,101,102,103,104", int)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ mincomp
def part_mincomp():
    tag = os.environ.get("REV_TAG", f"min{core.MIN_COMP}")
    out = os.path.join(RUNS_DIR, f"exp17_mincomp_{tag}.csv")
    ks = env_list("EXP17_K", "1,5", int)
    rows = []
    for ds in selected_datasets():
        for s in SEEDS:
            Xtr, Xcal, Xte, ytr, ycal, yte = ALL_DATASETS[ds](seed=s)
            for k in ks:
                try:
                    m = NSARepV23Ensemble(Xtr.shape[1], n_estimators=5, k=k, seed_start=s,
                                          verbose=False, score_mode='self_only',
                                          loss_mode='paper').fit(Xtr, ytr)
                    sizes = [c['n'] for det in m.models for c in det.params["P0"]]
                    rec = dict(Dataset=ds, Seed=s, K=k, MinComp=core.MIN_COMP,
                               n_comp_mean=np.mean([len(det.params["P0"]) for det in m.models]),
                               size_min=int(np.min(sizes)), size_median=float(np.median(sizes)),
                               frac_below_33=float(np.mean(np.array(sizes) < 33)), Error="")
                    for r in ("discriminative", "self_only"):
                        rec[f"AUPRC_{r}"] = average_precision_score(yte, m.score(Xte, mode=r))
                except Exception as e:  # keep the row, report the failure
                    rec = dict(Dataset=ds, Seed=s, K=k, MinComp=core.MIN_COMP,
                               Error=f"{type(e).__name__}: {e}")
                rows.append(rec)
                print(rec, flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved to {out}")


# ----------------------------------------------------------------- saliency
def _clone_score(det, x):
    """Self-only geometric score of one clone (min over Self components of d - R)."""
    z = det.enc(x)
    if isinstance(z, tuple):
        z = z[0]
    ds = []
    for c in det.params["P0"]:
        diff = z - c["mu"]
        d2 = (diff @ c["Sinv"] * diff).sum(dim=1)
        ds.append(torch.sqrt(torch.clamp(d2, min=1e-12)) - c["R"])
    return torch.stack(ds, dim=1).min(dim=1)[0]


def _ens_score(model, X):
    x = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        return torch.stack([_clone_score(d, x) for d in model.models]).mean(0).cpu().numpy()


def _attr(model, X, clone=None):
    """|x * grad_x S|, S the ensemble mean score (clone=None) or one clone's score."""
    for d in model.models:
        d.enc.eval()
    x = torch.tensor(X, dtype=torch.float32, device=DEVICE, requires_grad=True)
    dets = model.models if clone is None else [model.models[clone]]
    s = torch.stack([_clone_score(d, x) for d in dets]).mean(0)
    s.sum().backward()
    a = np.abs(x.grad.detach().cpu().numpy() * X)
    return a / (a.max(axis=1, keepdims=True) + 1e-12)


def part_saliency(ds="Cardio", n=100, ks=(1, 3, 5), n_rand=20):
    rows, prof = [], {}
    for s in SEEDS:
        Xtr, Xcal, Xte, ytr, ycal, yte = ALL_DATASETS[ds](seed=s)
        rng = np.random.RandomState(s)
        ia = rng.choice(np.where(yte == 1)[0], size=min(n, int(yte.sum())), replace=False)
        inn = rng.choice(np.where(yte == 0)[0], size=min(n, int((yte == 0).sum())), replace=False)
        m = NSARepV23Ensemble(Xtr.shape[1], n_estimators=5, k=1, seed_start=s, verbose=False,
                              score_mode='self_only', loss_mode='paper').fit(Xtr, ytr)
        A_ens, N_ens = _attr(m, Xte[ia]), _attr(m, Xte[inn])
        diff_ens = A_ens.mean(0) - N_ens.mean(0)
        prof[f"ensemble_s{s}"] = diff_ens
        for c in range(len(m.models)):
            dc = _attr(m, Xte[ia], c).mean(0) - _attr(m, Xte[inn], c).mean(0)
            prof[f"clone{c}_s{s}"] = dc
            rows.append(dict(Seed=s, Comparison=f"clone {c} vs ensemble",
                             Spearman=spearmanr(dc, diff_ens)[0]))
        # deletion test on the anomalies: set the top-k attributes to the training median
        med = np.median(Xtr, axis=0)
        base = _ens_score(m, Xte[ia])
        order = np.argsort(-A_ens, axis=1)
        for k in ks:
            Xd = Xte[ia].copy()
            for i in range(len(ia)):
                Xd[i, order[i, :k]] = med[order[i, :k]]
            drop_top = float(np.mean(base - _ens_score(m, Xd)))
            drops = []
            for _ in range(n_rand):
                Xr = Xte[ia].copy()
                for i in range(len(ia)):
                    j = rng.choice(Xr.shape[1], size=k, replace=False)
                    Xr[i, j] = med[j]
                drops.append(np.mean(base - _ens_score(m, Xr)))
            rows.append(dict(Seed=s, Comparison=f"deletion k={k}", DropTop=drop_top,
                             DropRandom=float(np.mean(drops)),
                             BaseScore=float(np.mean(base))))
        print(f"seed {s} done", flush=True)
    ens = [v for k_, v in prof.items() if k_.startswith("ensemble")]
    for i in range(len(ens)):
        for j in range(i + 1, len(ens)):
            rows.append(dict(Seed=-1, Comparison=f"ensemble seed {SEEDS[i]} vs {SEEDS[j]}",
                             Spearman=spearmanr(ens[i], ens[j])[0]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RUNS_DIR, "exp17_saliency.csv"), index=False)
    pd.DataFrame(prof).to_csv(os.path.join(RUNS_DIR, "exp17_saliency_profiles.csv"), index=False)
    print(df.groupby(df.Comparison.str.replace(r"\d+", "#", regex=True))
            [["Spearman", "DropTop", "DropRandom"]].mean().round(3).to_string())


def merge():
    """Merge the partial CSVs of the mincomp part (one per minimum size and dataset)."""
    import glob
    out = os.path.join(RUNS_DIR, "exp17_mincomp_results.csv")
    files = [f for f in glob.glob(os.path.join(RUNS_DIR, "exp17_mincomp_*.csv")) if f != out]
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(out, index=False)
        print(f"Merged {len(files)} files -> {out}  ({len(df)} rows)")


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["mincomp", "saliency"], required=True)
    a = ap.parse_args()
    part_mincomp() if a.part == "mincomp" else part_saliency()
