"""Experiment 10: label scarcity with matched tuning budgets (revision R1).

Answers two reviewer points at once:

* Minor 7. The calibration partition is subsampled to the same labelling
  fraction as the training partition (same floor, own seed), so no
  supervision from the abundant regime reaches the scarce one. In exp6 the
  choice of K used every calibration anomaly at every fraction.
* Major 5. Every label-consuming method selects its configuration on that
  same subsampled calibration partition, at every fraction:
    - DP-NSA:          K in K_GRID                       (3 configurations)
    - XGBoost:         depth x learning rate x trees     (8 configurations)
    - Tabular ResNet:  learning rate x width             (3 configurations)
    - Deep SAD:        learning rate x eta               (3 configurations)
  The deep baselines train for EXP10_EPOCHS (default 150), the same number of
  epochs DP-NSA spends over its five clones (5 x 30). Wall-clock time of the
  whole search plus the final model and the number of configurations
  evaluated are recorded for every method.

Selection criterion: AUPRC on the subsampled calibration partition; the
selected model is evaluated on the untouched test partition.

Environment: EXP10_DATASETS, EXP10_TAG, EXP10_METHODS, EXP10_EPOCHS,
DPNSA_SEEDS, DPNSA_M, DPNSA_K_GRID, DPNSA_M_SELECT, EXP6_MIN_ANOM.
"""

import os
import sys
import time
import itertools
import traceback

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from dpnsa.paths import RUNS_DIR  # noqa: E402
from dpnsa.ensemble import NSARepV23Ensemble  # noqa: E402
from baselines.shallow import XGBoostBalancedWrapper  # noqa: E402
from baselines.deep import TabResNetWrapper, DeepSADWrapper  # noqa: E402
from experiments.exp6_label_scarcity import (  # noqa: E402
    ALL_DATASETS, SEEDS, FRACTIONS, MIN_ANOM, M_ENS, K_GRID, M_SELECT,
    subsample_anomalies, infer,
)
from xgboost import XGBClassifier  # noqa: E402

os.makedirs(RUNS_DIR, exist_ok=True)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))

TAG = os.environ.get("EXP10_TAG", "all")
EPOCHS = int(os.environ.get("EXP10_EPOCHS", 150))
DS_FILTER = [d.strip() for d in os.environ.get("EXP10_DATASETS", "").split(",") if d.strip()]
from dpnsa.datasets_extra import EXTRA_DATASETS  # noqa: E402
ALL_DATASETS = {**ALL_DATASETS, **{k: v for k, v in EXTRA_DATASETS.items() if k in DS_FILTER}}
# DP-NSA with the same search size as XGBoost (8): K x radius quantile x shrinkage.
# Method name "DP-NSA-grid8"; not in the default list (revision, matched budget).
DPNSA_GRID8 = [dict(k=k, q=q, alpha=a) for k in (1, 3) for q in (0.80, 0.95)
               for a in (0.01, 0.1)]

METHODS = [m.strip() for m in os.environ.get(
    "EXP10_METHODS", "DP-NSA,XGBoost,TabularResNet,DeepSAD").split(",") if m.strip()]
# Revision, reviewers 2 and 3 (variants of the same protocol; written to exp10x_*
# so they never enter the merge of the main sweep):
#   EXP10_FRACTIONS  comma-separated subset of the fractions (default: all six)
#   EXP10_CONTAM=1   the anomalies left out of the labelled budget stay in the
#                    training and calibration partitions as unlabelled (label 0)
#                    instead of being removed (reviewer 2, comments 4 and 11)
#   EXP10_PLE=1      inputs re-encoded with piecewise-linear threshold features
#                    fitted on the training split (reviewer 3, comment 1)
#   DPNSA_GROUP_SPLIT=1 (dpnsa.datasets) duplicate-aware partition (reviewer 2, comment 8)
CONTAM = os.environ.get("EXP10_CONTAM", "0") == "1"
PLE = os.environ.get("EXP10_PLE", "0") == "1"
GROUP = os.environ.get("DPNSA_GROUP_SPLIT", "0") == "1"
PLE_BINS = int(os.environ.get("EXP10_PLE_BINS", 16))
if os.environ.get("EXP10_FRACTIONS"):
    FRACTIONS = [float(f) for f in os.environ["EXP10_FRACTIONS"].split(",") if f.strip()]
VARIANT = CONTAM or PLE or GROUP or bool(os.environ.get("EXP10_FRACTIONS"))
OUT_CSV = os.path.join(RUNS_DIR, f"exp10{'x' if VARIANT else ''}_tuned_{TAG}.csv")

XGB_GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=n)
            for d, lr, n in itertools.product((3, 6), (0.05, 0.3), (100, 400))]
RESNET_GRID = [dict(lr=1e-3, hidden_dim=128), dict(lr=3e-4, hidden_dim=128),
               dict(lr=1e-3, hidden_dim=256)]
SAD_GRID = [dict(lr=1e-3, eta=1.0), dict(lr=1e-4, eta=1.0), dict(lr=1e-3, eta=0.1)]


class TunedXGB(XGBoostBalancedWrapper):
    def __init__(self, random_state, **hp):
        super().__init__(random_state=random_state)
        self.hp = hp

    def fit(self, X, y):
        neg, pos = np.sum(y == 0), np.sum(y == 1)
        self.model = XGBClassifier(scale_pos_weight=neg / pos if pos else 1.0,
                                   random_state=self.random_state, eval_metric='logloss',
                                   n_jobs=-1, **self.hp)
        self.model.fit(X, y)
        return self


def candidates(name, d_in, seed):
    if name == "XGBoost":
        return [(hp, lambda hp=hp: TunedXGB(seed, **hp)) for hp in XGB_GRID]
    if name == "TabularResNet":
        return [(hp, lambda hp=hp: TabResNetWrapper(d_in, epochs=EPOCHS, seed=seed, **hp))
                for hp in RESNET_GRID]
    if name == "DeepSAD":
        return [(hp, lambda hp=hp: DeepSADWrapper(d_in, epochs=EPOCHS, seed=seed, **hp))
                for hp in SAD_GRID]
    raise ValueError(name)


def tpr_at_fpr(y, s, fpr_max):
    """Recall at the largest threshold whose false-positive rate does not exceed fpr_max."""
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_max
    return float(tpr[ok].max()) if ok.any() else 0.0


def ops(y, s):
    """Operating-point metrics (reviewer 2, comment 12)."""
    return dict(TPR_FPR1=tpr_at_fpr(y, s, 0.01), TPR_FPR5=tpr_at_fpr(y, s, 0.05))


def ple_encoder(Xtr, bins=PLE_BINS):
    """Piecewise-linear encoding on training quantiles: feature j becomes
    clip((x - e_t) / (e_{t+1} - e_t), 0, 1) for each of its quantile bins t."""
    edges = []
    for j in range(Xtr.shape[1]):
        e = np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, bins + 1)))
        edges.append(e if len(e) > 1 else np.array([e[0], e[0] + 1.0]))

    def enc(X):
        cols = []
        for j, e in enumerate(edges):
            lo, hi = e[:-1], e[1:]
            cols.append(np.clip((X[:, [j]] - lo) / (hi - lo), 0.0, 1.0))
        return np.hstack(cols).astype(np.float32)
    return enc


def ap_safe(y, s):
    return average_precision_score(y, s) if y.sum() > 0 else np.nan


def run():
    datasets = ({k: v for k, v in ALL_DATASETS.items() if k in DS_FILTER}
                if DS_FILTER else ALL_DATASETS)
    print(">>> EXP-10: LABEL SCARCITY WITH MATCHED TUNING <<<")
    print(f"    methods={METHODS}  epochs(deep)={EPOCHS}  M={M_ENS}  K_grid={K_GRID}")
    print(f"    calibration subsampled to the training fraction (floor {MIN_ANOM})")
    print(f"    fractions={FRACTIONS}  contaminated={CONTAM}  PLE={PLE}  group_split={GROUP}")
    print(f"    output -> {OUT_CSV}\n")
    records = []
    for ds_name, loader in datasets.items():
        print(f"\n=== {ds_name} " + "=" * 45)
        splits = {s: loader(seed=s) for s in SEEDS}
        if PLE:
            for s_ in SEEDS:
                Xtr_, Xcal_, Xte_, ytr_, ycal_, yte_ = splits[s_]
                e = ple_encoder(Xtr_)
                splits[s_] = (e(Xtr_), e(Xcal_), e(Xte_), ytr_, ycal_, yte_)
        d_in = splits[SEEDS[0]][0].shape[1]
        for frac in FRACTIONS:
            for m_name in METHODS:
                prs = []
                for s in SEEDS:
                    Xtr, Xcal, Xte, ytr, ycal, yte = splits[s]
                    d_in = Xtr.shape[1]  # PLE: the encoded width can differ by seed
                    mtr, n_tr = subsample_anomalies(ytr, frac, seed=s)
                    mcal, n_cal = subsample_anomalies(ycal, frac, seed=s + 10_000)
                    if CONTAM:
                        # unlabelled anomalies stay in, labelled as normal
                        Xs, ys = Xtr, np.where(mtr, ytr, 0)
                        Xc, yc = Xcal, np.where(mcal, ycal, 0)
                    else:
                        Xs, ys, Xc, yc = Xtr[mtr], ytr[mtr], Xcal[mcal], ycal[mcal]
                    base = dict(Dataset=ds_name, Frac=frac, Seed=s, n_anom_train=n_tr,
                                n_anom_cal=n_cal, d_in=d_in, Error="",
                                n_unlab_anom_train=int(((ytr == 1) & ~mtr).sum()) if CONTAM else 0,
                                Contam=int(CONTAM), PLE=int(PLE), GroupSplit=int(GROUP))
                    t0 = time.time()
                    try:
                        if m_name == "DP-NSA":
                            best = (-np.inf, K_GRID[0])
                            for k in K_GRID:
                                m = NSARepV23Ensemble(d_in, n_estimators=M_SELECT, k=k,
                                                      seed_start=s, verbose=False,
                                                      score_mode='self_only',
                                                      loss_mode='paper').fit(Xs, ys)
                                ap = ap_safe(yc, m.score(Xc, mode='self_only'))
                                if ap > best[0]:
                                    best = (ap, k)
                            model = NSARepV23Ensemble(d_in, n_estimators=M_ENS, k=best[1],
                                                      seed_start=s, verbose=False,
                                                      score_mode='self_only',
                                                      loss_mode='paper').fit(Xs, ys)
                            secs = time.time() - t0
                            for tag, mode in (("DP-NSA", 'discriminative'),
                                              ("DP-NSA (self-only)", 'self_only')):
                                sc = model.score(Xte, mode=mode)
                                records.append(dict(base, Method=tag, Config=f"K={best[1]}",
                                                    n_configs=len(K_GRID), seconds=secs,
                                                    AUROC=roc_auc_score(yte, sc),
                                                    AUPRC=average_precision_score(yte, sc),
                                                    **ops(yte, sc)))
                            prs.append(records[-2]["AUPRC"])
                        elif m_name == "DP-NSA-grid8":
                            # Same search size as XGBoost: K x radius quantile x shrinkage,
                            # each rule choosing its own configuration on the calibration split.
                            best = {r: (-np.inf, None) for r in ("discriminative", "self_only")}
                            for cfg in DPNSA_GRID8:
                                m = NSARepV23Ensemble(d_in, n_estimators=M_SELECT, seed_start=s,
                                                      verbose=False, score_mode='self_only',
                                                      loss_mode='paper', **cfg).fit(Xs, ys)
                                for r in best:
                                    ap = ap_safe(yc, m.score(Xc, mode=r))
                                    if ap > best[r][0] or best[r][1] is None:
                                        best[r] = (ap, cfg)
                            finals = {}
                            for r, (_, cfg) in best.items():
                                key = tuple(sorted(cfg.items()))
                                if key not in finals:
                                    finals[key] = NSARepV23Ensemble(
                                        d_in, n_estimators=M_ENS, seed_start=s, verbose=False,
                                        score_mode='self_only', loss_mode='paper', **cfg).fit(Xs, ys)
                            secs = time.time() - t0
                            for tag, r in (("DP-NSA (grid8)", "discriminative"),
                                           ("DP-NSA (grid8, self-only)", "self_only")):
                                cfg = best[r][1]
                                sc = finals[tuple(sorted(cfg.items()))].score(Xte, mode=r)
                                records.append(dict(base, Method=tag, Config=str(cfg),
                                                    n_configs=len(DPNSA_GRID8), seconds=secs,
                                                    AUROC=roc_auc_score(yte, sc),
                                                    AUPRC=average_precision_score(yte, sc),
                                                    **ops(yte, sc)))
                            prs.append(records[-2]["AUPRC"])
                        else:
                            best = (-np.inf, None, None)
                            cands = candidates(m_name, d_in, s)
                            for hp, make in cands:
                                m = make().fit(Xs, ys)
                                ap = ap_safe(yc, infer(m, Xc))
                                if ap > best[0] or best[2] is None:
                                    best = (ap, hp, m)
                            secs = time.time() - t0
                            sc = infer(best[2], Xte)
                            records.append(dict(base, Method=m_name, Config=str(best[1]),
                                                n_configs=len(cands), seconds=secs,
                                                AUROC=roc_auc_score(yte, sc),
                                                AUPRC=average_precision_score(yte, sc),
                                                **ops(yte, sc)))
                            prs.append(records[-1]["AUPRC"])
                    except Exception as e:
                        traceback.print_exc()
                        records.append(dict(base, Method=m_name, Config="", n_configs=np.nan,
                                            seconds=time.time() - t0, AUROC=np.nan,
                                            AUPRC=np.nan, Error=f"{type(e).__name__}: {e}"))
                print(f"    frac={frac:<5} {m_name:15s} PR {np.nanmean(prs):.4f}"
                      f" +- {np.nanstd(prs):.4f}")
                pd.DataFrame(records).to_csv(OUT_CSV, index=False)
    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)
    summary(df)
    print(f"\nSaved to: {OUT_CSV}")


def summary(df):
    """Console summary, printed at the end of a run and after --merge."""
    ok = df.dropna(subset=["AUPRC"])
    piv = ok.groupby(["Frac", "Method"])["AUPRC"].mean().unstack().sort_index(ascending=False)
    print("\n=== Mean AUPRC per fraction (tuned, calibration subsampled) ===")
    print(piv.round(4).to_string())
    print("\n=== Degradation 100% -> 1% ===")
    for c in piv.columns:
        if 1.0 not in piv.index or 0.01 not in piv.index:
            break
        hi, lo = piv.loc[1.0, c], piv.loc[0.01, c]
        print(f"  {c:22s} {hi:.4f} -> {lo:.4f}  ({100*(lo-hi)/hi:+.1f}%)")
    print("\n=== Mean wall-clock seconds per fit (search included) and configurations ===")
    print(ok.groupby("Method")[["seconds", "n_configs"]].mean().round(1).to_string())


def merge():
    """Merge the partial CSVs of a parallel run (one per dataset group / method)."""
    import glob
    out = os.path.join(RUNS_DIR, "exp10_tuned_results.csv")
    files = [f for f in glob.glob(os.path.join(RUNS_DIR, "exp10_tuned_*.csv")) if f != out]
    if not files:
        print("No partial files to merge.")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"Merged {len(files)} files -> {out}  ({len(df)} rows)")
    missing = set(ALL_DATASETS) - set(df.Dataset.unique())
    if missing:
        print(f"[WARNING] missing datasets: {sorted(missing)}")
    summary(df)


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
    else:
        run()
