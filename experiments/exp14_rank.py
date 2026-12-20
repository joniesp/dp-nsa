"""Revision exp14 (comment 4): latent dimensional collapse.

Part A (regulariser): with the K selected on calibration, the repertoire is
trained with a VICReg-style variance/covariance penalty on the self latents
(dpnsa/core.py, variance_covariance_penalty) of weight beta in
{0, 0.01, 0.1, 1}; beta = 0 is the paper. Recorded: AUPRC/AUROC of both
rules and the spectral diagnostics (effective rank, r_eff / d_lat, condition
number) of the self covariances.

Part B (linear probes on the beta = 0 model): does the collapse discard
information that separates the anomalies? For clone 0, the latent vectors are
projected on the principal axes of the training self latents; logistic
regressions (class-balanced) are fitted on the calibration split and
evaluated on test with
  - all d_lat latent coordinates,
  - the top r = ceil(r_eff) principal components (the retained subspace),
  - the remaining d_lat - r components (the collapsed subspace),
  - the raw input features (reference).
If the collapsed subspace carries no more signal than chance, the collapse does
not remove discriminative information.

Environment: REV_DATASETS, REV_TAG, EXP14_BETAS (default 0,0.01,0.1,1).
"""

import math
import os
import sys
import traceback

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import (  # noqa: E402
    SEEDS, Results, Timer, ap_safe, both_scores, env_list, fit_dpnsa, load_splits, merge,
    select_k, selected_datasets
)
from baselines.deep import spectral_diagnostics, effective_rank  # noqa: E402

PREFIX = "exp14_rank"
BETAS = env_list("EXP14_BETAS", "0,0.01,0.1,1", float)


def probe_ap(Fcal, ycal, Fte, yte):
    if Fcal.shape[1] == 0 or ycal.sum() == 0:
        return np.nan
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit(Fcal, ycal)
    return ap_safe(yte, clf.decision_function(Fte))


def probes(model, Xtr, ytr, Xcal, ycal, Xte, yte):
    clone = model.models[0]
    Z0 = clone.embed(Xtr[ytr == 0])
    mu = Z0.mean(0)
    C = np.cov((Z0 - mu).T)
    ev, V = np.linalg.eigh(C)
    V = V[:, ::-1]
    r = int(min(max(math.ceil(effective_rank(C)), 1), C.shape[0]))
    Zc, Zt = clone.embed(Xcal) - mu, clone.embed(Xte) - mu
    Pc, Pt = Zc @ V, Zt @ V
    return dict(r_probe=r,
                probe_full=probe_ap(Zc, ycal, Zt, yte),
                probe_top=probe_ap(Pc[:, :r], ycal, Pt[:, :r], yte),
                probe_rest=probe_ap(Pc[:, r:], ycal, Pt[:, r:], yte),
                probe_input=probe_ap(Xcal, ycal, Xte, yte),
                chance=float(yte.mean()),
                var_share_top=float(ev[::-1][:r].sum() / max(ev.sum(), 1e-30)))


def run():
    res = Results(PREFIX, ["Dataset", "Seed", "beta"])
    print(f">>> EXP-14: rank  betas={BETAS}  -> {res.path}")
    for ds in selected_datasets():
        splits = load_splits(ds)
        d_in = splits[SEEDS[0]][0].shape[1]
        for s in SEEDS:
            Xtr, Xcal, Xte, ytr, ycal, yte = splits[s]
            if all(res.done(Dataset=ds, Seed=s, beta=b) for b in BETAS):
                continue
            k = select_k(d_in, Xtr, ytr, Xcal, ycal, s)
            for b in BETAS:
                if res.done(Dataset=ds, Seed=s, beta=b):
                    continue
                try:
                    with Timer() as t:
                        m = fit_dpnsa(d_in, Xtr, ytr, s, k, var_reg=b)
                    row = dict(Dataset=ds, Seed=s, beta=b, K=k, seconds=t.s,
                               **both_scores(m, Xte, yte), **spectral_diagnostics(m))
                    if b == 0:
                        row.update(probes(m, Xtr, ytr, Xcal, ycal, Xte, yte))
                    res.add(**row, Error="")
                    print(f"  {ds} s={s} beta={b:<5} PR {row['AUPRC_contrastive']:.4f}/"
                          f"{row['AUPRC_self_only']:.4f} r_eff {row['r_eff_mean']:.2f}"
                          + (f" probes full/top/rest {row['probe_full']:.3f}/"
                             f"{row['probe_top']:.3f}/{row['probe_rest']:.3f}" if b == 0 else ""))
                except Exception as e:
                    traceback.print_exc()
                    res.add(Dataset=ds, Seed=s, beta=b, Error=f"{type(e).__name__}: {e}")
                res.save()
    summary(res.frame())


def summary(df):
    ok = df[df.Error.fillna("") == ""] if "Error" in df else df
    if ok.empty:
        return
    print("\n=== AUPRC and effective rank by beta ===")
    print(ok.groupby("beta")[["AUPRC_contrastive", "AUPRC_self_only", "r_eff_mean",
                              "r_ratio"]].mean().round(4))
    print(ok.groupby(["Dataset", "beta"])["AUPRC_contrastive"].mean().unstack().round(4))
    p = ok[ok.beta == 0]
    if "probe_full" in p:
        print("\n=== Linear probes on the beta = 0 latent (test AUPRC) ===")
        print(p.groupby("Dataset")[["r_probe", "var_share_top", "probe_full", "probe_top",
                                    "probe_rest", "probe_input", "chance"]].mean().round(4))


if __name__ == "__main__":
    if "--merge" in sys.argv:
        df = merge(PREFIX)
        if df is not None:
            summary(df)
    else:
        run()
