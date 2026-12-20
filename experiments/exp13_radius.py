"""Revision exp13 (comment 3): choice of the ellipsoid radius R_k.

With the K selected on calibration (exp1 protocol, q = 0.95), the repertoire
is trained with
  - fixed quantiles q in {0.80, 0.90, 0.95, 0.99},
  - a contamination-aware quantile q = 1 - rho_train (clipped to [0.5, 0.999]),
  - split-conformal radii: the q = 0.95 model with every R_k replaced by the
    ceil((n_k + 1) 0.95) / n_k empirical quantile of the distances of the
    calibration normals assigned to component k (components with fewer than
    20 calibration normals keep their training radius),
and the calibration-selected quantile (the fixed q with the best calibration
AUPRC) is derived from the stored calibration AUPRC in the summary, at no
extra cost.

Besides the threshold-free AUROC/AUPRC of both rules, every row reports the
operating point that the radius itself defines (a sample is flagged when it
lies outside every self ellipsoid, s_self > 0): test false-positive rate,
recall, precision and F1, against the nominal false-rejection rate 1 - q.

Environment: REV_DATASETS, REV_TAG, EXP13_QS (default 0.80,0.90,0.95,0.99).
"""

import math
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import (  # noqa: E402
    SEEDS, Results, Timer, ap_safe, both_scores, env_list, fit_dpnsa, load_splits, merge,
    select_k, selected_datasets
)
from dpnsa.core import _assign  # noqa: E402

PREFIX = "exp13_radius"
QS = env_list("EXP13_QS", "0.80,0.90,0.95,0.99", float)
CONF_LEVEL = 0.95
CONF_MIN = 20


def operating_point(model, X, y):
    s = model.score(X, mode="self_only")
    flag = s > 0
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(FPR=fp / max(int((y == 0).sum()), 1), recall=rec, precision=prec,
                F1=2 * prec * rec / max(prec + rec, 1e-12))


@torch.no_grad()
def conformalize(model, Xcal, ycal, level=CONF_LEVEL):
    """Replace every self radius by a split-conformal quantile on calibration normals."""
    n_changed = 0
    for clone in model.models:
        comps = clone.params["P0"]
        Z = torch.from_numpy(clone.embed(Xcal[ycal == 0])).to(comps[0]["mu"].device)
        a = _assign(Z, comps)
        for j, c in enumerate(comps):
            Zj = Z[a == j]
            n = Zj.size(0)
            if n < CONF_MIN:
                continue
            diff = Zj - c["mu"]
            d = torch.sqrt(torch.clamp((diff @ c["Sinv"] * diff).sum(1), min=0))
            r = min(math.ceil((n + 1) * level) / n, 1.0)
            c["R"] = torch.quantile(d, r)
            n_changed += 1
    return n_changed


def run():
    res = Results(PREFIX, ["Dataset", "Seed", "Radius"])
    print(f">>> EXP-13: radius  q={QS} + contamination + conformal  -> {res.path}")
    for ds in selected_datasets():
        splits = load_splits(ds)
        d_in = splits[SEEDS[0]][0].shape[1]
        for s in SEEDS:
            Xtr, Xcal, Xte, ytr, ycal, yte = splits[s]
            rho = float(ytr.mean())
            q_c = float(np.clip(1 - rho, 0.5, 0.999))
            plan = [(f"q={q:.2f}", q) for q in QS] + [("contamination", q_c)]
            if all(res.done(Dataset=ds, Seed=s, Radius=r) for r, _ in plan + [("conformal", 0)]):
                continue
            try:
                k = select_k(d_in, Xtr, ytr, Xcal, ycal, s)
            except Exception:
                traceback.print_exc()
                continue
            for name, q in plan:
                if res.done(Dataset=ds, Seed=s, Radius=name) and not (
                        abs(q - CONF_LEVEL) < 1e-9 and not res.done(Dataset=ds, Seed=s,
                                                                    Radius="conformal")):
                    continue
                try:
                    with Timer() as t:
                        m = fit_dpnsa(d_in, Xtr, ytr, s, k, q=q)
                    base = dict(Dataset=ds, Seed=s, K=k, q=q, rho_train=rho,
                                nominal_FPR=1 - q, seconds=t.s)
                    cal = {f"AUPRC_cal_{tag}": ap_safe(ycal, m.score(Xcal, mode=mode))
                           for tag, mode in (("contrastive", "discriminative"),
                                             ("self_only", "self_only"))}
                    if not res.done(Dataset=ds, Seed=s, Radius=name):
                        res.add(Radius=name, **base, **cal, **both_scores(m, Xte, yte),
                                **operating_point(m, Xte, yte), Error="")
                        r = res.rows[-1]
                        print(f"  {ds} s={s} {name:14s} PR {r['AUPRC_contrastive']:.4f}/"
                              f"{r['AUPRC_self_only']:.4f} FPR {r['FPR']:.3f} "
                              f"(nominal {1 - q:.3f}) F1 {r['F1']:.3f}")
                    if abs(q - CONF_LEVEL) < 1e-9 and not res.done(Dataset=ds, Seed=s,
                                                                   Radius="conformal"):
                        nc = conformalize(m, Xcal, ycal)
                        res.add(Radius="conformal", **{**base, "nominal_FPR": 1 - CONF_LEVEL},
                                n_recalibrated=nc, **cal, **both_scores(m, Xte, yte),
                                **operating_point(m, Xte, yte), Error="")
                        r = res.rows[-1]
                        print(f"  {ds} s={s} {'conformal':14s} PR {r['AUPRC_contrastive']:.4f}/"
                              f"{r['AUPRC_self_only']:.4f} FPR {r['FPR']:.3f} "
                              f"(nominal 0.050) F1 {r['F1']:.3f}")
                except Exception as e:
                    traceback.print_exc()
                    res.add(Dataset=ds, Seed=s, Radius=name, Error=f"{type(e).__name__}: {e}")
                res.save()
    summary(res.frame())


def summary(df):
    ok = df[df.Error.fillna("") == ""] if "Error" in df else df
    if ok.empty:
        return
    fixed = ok[ok.Radius.str.startswith("q=")]
    if len(fixed):
        best = fixed.loc[fixed.groupby(["Dataset", "Seed"])["AUPRC_cal_contrastive"].idxmax()]
        best = best.assign(Radius="calibration-selected")
        ok = pd.concat([ok, best], ignore_index=True)
    cols = ["AUPRC_contrastive", "AUPRC_self_only", "FPR", "nominal_FPR", "recall", "F1"]
    print("\n=== Mean over datasets and seeds ===")
    print(ok.groupby("Radius")[cols].mean().round(4).to_string())
    print("\n=== AUPRC (contrastive) per dataset ===")
    print(ok.groupby(["Dataset", "Radius"])["AUPRC_contrastive"].mean().unstack().round(4))
    print("\n=== |test FPR - nominal| per dataset ===")
    ok = ok.assign(gap=(ok.FPR - ok.nominal_FPR).abs())
    print(ok.groupby(["Dataset", "Radius"])["gap"].mean().unstack().round(3))


if __name__ == "__main__":
    if "--merge" in sys.argv:
        df = merge(PREFIX)
        if df is not None:
            summary(df)
    else:
        run()
