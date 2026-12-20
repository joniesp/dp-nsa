"""Revision exp15 (comment 6): unseen anomaly types and covariate shift.

Mode 'types' (default). Datasets whose anomaly class is a union of
identifiable types (Shuttle, ECG5000, Cardio, Arrhythmia; Annthyroid when its
y.csv keeps the classes). For every type h with at least EXP15_MIN_TYPE
anomalies, the anomalies of type h are removed from the training and the
calibration splits (so K is also chosen without them) and kept in test. The
reference run (holdout = none) sees every type. Test AUPRC is reported on
  - normals + type h            (unseen when h is held out),
  - normals + the other types   (seen),
  - the whole test split,
so the cost of not having seen a type is AUPRC(h | h held out) minus
AUPRC(h | reference). Types are grouped as listed in EXP15_GROUPS when they
are too small on their own (Arrhythmia).

Mode 'temporal'. CreditCard split in time order (dpnsa/datasets_extra.py):
train on the first 60% of the transactions, calibrate on the next 20%, test on
the last 20%; the seeds only change the initialisation. Compare with the
random split of exp1.

Methods: DP-NSA (contrastive and self-only rules of one fit), its one-class
variant (lambda = 0), XGBoost, Tabular ResNet, Deep SAD, DevNet, Deep SVDD and
iForest, with the settings of exp6.

Environment: REV_DATASETS, REV_TAG, EXP15_MODE (types | temporal),
EXP15_METHODS, EXP15_MIN_TYPE (default 30).
"""

import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import (  # noqa: E402
    CREDIT_PATH, SEEDS, Results, Timer, ap_safe, auc_safe, env_list, fit_dpnsa, infer,
    merge, select_k
)
from experiments.exp6_label_scarcity import build, fit_model, TAG_ONEC  # noqa: E402
from dpnsa.datasets_extra import (  # noqa: E402
    SUBTYPE_DATASETS, prepare_with_subtypes, prepare_creditcard_temporal
)

PREFIX = "exp15_shift"
MODE = os.environ.get("EXP15_MODE", "types")
MIN_TYPE = int(os.environ.get("EXP15_MIN_TYPE", 30))
ALL_METHODS = ["DP-NSA", TAG_ONEC, "XGBoost", "TabularResNet", "DeepSAD", "DevNet",
               "Deep SVDD", "iForest"]
_MF = [m.replace(" ", "") for m in env_list("EXP15_METHODS", ",".join(ALL_METHODS))]
METHODS = [m for m in ALL_METHODS if m.replace(" ", "") in _MF]   # spaces optional
UNSUP = {"Deep SVDD", "iForest"}          # never see anomaly labels
# Arrhythmia classes are tiny: grouped into clinically related blocks
# (UCI codes: 3, 4 old anterior / inferior myocardial infarction; 5 sinus
# tachycardia, 7 PVC, 8 supraventricular premature contraction, 9 left bundle
# branch block, 14 left ventricular hypertrophy, 15 atrial fibrillation)
GROUPS = {"Arrhythmia": {"old_MI(3,4)": [3, 4],
                         "rhythm_conduction(5,7,8,9,14,15)": [5, 7, 8, 9, 14, 15]}}


def type_groups(name, sub_all):
    if name in GROUPS:
        return GROUPS[name]
    vals, cnt = np.unique(sub_all[sub_all >= 0], return_counts=True)
    return {str(v): [int(v)] for v, c in zip(vals, cnt) if c >= MIN_TYPE}


def fit_predict(method, d_in, Xtr, ytr, Xcal, ycal, Xte, seed):
    """Dict rule -> test scores, plus the K used by DP-NSA."""
    if method == "DP-NSA":
        k = select_k(d_in, Xtr, ytr, Xcal, ycal, seed)
        m = fit_dpnsa(d_in, Xtr, ytr, seed, k)
        return {"DP-NSA": m.score(Xte, mode="discriminative"),
                "DP-NSA (self-only)": m.score(Xte, mode="self_only")}, k
    if method == TAG_ONEC:
        k = select_k(d_in, Xtr, ytr, Xcal, ycal, seed, lambda_rep=0.0)
        m = fit_dpnsa(d_in, Xtr, ytr, seed, k, lambda_rep=0.0)
        return {TAG_ONEC: m.score(Xte, mode="self_only")}, k
    model = fit_model(method, build(method, d_in, seed, 1), Xtr, ytr)
    return {method: infer(model, Xte)}, np.nan


def run_types(res):
    names = [d.strip() for d in os.environ.get("REV_DATASETS", "").split(",") if d.strip()] \
        or SUBTYPE_DATASETS
    for ds in names:
        try:
            splits = {s: prepare_with_subtypes(ds, s) for s in SEEDS}
        except Exception as e:
            print(f"  [skip] {ds}: {e}")
            continue
        sp0 = splits[SEEDS[0]]
        groups = type_groups(ds, np.concatenate([sp0["str"], sp0["scal"], sp0["ste"]]))
        print(f"  {ds}: types evaluated {groups}")
        d_in = sp0["Xtr"].shape[1]
        for s in SEEDS:
            sp = splits[s]
            for hold in ["none"] + list(groups):
                held = groups.get(hold, [])
                for method in METHODS:
                    if method in UNSUP and hold != "none":
                        continue        # identical to the reference: labels unused
                    if res.done(Dataset=ds, Seed=s, Holdout=hold, Method=method):
                        continue
                    try:
                        keep_tr = ~np.isin(sp["str"], held)
                        keep_cal = ~np.isin(sp["scal"], held)
                        with Timer() as t:
                            scores, k = fit_predict(
                                method, d_in, sp["Xtr"][keep_tr], sp["ytr"][keep_tr],
                                sp["Xcal"][keep_cal], sp["ycal"][keep_cal], sp["Xte"], s)
                        yte, ste = sp["yte"], sp["ste"]
                        for rule, sc in scores.items():
                            base = dict(Dataset=ds, Seed=s, Holdout=hold, Method=method,
                                        Rule=rule, K=k, seconds=t.s, Error="")
                            res.add(**base, Eval="all", AUPRC=ap_safe(yte, sc),
                                    AUROC=auc_safe(yte, sc))
                            for g, cls in groups.items():
                                m = (yte == 0) | np.isin(ste, cls)
                                res.add(**base, Eval=g,
                                        Seen=(g != hold), AUPRC=ap_safe(yte[m], sc[m]),
                                        AUROC=auc_safe(yte[m], sc[m]))
                            if hold != "none":
                                m = (yte == 0) | ((yte == 1) & ~np.isin(ste, held))
                                res.add(**base, Eval="seen_types",
                                        AUPRC=ap_safe(yte[m], sc[m]), AUROC=auc_safe(yte[m], sc[m]))
                        print(f"  {ds} s={s} holdout={hold:18s} {method:20s} "
                              + " ".join(f"{r}: all {ap_safe(sp['yte'], sc):.3f}"
                                         for r, sc in scores.items()))
                    except Exception as e:
                        traceback.print_exc()
                        res.add(Dataset=ds, Seed=s, Holdout=hold, Method=method,
                                Error=f"{type(e).__name__}: {e}")
                    res.save()


def run_temporal(res):
    Xtr, Xcal, Xte, ytr, ycal, yte = prepare_creditcard_temporal(CREDIT_PATH)
    d_in = Xtr.shape[1]
    for s in SEEDS:
        for method in METHODS:
            if res.done(Dataset="CreditCard-temporal", Seed=s, Holdout="temporal", Method=method):
                continue
            try:
                with Timer() as t:
                    scores, k = fit_predict(method, d_in, Xtr, ytr, Xcal, ycal, Xte, s)
                for rule, sc in scores.items():
                    res.add(Dataset="CreditCard-temporal", Seed=s, Holdout="temporal",
                            Method=method, Rule=rule, K=k, seconds=t.s, Eval="all",
                            AUPRC=ap_safe(yte, sc), AUROC=auc_safe(yte, sc), Error="")
                    print(f"  temporal s={s} {rule:20s} PR {res.rows[-1]['AUPRC']:.4f}")
            except Exception as e:
                traceback.print_exc()
                res.add(Dataset="CreditCard-temporal", Seed=s, Holdout="temporal",
                        Method=method, Error=f"{type(e).__name__}: {e}")
            res.save()


def summary(df):
    ok = df[df.Error.fillna("") == ""] if "Error" in df else df
    if ok.empty:
        return
    t = ok[ok.Holdout == "temporal"]
    if len(t):
        print("\n=== CreditCard, temporal split (AUPRC) ===")
        print(t.groupby("Rule")["AUPRC"].agg(["mean", "std"]).round(4))
    ty = ok[(ok.Holdout != "temporal")]
    if ty.empty:
        return
    import pandas as pd
    ref = ty[ty.Holdout == "none"].groupby(["Dataset", "Rule", "Eval"])["AUPRC"].mean()
    rows = []
    for (d, rule, ev), r in ref.items():
        if ev in ("all", "seen_types"):
            continue
        h = ty[(ty.Dataset == d) & (ty.Rule == rule) & (ty.Holdout == ev) & (ty.Eval == ev)]
        if rule in UNSUP:
            un = r                    # no labels: holding a type out changes nothing
        elif h.empty:
            continue
        else:
            un = h.AUPRC.mean()
        rows.append(dict(Dataset=d, Rule=rule, Type=ev, seen_ref=r, unseen=un, cost=un - r))
    if not rows:
        return
    tab = pd.DataFrame(rows)
    print("\n=== AUPRC on a type when it is held out (unseen) vs seen (reference) ===")
    print(tab.round(4).to_string(index=False))
    print("\n=== Mean over datasets and types ===")
    print(tab.groupby("Rule")[["unseen", "seen_ref", "cost"]].mean()
          .sort_values("unseen", ascending=False).round(4))

if __name__ == "__main__":
    if "--merge" in sys.argv:
        df = merge(PREFIX)
        if df is not None:
            summary(df)
    else:
        res = Results(PREFIX, ["Dataset", "Seed", "Holdout", "Method"])
        print(f">>> EXP-15: shift  mode={MODE}  methods={METHODS}  -> {res.path}")
        run_temporal(res) if MODE == "temporal" else run_types(res)
        summary(res.frame())
