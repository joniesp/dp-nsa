"""Revision exp11 (comment 1): empirical behaviour of the alternating scheme.

For every dataset and seed, K is chosen on calibration as in exp1; the
repertoire is then trained with T_re in {5, 10, 20, 50, 100} (20 is the
setting of the paper) for the selected K and for K = 5, which forces
several components and therefore K-Centers reassignments. Every fit records:

  exp11_convergence_<tag>.csv  test AUPRC/AUROC of both rules per T_re, K
  exp11_trace_<tag>.csv.gz     one row per re-estimation and clone: mean
                               training loss since the previous re-estimation,
                               loss of the current batch under the old and the
                               new geometry (jump), surrogate loss on a fixed
                               probe set, fraction of probe self samples that
                               change ellipsoid, relative change of radii and
                               centroids (dpnsa/core.py, _Tracer)

Environment: REV_DATASETS, REV_TAG, DPNSA_SEEDS, EXP11_TRE (default
5,10,20,50,100), EXP11_KFORCED (default 5).
"""

import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import (  # noqa: E402
    RUNS_DIR, TAG, SEEDS, Results, Timer, both_scores, env_list, fit_dpnsa, load_splits,
    merge, select_k, selected_datasets
)

PREFIX = "exp11_convergence"
TRE = env_list("EXP11_TRE", "5,10,20,50,100", int)
K_FORCED = int(os.environ.get("EXP11_KFORCED", 5))
TRACE_PATH = os.path.join(RUNS_DIR, f"exp11_trace_{TAG}.csv.gz")


def run():
    res = Results(PREFIX, ["Dataset", "Seed", "K_protocol", "T_re"])
    traces = [pd.read_csv(TRACE_PATH)] if os.path.exists(TRACE_PATH) else []
    print(f">>> EXP-11: convergence  T_re={TRE}  K_forced={K_FORCED}  -> {res.path}")
    for ds in selected_datasets():
        splits = load_splits(ds)
        d_in = splits[SEEDS[0]][0].shape[1]
        for s in SEEDS:
            Xtr, Xcal, Xte, ytr, ycal, yte = splits[s]
            k_sel = None
            for proto in ("selected", "forced"):
                for T in TRE:
                    if res.done(Dataset=ds, Seed=s, K_protocol=proto, T_re=T):
                        continue
                    try:
                        if k_sel is None:
                            k_sel = select_k(d_in, Xtr, ytr, Xcal, ycal, s)
                        k = k_sel if proto == "selected" else K_FORCED
                        with Timer() as t:
                            m = fit_dpnsa(d_in, Xtr, ytr, s, k, refit_every=T, trace=True)
                        row = dict(Dataset=ds, Seed=s, K_protocol=proto, K=k, T_re=T,
                                   seconds=t.s, **both_scores(m, Xte, yte), Error="")
                        for ci, tr in enumerate(m.traces):
                            if tr:
                                df = pd.DataFrame(tr)
                                df.insert(0, "clone", ci)
                                for c, v in (("T_re", T), ("K", k), ("K_protocol", proto),
                                             ("Seed", s), ("Dataset", ds)):
                                    df.insert(0, c, v)
                                traces.append(df)
                        tr_all = pd.concat([d for d in traces if len(d)], ignore_index=True)
                        last = tr_all[(tr_all.Dataset == ds) & (tr_all.Seed == s) &
                                      (tr_all.T_re == T) & (tr_all.K_protocol == proto)]
                        tail = last[last.epoch >= last.epoch.max() - 4]
                        row.update(frac_reassign_last5=tail.frac_reassign.mean(),
                                   jump_last5=(tail.loss_batch_new - tail.loss_batch_old).mean(),
                                   loss_train_final=tail.loss_train.mean())
                        res.add(**row)
                        print(f"  {ds} s={s} {proto:8s} K={k} T={T:<3} "
                              f"PR {row['AUPRC_contrastive']:.4f}/{row['AUPRC_self_only']:.4f} "
                              f"reassign(last5) {row['frac_reassign_last5']:.4f} "
                              f"{t.s:.0f}s")
                    except Exception as e:
                        traceback.print_exc()
                        res.add(Dataset=ds, Seed=s, K_protocol=proto, T_re=T,
                                Error=f"{type(e).__name__}: {e}")
                    res.save()
                    if traces:
                        pd.concat(traces, ignore_index=True).to_csv(TRACE_PATH, index=False)
                        traces = [pd.read_csv(TRACE_PATH)]
    summary(res.frame())


def summary(df):
    ok = df[df.Error.fillna("") == ""] if "Error" in df else df
    if ok.empty:
        return
    print("\n=== AUPRC (contrastive) by T_re ===")
    print(ok.groupby(["K_protocol", "T_re"])["AUPRC_contrastive"].mean().unstack().round(4))
    print("\n=== AUPRC (self-only) by T_re ===")
    print(ok.groupby(["K_protocol", "T_re"])["AUPRC_self_only"].mean().unstack().round(4))
    print("\n=== Fraction of self samples reassigned per re-estimation (last 5 epochs) ===")
    print(ok.groupby(["K_protocol", "T_re"])["frac_reassign_last5"].mean().unstack().round(4))


if __name__ == "__main__":
    if "--merge" in sys.argv:
        df = merge(PREFIX)
        import glob
        tr = [f for f in glob.glob(os.path.join(RUNS_DIR, "exp11_trace_*.csv.gz"))
              if not f.endswith("_results.csv.gz")]
        if tr:
            pd.concat([pd.read_csv(f) for f in tr]).to_csv(
                os.path.join(RUNS_DIR, "exp11_trace_results.csv.gz"), index=False)
        if df is not None:
            summary(df)
    else:
        run()
