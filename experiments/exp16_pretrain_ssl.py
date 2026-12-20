"""Revision exp16 (comments 8 and 10): unsupervised pre-training of the encoder
and self-supervised competitors under label scarcity.

Label-scarcity protocol of exp6, with the calibration split subsampled to the
same fraction as the training split (as in exp10, comment 7 of the minor
list). For every fraction and seed:

  DP-NSA            the paper (random initialisation of the encoder)
  DP-NSA+DAE        encoder pre-trained as a denoising autoencoder
  DP-NSA+SCARF      encoder pre-trained contrastively (SCARF)
                    (each variant chooses its own K on the subsampled
                    calibration split; dpnsa/pretrain.py)
  DAE               denoising-autoencoder reconstruction error (no labels;
                    fitted once per seed and repeated across fractions)
  DAE+FT, SCARF+FT  self-supervised pre-training on every training row, then
                    class-balanced fine-tuning on the labelled rows
                    (baselines/ssl.py)

For the DP-NSA variants the spread of the per-clone AUPRC (std over the M
clones) is recorded: it measures the sensitivity to the initialisation and
to the K-Centers seeding that pre-training is meant to reduce.

Environment: REV_DATASETS, REV_TAG, EXP16_METHODS, EXP16_FRACTIONS (default
1.0,0.25,0.05,0.01), EXP16_PRE_EPOCHS (DP-NSA, default 20),
EXP16_SSL_EPOCHS (baselines, default 50).
"""

import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import (  # noqa: E402
    SEEDS, Results, Timer, ap_safe, auc_safe, both_scores, env_list, fit_dpnsa, load_splits,
    merge, select_k, selected_datasets, subsample_anomalies
)
from baselines.ssl import DenoisingAEWrapper, SSLFineTuneWrapper  # noqa: E402

PREFIX = "exp16_pretrain_ssl"
METHODS = env_list("EXP16_METHODS", "DP-NSA,DP-NSA+DAE,DP-NSA+SCARF,DAE,DAE+FT,SCARF+FT")
FRACTIONS = env_list("EXP16_FRACTIONS", "1.0,0.25,0.05,0.01", float)
PRE_EP = int(os.environ.get("EXP16_PRE_EPOCHS", 20))
SSL_EP = int(os.environ.get("EXP16_SSL_EPOCHS", 50))
PRETRAIN = {"DP-NSA": None, "DP-NSA+DAE": "dae", "DP-NSA+SCARF": "scarf"}


def run():
    res = Results(PREFIX, ["Dataset", "Seed", "Frac", "Method"])
    print(f">>> EXP-16: pre-training / SSL  methods={METHODS}  fractions={FRACTIONS} "
          f"-> {res.path}")
    for ds in selected_datasets():
        splits = load_splits(ds)
        d_in = splits[SEEDS[0]][0].shape[1]
        for s in SEEDS:
            Xtr, Xcal, Xte, ytr, ycal, yte = splits[s]
            dae_scores = None
            for frac in FRACTIONS:
                mtr, n_tr = subsample_anomalies(ytr, frac, seed=s)
                mcal, n_cal = subsample_anomalies(ycal, frac, seed=s + 10_000)
                Xs, ys, Xc, yc = Xtr[mtr], ytr[mtr], Xcal[mcal], ycal[mcal]
                for method in METHODS:
                    key = dict(Dataset=ds, Seed=s, Frac=frac, Method=method)
                    if res.done(**key):
                        continue
                    base = dict(**key, n_anom_train=n_tr, n_anom_cal=n_cal, Error="")
                    try:
                        with Timer() as t:
                            if method in PRETRAIN:
                                kw = dict(pretrain=PRETRAIN[method], pretrain_epochs=PRE_EP) \
                                    if PRETRAIN[method] else {}
                                k = select_k(d_in, Xs, ys, Xc, yc, s, **kw)
                                m = fit_dpnsa(d_in, Xs, ys, s, k, **kw)
                        if method in PRETRAIN:
                            per = [ap_safe(yte, sc) for sc in
                                   m.score_per_clone(Xte, mode="discriminative")]
                            row = dict(**base, K=k, seconds=t.s, **both_scores(m, Xte, yte),
                                       clone_AUPRC_std=float(np.std(per)),
                                       clone_AUPRC_min=float(np.min(per)))
                            row["AUPRC"], row["AUROC"] = row["AUPRC_contrastive"], \
                                row["AUROC_contrastive"]
                        else:
                            with Timer() as t:
                                if method == "DAE":
                                    if dae_scores is None:
                                        dae_scores = DenoisingAEWrapper(
                                            d_in, epochs=SSL_EP, seed=s).fit(Xtr).score(Xte)
                                    sc = dae_scores
                                else:
                                    mode = "dae" if method == "DAE+FT" else "scarf"
                                    sc = SSLFineTuneWrapper(d_in, mode=mode, pretrain_epochs=SSL_EP,
                                                            seed=s, X_unlabelled=Xtr) \
                                        .fit(Xs, ys).score(Xte)
                            row = dict(**base, seconds=t.s, AUPRC=ap_safe(yte, sc),
                                       AUROC=auc_safe(yte, sc))
                        res.add(**row)
                        print(f"  {ds} s={s} frac={frac:<5} {method:14s} PR {row['AUPRC']:.4f}"
                              + (f" self-only {row['AUPRC_self_only']:.4f} K={row['K']} "
                                 f"clone-std {row['clone_AUPRC_std']:.4f}"
                                 if method in PRETRAIN else "") + f"  {t.s:.0f}s")
                    except Exception as e:
                        traceback.print_exc()
                        res.add(**key, Error=f"{type(e).__name__}: {e}")
                    res.save()
    summary(res.frame())


def summary(df):
    ok = df[df.Error.fillna("") == ""] if "Error" in df else df
    if ok.empty:
        return
    print("\n=== Mean AUPRC per fraction ===")
    print(ok.groupby(["Frac", "Method"])["AUPRC"].mean().unstack()
          .sort_index(ascending=False).round(4).to_string())
    d = ok[ok.Method.isin(PRETRAIN)]
    if len(d):
        print("\n=== DP-NSA variants: self-only AUPRC and spread across clones ===")
        print(d.groupby(["Frac", "Method"])[["AUPRC_self_only", "clone_AUPRC_std"]].mean()
              .unstack().sort_index(ascending=False).round(4).to_string())


if __name__ == "__main__":
    if "--merge" in sys.argv:
        df = merge(PREFIX)
        if df is not None:
            summary(df)
    else:
        run()
