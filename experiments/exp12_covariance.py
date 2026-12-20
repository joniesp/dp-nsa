"""Revision exp12 (comment 2): joint sensitivity to the shrinkage alpha and the
ridge eps of Eq. (6), and data-driven shrinkage (Ledoit-Wolf, OAS).

Part A (grid): alpha in {0, 0.01, 0.05, 0.1, 0.2, 0.5, 0.9} x eps in
{1e-8, 1e-6, 1e-4, 1e-2}, with K in {1, 5} (K = 5 produces components with
few members). Default datasets span the N/d regimes of exp7: Arrhythmia,
Musk, Mammography (CreditCard can be added with REV_DATASETS).
Part B (estimator): fixed alpha = 0.1 (paper) vs 'lw' vs 'oas' (intensity
estimated for every component at every re-estimation), with the K selected on
calibration as in exp1, on every dataset.

For every fit and every self component of the final geometry it records the
condition number, the eigenvalue spectrum (largest, smallest, effective rank,
share of eigenvalues at the ridge floor), its number of members, the
shrinkage actually applied, and the stability of the Mahalanobis distances:
the component covariance is re-estimated on 20 bootstrap resamples of its
members and the test distances are compared with the original ones
(Spearman correlation and coefficient of variation).

Environment: REV_DATASETS, REV_TAG, EXP12_PART (A, B or AB; default AB),
EXP12_ALPHAS, EXP12_EPS, EXP12_KS, EXP12_BOOT (default 20), EXP12_A_DATASETS
(datasets of part A, default Arrhythmia,Musk,Mammography).
"""

import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import (  # noqa: E402
    SEEDS, Results, Timer, both_scores, env_list, fit_dpnsa, load_splits, merge,
    select_k, selected_datasets, RUNS_DIR, TAG
)
from baselines.deep import effective_rank  # noqa: E402
from dpnsa.core import shrinkage_intensity  # noqa: E402

PREFIX = "exp12_covariance"
PART = os.environ.get("EXP12_PART", "AB").upper()
ALPHAS = env_list("EXP12_ALPHAS", "0.0,0.01,0.05,0.1,0.2,0.5,0.9", float)
EPSS = env_list("EXP12_EPS", "1e-8,1e-6,1e-4,1e-2", float)
KS = env_list("EXP12_KS", "1,5", int)
N_BOOT = int(os.environ.get("EXP12_BOOT", 20))
A_SET = env_list("EXP12_A_DATASETS", "Arrhythmia,Musk,Mammography")
COMP_PATH = os.path.join(RUNS_DIR, f"exp12_components_{TAG}.csv")


@torch.no_grad()
def component_diagnostics(model, Xtr, ytr, Xte, seed):
    """Per-component spectrum and distance stability, for clone 0 of the repertoire."""
    clone = model.models[0]
    P = clone.params
    Z0 = torch.from_numpy(clone.embed(Xtr[ytr == 0])).double()
    Zt = torch.from_numpy(clone.embed(Xte)).double()
    lab = P['lab0'].cpu()
    rng = np.random.RandomState(seed)
    rows = []
    for c in P['P0']:
        Zc = Z0[lab == int(c['label'])]
        n, d = Zc.shape
        Sinv = c['Sinv'].double().cpu()
        S = torch.linalg.inv(Sinv)
        ev = torch.linalg.eigvalsh(S).clamp(min=1e-300)
        eps = clone.eps
        row = dict(n_members=n, d_lat=d, alpha_used=c['alpha'],
                   cond=float(ev.max() / ev.min()), ev_max=float(ev.max()),
                   ev_min=float(ev.min()), r_eff=float(effective_rank(S)),
                   frac_floor=float((ev < 10 * eps + 1e-12).double().mean()),
                   spectrum=";".join(f"{v:.3e}" for v in ev.flip(0)[:8].tolist()))
        mu = c['mu'].double().cpu()
        diff = Zt - mu
        d0 = torch.sqrt(torch.clamp((diff @ Sinv * diff).sum(1), min=0)).numpy()
        boots = []
        for _ in range(N_BOOT):
            Zb = Zc[torch.from_numpy(rng.randint(0, n, n))]
            Sb = torch.cov(Zb.T)
            a = shrinkage_intensity(Zb, clone.alpha) if isinstance(clone.alpha, str) \
                else clone.alpha
            Sr = (1 - a) * Sb + a * torch.trace(Sb) / d * torch.eye(d, dtype=Sb.dtype) \
                + eps * torch.eye(d, dtype=Sb.dtype)
            try:
                Sbi = torch.linalg.inv(Sr)
            except Exception:
                continue
            db = Zt - Zb.mean(0)
            boots.append(torch.sqrt(torch.clamp((db @ Sbi * db).sum(1), min=0)).numpy())
        if boots:
            B = np.stack(boots)
            row["dist_spearman"] = float(np.mean([spearmanr(d0, b)[0] for b in B]))
            row["dist_cv"] = float(np.mean(B.std(0) / np.maximum(B.mean(0), 1e-12)))
        rows.append(row)
    return rows


def configs(ds):
    out = []
    if "A" in PART and ds in A_SET:
        out += [("A", k, a, e) for k in KS for a in ALPHAS for e in EPSS]
    if "B" in PART:
        out += [("B", "sel", a, 1e-6) for a in (0.1, "lw", "oas")]
    return out


def run():
    res = Results(PREFIX, ["Dataset", "Seed", "Part", "K_cfg", "alpha", "eps"])
    comps = [pd.read_csv(COMP_PATH)] if os.path.exists(COMP_PATH) else []
    names = selected_datasets(default=A_SET if PART == "A" else None)
    print(f">>> EXP-12: covariance  part={PART}  datasets={names}  -> {res.path}")
    for ds in names:
        splits = load_splits(ds)
        d_in = splits[SEEDS[0]][0].shape[1]
        for s in SEEDS:
            Xtr, Xcal, Xte, ytr, ycal, yte = splits[s]
            k_sel = None
            for part, k_cfg, a, e in configs(ds):
                key = dict(Dataset=ds, Seed=s, Part=part, K_cfg=k_cfg, alpha=a, eps=e)
                if res.done(**key):
                    continue
                try:
                    if k_cfg == "sel":
                        if k_sel is None:
                            k_sel = select_k(d_in, Xtr, ytr, Xcal, ycal, s)
                        k = k_sel
                    else:
                        k = int(k_cfg)
                    with Timer() as t:
                        m = fit_dpnsa(d_in, Xtr, ytr, s, k, alpha=a, eps=e)
                    cd = component_diagnostics(m, Xtr, ytr, Xte, s)
                    cdf = pd.DataFrame(cd)
                    for c, v in key.items():
                        cdf.insert(0, c, v)
                    comps.append(cdf)
                    row = dict(**key, K=k, seconds=t.s, **both_scores(m, Xte, yte),
                               n_comp=len(cd),
                               cond_mean=cdf.cond.mean() if len(cdf) else np.nan,
                               cond_max=cdf.cond.max() if len(cdf) else np.nan,
                               r_eff_mean=cdf.r_eff.mean() if len(cdf) else np.nan,
                               n_members_min=cdf.n_members.min() if len(cdf) else np.nan,
                               alpha_used_mean=cdf.alpha_used.mean() if len(cdf) else np.nan,
                               dist_spearman_min=cdf.get("dist_spearman", pd.Series()).min(),
                               dist_cv_max=cdf.get("dist_cv", pd.Series()).max(),
                               Error="")
                    res.add(**row)
                    print(f"  {ds} s={s} {part} K={k} a={a} eps={e:g} "
                          f"PR {row['AUPRC_contrastive']:.4f} cond {row['cond_mean']:.2e} "
                          f"rho {row['dist_spearman_min']:.3f}")
                except Exception as ex:
                    traceback.print_exc()
                    res.add(**key, Error=f"{type(ex).__name__}: {ex}")
                res.save()
                if comps:
                    pd.concat(comps, ignore_index=True).to_csv(COMP_PATH, index=False)
    summary(res.frame())


def summary(df):
    ok = df[df.Error.fillna("") == ""] if "Error" in df else df
    if ok.empty:
        return
    a = ok[ok.Part == "A"]
    if len(a):
        print("\n=== Part A: AUPRC (contrastive), mean over datasets/seeds ===")
        print(a.groupby(["K_cfg", "alpha", "eps"])["AUPRC_contrastive"].mean()
              .unstack().round(4))
        print("\n=== Part A: log10 condition number ===")
        print(np.log10(a.groupby(["K_cfg", "alpha", "eps"])["cond_mean"].mean())
              .unstack().round(2))
    b = ok[ok.Part == "B"]
    if len(b):
        print("\n=== Part B: fixed vs data-driven shrinkage (AUPRC contrastive) ===")
        print(b.groupby(["Dataset", "alpha"])["AUPRC_contrastive"].mean().unstack().round(4))
        print(b.groupby("alpha")[["AUPRC_contrastive", "AUPRC_self_only",
                                  "alpha_used_mean", "cond_mean"]].mean().round(4))


if __name__ == "__main__":
    if "--merge" in sys.argv:
        df = merge(PREFIX)
        import glob
        fs = [f for f in glob.glob(os.path.join(RUNS_DIR, "exp12_components_*.csv"))
              if not f.endswith("_results.csv")]
        if fs:
            pd.concat([pd.read_csv(f) for f in fs]).to_csv(
                os.path.join(RUNS_DIR, "exp12_components_results.csv"), index=False)
        if df is not None:
            summary(df)
    else:
        run()
