"""Revision, comment 7: confidence intervals and effect sizes.

  python analysis/stats_revision.py                      # paper results
  python analysis/stats_revision.py --exp1 results/runs/exp1_benchmark_results.csv

Outputs (results/runs/):
  stats_ci_exp1.csv      per dataset and method: mean AUPRC over the seeds, 95%
                         Student-t interval and 95% bootstrap percentile interval
                         (10,000 resamples of the seeds)
  stats_cliff_exp1.csv   Cliff's delta of DP-NSA against every method, per dataset
                         (seeds as samples) and pooled over the per-dataset means,
                         with the magnitude labels of Romano et al. (2006) and a
                         bootstrap 95% interval for the pooled delta
  stats_cliff_exp6.csv   the pooled delta at every labelling fraction
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from dpnsa.paths import RUNS_DIR  # noqa: E402

PAPER = os.path.join(ROOT, "results", "paper")
REF = "DP-NSA"
RNG = np.random.default_rng(20261130)


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    diff = a[:, None] - b[None, :]
    return float((np.sign(diff)).mean())


def magnitude(d):
    if np.isnan(d):
        return ""
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else \
        "medium" if d < 0.474 else "large"


def boot_ci(x, fn=np.mean, B=10_000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    idx = RNG.integers(0, len(x), (B, len(x)))
    v = np.apply_along_axis(fn, 1, x[idx])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ci_table(df):
    rows = []
    for (d, m), g in df.groupby(["Dataset", "Method"]):
        x = g.AUPRC.dropna().values
        n = len(x)
        mean, sd = x.mean(), x.std(ddof=1) if n > 1 else np.nan
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        lo, hi = boot_ci(x)
        rows.append(dict(Dataset=d, Method=m, n_seeds=n, AUPRC=mean, sd=sd,
                         t_lo=mean - h, t_hi=mean + h, boot_lo=lo, boot_hi=hi))
    return pd.DataFrame(rows)


def pooled_delta(means, ref, other):
    """Cliff's delta over per-dataset means, with a bootstrap over datasets (paired)."""
    p = means[[ref, other]].dropna()
    if p.empty:
        return np.nan, np.nan, np.nan, 0
    d = cliffs_delta(p[ref], p[other])
    B, n = 5000, len(p)
    idx = RNG.integers(0, n, (B, n))
    a, b = p[ref].values, p[other].values
    boots = [cliffs_delta(a[i], b[i]) for i in idx]
    return d, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), n


def cliff_table(df, ref=REF):
    rows = []
    for d, g in df.groupby("Dataset"):
        a = g[g.Method == ref].AUPRC
        for m in g.Method.unique():
            if m == ref:
                continue
            dl = cliffs_delta(a, g[g.Method == m].AUPRC)
            rows.append(dict(Scope=d, Other=m, delta=dl, magnitude=magnitude(dl)))
    means = df.groupby(["Dataset", "Method"]).AUPRC.mean().unstack()
    for m in means.columns:
        if m == ref:
            continue
        dl, lo, hi, n = pooled_delta(means, ref, m)
        rows.append(dict(Scope=f"pooled ({n} datasets)", Other=m, delta=dl, boot_lo=lo,
                         boot_hi=hi, magnitude=magnitude(dl)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", default=os.path.join(PAPER, "exp1_benchmark_results.csv"))
    ap.add_argument("--exp6", default=os.path.join(PAPER, "exp6_escasez_results.csv"))
    ap.add_argument("--out", default=RUNS_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 200)

    e1 = pd.read_csv(a.exp1)
    e1 = e1[e1.get("Error", pd.Series("", index=e1.index)).fillna("") == ""]
    ci = ci_table(e1)
    ci.to_csv(os.path.join(a.out, "stats_ci_exp1.csv"), index=False)
    cl = cliff_table(e1)
    cl.to_csv(os.path.join(a.out, "stats_cliff_exp1.csv"), index=False)
    print("=== exp1: 95% intervals of DP-NSA and XGBoost (AUPRC) ===")
    print(ci[ci.Method.isin([REF, "XGBoost"])].round(4).to_string(index=False))
    print("\n=== exp1: Cliff's delta of DP-NSA vs each method, pooled over datasets ===")
    print(cl[cl.Scope.str.startswith("pooled")].round(3).to_string(index=False))

    if os.path.exists(a.exp6):
        e6 = pd.read_csv(a.exp6)
        e6 = e6[e6.Error.fillna("") == ""]
        rows = []
        for f, g in e6.groupby("Frac"):
            means = g.groupby(["Dataset", "Method"]).AUPRC.mean().unstack()
            for m in means.columns:
                if m == REF:
                    continue
                dl, lo, hi, n = pooled_delta(means, REF, m)
                rows.append(dict(Frac=f, Other=m, delta=dl, boot_lo=lo, boot_hi=hi,
                                 magnitude=magnitude(dl), n_datasets=n))
        c6 = pd.DataFrame(rows)
        c6.to_csv(os.path.join(a.out, "stats_cliff_exp6.csv"), index=False)
        print("\n=== exp6: pooled Cliff's delta of DP-NSA vs XGBoost / Deep SAD / ResNet ===")
        print(c6[c6.Other.isin(["XGBoost", "DeepSAD", "TabularResNet", "DP-NSA (self-only)"])]
              .sort_values(["Other", "Frac"], ascending=[True, False]).round(3)
              .to_string(index=False))


if __name__ == "__main__":
    main()
