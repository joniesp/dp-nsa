"""
Tables and LaTeX macros for the analyses added for reviewers 2 and 3
(December 2026): contaminated training data, recall at fixed false-positive
rates, duplicate-aware partition, piecewise-linear input encoding, minimum
component size and ensemble attribution.

Inputs (one directory): the exp10x_tuned_*.csv and exp17_*.csv files written by
config/r2_jobs.txt. The clean rerun (exp10x_tuned_clean_*) reproduces the
frozen matched-tuning sweep exactly for every method and is the paired reference.

Usage:
    DPNSA_OUT=paper_rev python analysis/make_r2_tables.py --runs results/runs
Outputs: cifras_r2.tex (macros \\dpR2...) and tab_r2_*.tex in DPNSA_OUT.
"""
import os
import sys
import glob
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_revision_tables as RT  # noqa: E402  (shared helpers: mac, write, wil, pfmt)

mac, write, wil, pfmt = RT.mac, RT.write, RT.wil, RT.pfmt
RT.MAC.clear()
# headers here span two rows, which the shared typesetter does not handle: bold them here
RT.typeset = lambda body: body


def B(*cells):
    return " & ".join(c if c.startswith("\\multicolumn") or not c else f"\\textbf{{{c}}}" for c in cells)


MAIN = ["DP-NSA (self-only)", "DP-NSA", "DeepSAD", "TabularResNet", "XGBoost"]
SHOW = {"DP-NSA (self-only)": "Self-only", "DP-NSA": "DP-NSA", "DeepSAD": "Deep SAD",
        "TabularResNet": "Tab. ResNet", "XGBoost": "XGBoost"}
KEY = {"DP-NSA (self-only)": "SelfOnly", "DP-NSA": "DPNSA", "DeepSAD": "DeepSAD",
       "TabularResNet": "TabularResNet", "XGBoost": "XGBoost"}
FR = {1.0: "Full", 0.1: "TenPct", 0.01: "OnePct"}


def load10(runs):
    fs = glob.glob(os.path.join(runs, "exp10x_tuned_*.csv"))
    d = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in fs], ignore_index=True)
    d["cond"] = d.file.str.extract(r"exp10x_tuned_([a-z]+?)(?:fix2?|)_")[0]
    d = d[d.Error.fillna("").astype(str).str.len() == 0]
    d["Method"] = d.Method.replace({"DP-NSA (grid8)": "DP-NSA",
                                    "DP-NSA (grid8, self-only)": "DP-NSA (self-only)"})
    return d.drop_duplicates(["cond", "Dataset", "Frac", "Seed", "Method"], keep="last")


def per_ds(d, method, frac, col="AUPRC"):
    return d[(d.Method == method) & (d.Frac == frac)].groupby("Dataset")[col].mean()


# ------------------------------------------------------------ contamination
def contamination(d):
    cl, ct = d[d.cond == "clean"], d[d.cond == "contam"]
    full = {m: per_ds(cl, m, 1.0) for m in MAIN}
    mac("RTwoContamDatasets", ct.Dataset.nunique(), "{:d}")
    body = B("Method", "Clean 10\\%", "Contam. 10\\%", "Clean 1\\%", "Contam. 1\\%", "Change (\\%)") + " \\\\\n\\midrule\n"
    rel = {}
    for m in MAIN:
        k = KEY[m]
        cells = []
        for f in (0.1, 0.01):
            a, b = per_ds(cl, m, f), per_ds(ct, m, f)
            cells += [f"{a.mean():.3f}", f"{b.mean():.3f}"]
            mac(f"RTwoContamDiff{k}{FR[f]}", b.mean() - a.mean(), "{:+.3f}")
            mac(f"RTwoContamLevel{k}{FR[f]}", b.mean())
            mac(f"RTwoCleanLevel{k}{FR[f]}", a.mean())
            mac(f"RTwoContamWorse{k}{FR[f]}", int((b < a).sum()), "{:d}")
        b1 = per_ds(ct, m, 0.01)
        rel[m] = (b1 - full[m]) / full[m]
        r = 100 * (b1.mean() - full[m].mean()) / full[m].mean()
        mac(f"RTwoContamRel{k}", r, "{:+.1f}")
        body += f"{SHOW[m]} & " + " & ".join(cells) + f" & ${r:+.1f}$ \\\\\n"
    write("tab_r2_contam.tex", body,
          "Mean AUPRC with the anomalies left out of the labelled budget removed from training "
          "and calibration (clean, the protocol of the paper) or kept there as unlabelled data "
          "(contaminated), and relative change (per cent) from the clean full budget to the "
          "contaminated one per cent budget, over " + str(ct.Dataset.nunique()) + " datasets and 5 seeds.",
          "tab:r2_contam", "lrrrrr")
    # paired comparisons at the contaminated 1% budget
    for ref in ("DP-NSA", "DP-NSA (self-only)"):
        for m in MAIN:
            if m == ref:
                continue
            a, b = rel[ref], rel[m]
            mac(f"RTwoContamRelLess{KEY[ref]}vs{KEY[m]}", int((a > b).sum()), "{:d}")
            mac(f"RTwoContamRelLess{KEY[ref]}vs{KEY[m]}P", pfmt(wil(a, b)), "{}")
            la, lb = per_ds(ct, ref, 0.01), per_ds(ct, m, 0.01)
            mac(f"RTwoContamLevelWins{KEY[ref]}vs{KEY[m]}", int((la > lb).sum()), "{:d}")
            mac(f"RTwoContamLevelWins{KEY[ref]}vs{KEY[m]}P", pfmt(wil(la, lb)), "{}")
    # where the self-only rule breaks
    so = per_ds(ct, "DP-NSA (self-only)", 0.01) - per_ds(cl, "DP-NSA (self-only)", 0.01)
    w = so.sort_values().index[:2]
    mac("RTwoContamSelfOnlyWorstList", RT.ds_list(list(w)), "{}")


# ----------------------------------------------------- operating points
def operating(d):
    cl = d[d.cond == "clean"]
    body = ("\\textbf{Method} & \\multicolumn{3}{c}{\\textbf{Recall at 1\\% FPR}} & \\multicolumn{3}{c}{\\textbf{Recall at 5\\% FPR}} \\\\\n"
            " & 100\\% & 10\\% & 1\\% & 100\\% & 10\\% & 1\\% \\\\\n\\midrule\n")
    for m in MAIN:
        cells = []
        for col in ("TPR_FPR1", "TPR_FPR5"):
            for f in (1.0, 0.1, 0.01):
                v = per_ds(cl, m, f, col).mean()
                cells.append(f"{v:.3f}")
                mac(f"RTwo{col.replace('_', '')}{KEY[m]}{FR[f]}", v)
        body += f"{SHOW[m]} & " + " & ".join(cells) + " \\\\\n"
    write("tab_r2_ops.tex", body,
          "Recall at fixed false-positive rates of 1 and 5 per cent on test, by labelling "
          "fraction, under the matched-tuning protocol (mean over the "
          + str(cl.Dataset.nunique()) + " datasets and 5 seeds).",
          "tab:r2_ops", "lrrrrrr")
    for f in (1.0, 0.01):
        for ref in ("DP-NSA", "DP-NSA (self-only)"):
            for m in ("DeepSAD", "XGBoost", "TabularResNet"):
                a, b = per_ds(cl, ref, f, "TPR_FPR5"), per_ds(cl, m, f, "TPR_FPR5")
                mac(f"RTwoOpsWins{KEY[ref]}vs{KEY[m]}{FR[f]}", int((a > b).sum()), "{:d}")
                mac(f"RTwoOpsWins{KEY[ref]}vs{KEY[m]}{FR[f]}P", pfmt(wil(a, b)), "{}")


# ------------------------------------------------------- duplicate-aware
def group(d):
    cl, gr = d[d.cond == "clean"], d[d.cond == "group"]
    body = "\\textbf{Dataset} & \\textbf{Method} & \\multicolumn{3}{c}{\\textbf{Random}} & \\multicolumn{3}{c}{\\textbf{Duplicate-aware}} \\\\\n" \
           " & & 100\\% & 10\\% & 1\\% & 100\\% & 10\\% & 1\\% \\\\\n\\midrule\n"
    diffs = {}
    for ds in ("Shuttle", "Mammography"):
        for m in MAIN:
            r = [per_ds(cl, m, f).get(ds, np.nan) for f in (1.0, 0.1, 0.01)]
            g = [per_ds(gr, m, f).get(ds, np.nan) for f in (1.0, 0.1, 0.01)]
            diffs[(ds, m)] = np.array(g) - np.array(r)
            body += (f"{ds if m == MAIN[0] else ''} & {SHOW[m]} & "
                     + " & ".join(f"{v:.3f}" for v in r + g) + " \\\\\n")
        if ds == "Shuttle":
            body += "\\midrule\n"
    write("tab_r2_group.tex", body,
          "Mean AUPRC with the random stratified partition of the paper and with a "
          "duplicate-aware partition, in which identical feature vectors fall in a single "
          "partition, by labelling fraction (5 seeds).", "tab:r2_group", "llrrrrrr")
    sh = np.concatenate([v for (ds, m), v in diffs.items() if ds == "Shuttle"])
    mac("RTwoGroupShuttleMaxAbs", np.nanmax(np.abs(sh)))
    mm = {m: v for (ds, m), v in diffs.items() if ds == "Mammography"}
    full = np.array([mm[m][0] for m in MAIN])
    mac("RTwoGroupMammoFullLo", full.min(), "{:+.3f}")
    mac("RTwoGroupMammoFullHi", full.max(), "{:+.3f}")
    mac("RTwoGroupMammoUpFull", int((full > 0).sum()), "{:d}")


# --------------------------------------------------------------- PLE (R3)
def ple(d):
    cl, pl = d[d.cond == "clean"], d[d.cond == "ple"]
    dsets = sorted(pl.Dataset.unique())
    body = B("Dataset", "Rule", "Raw 100\\%", "PLE 100\\%", "Raw 1\\%", "PLE 1\\%", "XGB 100\\%", "XGB 1\\%") + " \\\\\n\\midrule\n"
    up = {f: [] for f in (1.0, 0.01)}
    for ds in dsets:
        for m in ("DP-NSA", "DP-NSA (self-only)"):
            seeds = sorted(pl[(pl.Dataset == ds) & (pl.Method == m)].Seed.unique())
            cells = []
            for f in (1.0, 0.01):
                sel = lambda x: x[(x.Dataset == ds) & (x.Method == m) & (x.Frac == f) & x.Seed.isin(seeds)]
                raw, enc = sel(cl).AUPRC.mean(), sel(pl).AUPRC.mean()
                cells += [f"{raw:.3f}", f"{enc:.3f}"]
                up[f].append(enc - raw)
                if ds == "Annthyroid":
                    mac(f"RTwoPleAnn{KEY[m]}{FR[f]}Raw", raw)
                    mac(f"RTwoPleAnn{KEY[m]}{FR[f]}Ple", enc)
            xg = [per_ds(cl, "XGBoost", f).get(ds) for f in (1.0, 0.01)]
            body += (f"{FULLNAME(ds) if m == 'DP-NSA' else ''} & {SHOW[m]} & "
                     + " & ".join(cells)
                     + (" & " + " & ".join(f"{v:.3f}" for v in xg) if m == "DP-NSA" else " & & ")
                     + " \\\\\n")
            if ds == "Annthyroid" and m == "DP-NSA":
                for f in (1.0, 0.01):
                    mac(f"RTwoPleAnnXGBoost{FR[f]}", per_ds(cl, "XGBoost", f).get(ds))
    n_seeds = pl.groupby("Dataset").Seed.nunique()
    mac("RTwoPleDatasets", len(dsets), "{:d}")
    mac("RTwoPleMinSeeds", int(n_seeds.min()), "{:d}")
    write("tab_r2_ple.tex", body,
          "Mean AUPRC of DP-NSA on the raw attributes and on piecewise-linear threshold "
          "encodings of them (PLE, 16 quantile bins per attribute, fitted on the training "
          "partition), at the full and the one per cent label budget, with XGBoost on the raw "
          "attributes as reference. Matched-tuning protocol"
          + ("" if n_seeds.min() == 5 else f"; {int(n_seeds.min())}--5 seeds per dataset") + ".",
          "tab:r2_ple", "llrrrrrr")


def FULLNAME(ds):
    return RT.FULLNAME.get(ds, ds)


# -------------------------------------------------------- minimum size
def mincomp(runs):
    m = pd.read_csv(os.path.join(runs, "exp17_mincomp_results.csv"))
    m = m[m.Error.fillna("").astype(str).str.len() == 0]
    mac("RTwoMinCompDatasets", m.Dataset.nunique(), "{:d}")
    body = B("$K$", "Minimum", "Self-only", "DP-NSA", "Smallest", "Below 33") + " \\\\\n\\midrule\n"
    word = {3: "Three", 33: "ThirtyThree", 100: "Hundred"}
    for k in (1, 5):
        base = m[(m.K == k) & (m.MinComp == 3)].groupby("Dataset")
        for mc in (3, 33, 100):
            s = m[(m.K == k) & (m.MinComp == mc)]
            g = s.groupby("Dataset")
            so, di = g.AUPRC_self_only.mean(), g.AUPRC_discriminative.mean()
            body += (f"{k if mc == 3 else ''} & {mc} & {so.mean():.3f} & {di.mean():.3f} & "
                     f"{s.size_min.median():.0f} & {100 * s.frac_below_33.mean():.0f}\\% \\\\\n")
            if k == 5:
                mac(f"RTwoMinCompSelfOnlyK{word[mc]}", so.mean())
                mac(f"RTwoMinCompDPNSAK{word[mc]}", di.mean())
                if mc != 3:
                    b = base.AUPRC_self_only.mean()
                    mac(f"RTwoMinCompSelfOnlyUp{word[mc]}", int((so > b).sum()), "{:d}")
                    mac(f"RTwoMinCompSelfOnlyUp{word[mc]}P", pfmt(wil(so, b)), "{}")
                else:
                    mac("RTwoMinCompFracBelow", 100 * s.frac_below_33.mean(), "{:.0f}")
            if k == 1 and mc == 3:
                mac("RTwoMinCompKOneMaxChange", float(
                    (m[(m.K == 1)].groupby(["Dataset", "MinComp"]).AUPRC_self_only.mean()
                     .unstack().sub(so, axis=0).abs().max().max())))
        if k == 1:
            body += "\\midrule\n"
    write("tab_r2_mincomp.tex", body,
          "Sensitivity to the minimum number of samples from which a Self component is "
          "estimated (3 in the paper, $33 = d_{lat} + 1$, and 100), with one component and with "
          "five forced: mean AUPRC of both rules over " + str(m.Dataset.nunique()) +
          " datasets and 5 seeds, median size of the smallest component, and share of "
          "components below 33 samples. Components below the minimum are discarded.",
          "tab:r2_mincomp", "rrrrrr")


# ---------------------------------------------------------- attribution
def saliency(runs):
    s = pd.read_csv(os.path.join(runs, "exp17_saliency.csv"))
    ce = s[s.Comparison.str.startswith("clone")].Spearman
    se = s[s.Comparison.str.startswith("ensemble seed")].Spearman
    mac("RTwoSalCloneEns", ce.mean())
    mac("RTwoSalCloneEnsMin", ce.min())
    mac("RTwoSalSeeds", se.mean())
    mac("RTwoSalSeedsMin", se.min())
    for k, w in ((1, "One"), (3, "Three"), (5, "Five")):
        x = s[s.Comparison == f"deletion k={k}"]
        mac(f"RTwoSalDelTop{w}", x.DropTop.mean())
        mac(f"RTwoSalDelRand{w}", x.DropRandom.mean())
        mac(f"RTwoSalDelRatio{w}", (x.DropTop / x.DropRandom).mean(), "{:.1f}")
        mac(f"RTwoSalDelAll{w}", int((x.DropTop > x.DropRandom).sum()), "{:d}")
    mac("RTwoSalBase", s.BaseScore.dropna().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    os.makedirs(RT.OUT, exist_ok=True)
    d = load10(a.runs)
    contamination(d)
    operating(d)
    group(d)
    ple(d)
    mincomp(a.runs)
    saliency(a.runs)
    lines = [f"% Generated by analysis/make_r2_tables.py on {datetime.now():%Y-%m-%d %H:%M}\n"
             "% Source: the runs of config/r2_jobs.txt. DO NOT EDIT BY HAND.\n"]
    for k in sorted(RT.MAC):
        lines.append(f"\\newcommand{{\\dp{k}}}{{{RT.MAC[k]}}}\n")
    open(os.path.join(RT.OUT, "cifras_r2.tex"), "w", encoding="utf-8").write("".join(lines))
    print(f"  [OK] cifras_r2.tex ({len(RT.MAC)} macros)")


if __name__ == "__main__":
    main()
