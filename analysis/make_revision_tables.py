"""Tables and in-text numbers of the analyses added in the revision (INS-D-26-15480).

    python analysis/make_revision_tables.py --frozen results/runs/frozen_20261201

Reads the frozen CSVs of the revision runs (and results/revision/, built by
analysis/build_revision_results.py) and writes to $DPNSA_OUT (default paper_rev/):

  cifras_rev.tex        one macro per number quoted in the new text (\\dpRev...)
  tab_rev_cost.tex      M5: configurations and wall-clock time per method
  tab_rev_slope.tex     M5: degradation 100% -> 1% and its paired tests
  tab_rev_unseen.tex    M6: AUPRC on held-out anomaly types
  tab_rev_ssl.tex       M8/M10: pre-training and self-supervised baselines
  tab_rev_shrink.tex    M2: fixed vs Ledoit-Wolf vs OAS shrinkage
  tab_rev_radius.tex    M3: radius rules, AUPRC and operating point
  tab_rev_rank.tex      M4: variance/covariance penalty and linear probes
  tab_rev_conv.tex      M1: sensitivity to T_re and reassignment fraction
  tab_rev_alphaeps.tex  M2 (supplement): alpha x eps grid, AUPRC and condition number
  tab_rev_ci.tex        M7 (supplement): per-dataset AUPRC with 95% intervals
  tab_rev_cliff.tex     M7: Cliff's delta, pooled over datasets

Every number is computed here; the text never carries a number typed by hand.
"""

import argparse
import re
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from analysis.stats_revision import cliffs_delta, magnitude, pooled_delta  # noqa: E402

OUT = os.environ.get("DPNSA_OUT", os.path.join(ROOT, "paper_rev"))
REV = os.path.join(ROOT, "results", "revision")
MAC = {}
ORIG = ["Annthyroid", "Arrhythmia", "Cardio", "ECG5000", "Ionosphere", "Mammography",
        "Musk", "Satimage", "Shuttle", "CreditCard"]
NAME = {"DP-NSA": "DP-NSA", "DP-NSA (self-only)": "DP-NSA (self-only)",
        "DeepSAD": "Deep SAD", "TabularResNet": "Tabular ResNet", "XGBoost": "XGBoost",
        "DevNet": "DevNet", "Deep SVDD": "Deep SVDD", "iForest": "iForest",
        "DP-NSA (lambda=0)": "DP-NSA ($\\lambda{=}0$)"}
WORDS = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six",
                                "Seven", "Eight", "Nine"]))


def mac(name, value, fmt="{:.3f}"):
    v = fmt.format(value) if isinstance(value, (int, float, np.integer, np.floating)) \
        else str(value)
    name = "".join(c for c in "".join(WORDS.get(c, c) for c in name) if c.isalpha())
    assert name not in MAC or MAC[name] == v, f"macro clash {name}"
    MAC[name] = v
    # p-values also as a relation, for running text: "$p \dpXPRel$" -> "p = 0.127" / "p < 0.001"
    if name.endswith("P") and isinstance(value, str) and re.fullmatch(r"\$<0\.001\$|\d\.\d{3}", value):
        MAC[name + "Rel"] = "< 0.001" if "<" in value else f"= {value}"


def key(m):
    return (m.replace("DP-NSA (self-only)", "SelfOnly").replace("DP-NSA", "DPNSA")
            .replace("DeepSAD", "DeepSAD").replace("Deep SAD", "DeepSAD"))


def ok(df):
    return df[df.Error.fillna("").astype(str) == ""] if "Error" in df else df


FULLNAME = {"Cardio": "Cardiotocography"}


def ds_list(names):
    n = [FULLNAME.get(x, x) for x in sorted(names)]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]


def thou(v):
    """Integer with the thousands separator used in Table 1."""
    return f"{v:,.0f}".replace(",", "{,}")


def pfmt(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def wil(a, b):
    try:
        return float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    except Exception:
        return np.nan


# Main-text tables wider than one column of the two-column journal layout
WIDE = set()  # all revision tables are set to fit one column
# Tables with too many columns for the text width even in one column: scaled down
SCALE = {"tab_rev_alphaeps.tex"}


_NUM = re.compile(r"^([+-])(\d+(?:\.\d+)?)$")


def _cell(c):
    """Signed numbers in math mode (true minus sign); a signed zero is written unsigned."""
    t = c.strip()
    m = _NUM.match(t)
    if not m:
        return c
    if float(m.group(2)) == 0:
        return f"${m.group(2)}$"
    return f"${m.group(1)}{m.group(2)}$"


def typeset(body):
    """Bold header row (everything before the first \\midrule), as in the original tables,
    and math-mode signs in the body."""
    head, sep, rest = body.partition("\\midrule\n")
    if sep:
        hl = head.rstrip()
        assert hl.endswith("\\\\")
        cells = hl[:-2].split(" & ")
        head = " & ".join(f"\\textbf{{{c.strip()}}}" if c.strip() else "" for c in cells) + " \\\\\n"
    rows = []
    for line in rest.split("\n"):
        if line.rstrip().endswith("\\\\"):
            cells = line.rstrip()[:-2].split(" & ")
            line = " & ".join(_cell(c) for c in cells) + " \\\\"
        rows.append(line)
    return head + sep + "\n".join(rows)


def write(fname, body, caption, label, cols, note=""):
    head = (f"% Generated by analysis/make_revision_tables.py on {datetime.now():%Y-%m-%d %H:%M}"
            f"\n% DO NOT EDIT BY HAND.\n")
    env, pos = ("table*", "[t]") if fname in WIDE else ("table", "[t]")
    body = typeset(body)
    tex = (head + f"\\begin{{{env}}}{pos}\n\\centering\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\n"
           "\\setlength{\\tabcolsep}{3.5pt}\n"
           + ("\\resizebox{\\linewidth}{!}{%\n" if fname in SCALE else "")
           + f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\\bottomrule\n\\end{{tabular}}"
           + ("}" if fname in SCALE else "") + "\n"
           + (f"\\par\\smallskip\\parbox{{0.95\\linewidth}}{{\\scriptsize {note}}}\n" if note else "")
           + f"\\end{{{env}}}\n")
    open(os.path.join(OUT, fname), "w", encoding="utf-8").write(tex)
    print(f"  [OK] {fname}")


# ---------------------------------------------------------------- M5 + m7
def m5(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp10_tuned_results.csv")))
    d = d.assign(Method=d.Method.replace({
        "DP-NSA": "DP-NSA (K grid)", "DP-NSA (self-only)": "DP-NSA (K grid, self-only)"}))
    d = d.assign(Method=d.Method.replace({"DP-NSA (grid8)": "DP-NSA",
                                          "DP-NSA (grid8, self-only)": "DP-NSA (self-only)"}))
    main = ["DP-NSA (self-only)", "DP-NSA", "DeepSAD", "TabularResNet", "XGBoost"]
    mac("RevSweepDatasets", d.Dataset.nunique(), "{:d}")
    m = d.groupby(["Dataset", "Method", "Frac"]).AUPRC.mean().unstack()
    chg = (m[0.01] - m[1.0]).unstack()
    rel = ((m[0.01] - m[1.0]) / m[1.0]).unstack()
    rows = ""
    for scope, idx in (("All", chg.index), ("Orig", ORIG)):
        c, r = chg.loc[idx], rel.loc[idx]
        lev = m.loc[idx]
        for meth in main + ["DP-NSA (K grid)", "DP-NSA (K grid, self-only)"]:
            k = key(meth).replace(" (K grid, self-only)", "KgridSelfOnly").replace(" (K grid)", "Kgrid")
            mac(f"Rev{scope}Drop{k}", c[meth].mean())
            full = lev.xs(meth, level="Method")
            # relative change of the mean curve, as in Figure 4(b)
            mac(f"Rev{scope}RelDrop{k}",
                100 * (full[0.01].mean() - full[1.0].mean()) / full[1.0].mean(), "{:.1f}")
            if scope == "All":
                mac(f"RevAbsDegrad{k}",
                    abs(100 * (full[0.01].mean() - full[1.0].mean()) / full[1.0].mean()), "{:.1f}")
            mac(f"Rev{scope}Full{k}", full[1.0].mean())
            mac(f"Rev{scope}Scarce{k}", full[0.01].mean())
        for ref in ("DP-NSA (self-only)", "DP-NSA"):
            for o in ("DeepSAD", "TabularResNet", "XGBoost"):
                x = c[ref] - c[o]
                p = wil(c[ref], c[o])
                tag = f"Rev{scope}Flat{key(ref)}vs{o}"
                mac(tag + "Wins", int((x > 0).sum()), "{:d}")
                mac(tag + "N", int(len(x)), "{:d}")
                mac(tag + "P", pfmt(p), "{}")
                s1 = lev.xs(ref, level="Method")[0.01]
                s2 = lev.xs(o, level="Method")[0.01]
                y = s1 - s2
                tg = f"Rev{scope}Scarce{key(ref)}vs{o}"
                mac(tg + "Wins", int((y > 0).sum()), "{:d}")
                mac(tg + "Loss", int((y < 0).sum()), "{:d}")
                mac(tg + "P", pfmt(wil(s1, s2)), "{}")
                f1 = lev.xs(ref, level="Method")[1.0]
                f2 = lev.xs(o, level="Method")[1.0]
                z = f1 - f2
                tf = f"Rev{scope}Full{key(ref)}vs{o}"
                mac(tf + "Wins", int((z > 0).sum()), "{:d}")
                mac(tf + "Loss", int((z < 0).sum()), "{:d}")
                mac(tf + "P", pfmt(wil(f1, f2)), "{}")
    # table of degradation (all datasets)
    c, r, lev = chg, rel, m
    for meth in main:
        full = lev.xs(meth, level="Method")
        flat = ""
        if meth.startswith("DP-NSA (self"):
            flat = "---"
        else:
            p = wil(c["DP-NSA (self-only)"], c[meth])
            w = int((c["DP-NSA (self-only)"] - c[meth] > 0).sum())
            flat = f"{w}/{len(c)} & {pfmt(p)}"
        if flat == "---":
            flat = "--- & ---"
        rows += (f"{NAME[meth]} & {full[1.0].mean():.3f} & {full[0.01].mean():.3f} & "
                 f"{100 * (full[0.01].mean() - full[1.0].mean()) / full[1.0].mean():+.1f} & "
                 f"{flat} \\\\\n")
    write("tab_rev_slope.tex",
          "Method & 100\\% & 1\\% & Change & Flatter & $p$ \\\\\n"
          "\\midrule\n" + rows,
          "Label-scarcity sweep under the matched protocol: mean AUPRC over the "
          f"{c.shape[0]} datasets with all and with one per cent of the labelled "
          "anomalies, and the relative change between them, in per cent. Flatter: datasets on "
          "which the self-only configuration degrades less than the method, with the "
          "Wilcoxon signed-rank $p$-value.", "tab:rev_slope", "lrrrrr")
    # cost (M5)
    cost = d.groupby("Method")[["n_configs", "seconds"]].mean()
    cc = d[d.Dataset == "CreditCard"].groupby("Method").seconds.mean()
    rows = ""
    for meth in ["DP-NSA", "DP-NSA (K grid)", "DeepSAD", "TabularResNet", "XGBoost"]:
        lab = NAME.get(meth, meth.replace("(K grid)", "($K$ only)"))
        rows += (f"{lab} & {int(cost.loc[meth, 'n_configs'])} & "
                 f"{thou(cost.loc[meth, 'seconds'])} & {thou(cc.loc[meth])} \\\\\n")
        mac(f"RevSecCC{key(meth).replace(' (K grid)', 'Kgrid')}", thou(cc.loc[meth]), "{}")
        mac(f"RevConfigs{key(meth).replace(' (K grid)', 'Kgrid')}", int(cost.loc[meth, "n_configs"]), "{:d}")
    write("tab_rev_cost.tex",
          "Method & Configs. & Mean (s) & CreditCard (s) \\\\\n\\midrule\n" + rows,
          "Search budget of the label-scarcity sweep: configurations evaluated on the "
          "calibration split at every fraction, and mean wall-clock time of search plus "
          "final fit, over all datasets and on CreditCard. The two DP-NSA rules come "
          "from the same fits.", "tab:rev_cost", "lrrr")

    # supplement: 3-configuration (K only) against 8-configuration search
    rows = ""
    for meth, lab in (("DP-NSA (K grid)", "DP-NSA, $K$ only (3)"),
                      ("DP-NSA", "DP-NSA, grid (8)"),
                      ("DP-NSA (K grid, self-only)", "Self-only, $K$ only (3)"),
                      ("DP-NSA (self-only)", "Self-only, grid (8)")):
        full = m.xs(meth, level="Method")
        vals = " & ".join(f"{full[f].mean():.3f}" for f in sorted(full.columns, reverse=True))
        rows += f"{lab} & {vals} \\\\\n"
    fr = sorted(m.columns, reverse=True)
    write("tab_rev_kgrid.tex",
          "Search & " + " & ".join(f"{f*100:g}\\%" for f in fr) + " \\\\\n\\midrule\n" + rows,
          "Size of the search of DP-NSA under label scarcity: mean AUPRC by fraction of "
          "labelled anomalies when only $K$ is selected (3 configurations) and when "
          "$K$, the radius quantile and the shrinkage coefficient are selected (8), "
          "on the calibration split subsampled to the same fraction.",
          "tab:rev_kgrid", "l" + "r" * len(fr))
    # how often grid8 picks each configuration
    g = d[d.Method == "DP-NSA"].Config.value_counts(normalize=True)
    mac("RevGridTopConfigShare", 100 * g.iloc[0], "{:.0f}")


# ---------------------------------------------------------------- M6
def m6(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp15_shift_results.csv")))
    # ECG5000 of the first freeze has no type labels (its only "type" removes every
    # anomaly); from frozen_20261204 on it carries the original UCR classes.
    ty = d[d.Holdout != "temporal"]
    ty = ty[~((ty.Dataset == "ECG5000") & (ty.Holdout.astype(str) == "0"))]
    ref = ty[ty.Holdout == "none"].groupby(["Dataset", "Rule", "Eval"]).AUPRC.mean()
    rows = []
    for (ds, rule, ev), r in ref.items():
        if ev in ("all", "seen_types"):
            continue
        h = ty[(ty.Dataset == ds) & (ty.Rule == rule) & (ty.Holdout == ev) & (ty.Eval == ev)]
        un = r if rule in ("Deep SVDD", "iForest") else (h.AUPRC.mean() if len(h) else np.nan)
        rows.append(dict(ds=ds, rule=rule, t=ev, seen=r, unseen=un))
    t = pd.DataFrame(rows).dropna()
    # a dataset enters only if the label-consuming methods could run on its types
    t = t[t.ds.isin(t.loc[t.rule == "XGBoost", "ds"].unique())]
    s = t.groupby("rule")[["seen", "unseen"]].mean()
    s["cost"] = s.unseen - s.seen
    s = s.sort_values("unseen", ascending=False)
    mac("RevUnseenTypes", t.groupby("rule").size().max(), "{:d}")
    mac("RevUnseenDatasets", t.ds.nunique(), "{:d}")
    mac("RevUnseenDatasetList", ds_list(t.ds.unique()), "{}")
    body = ""
    for rule, r in s.iterrows():
        body += f"{NAME.get(rule, rule)} & {r.seen:.3f} & {r.unseen:.3f} & {r.cost:+.3f} \\\\\n"
        k = key(rule).replace(" ", "").replace("(", "").replace(")", "").replace("=", "")
        mac(f"RevSeen{k}", r.seen)
        mac(f"RevUnseen{k}", r.unseen)
        mac(f"RevUnseenCost{k}", r.cost, "{:+.3f}")
    write("tab_rev_unseen.tex",
          "Method & Seen & Held out & Change \\\\\n\\midrule\n" + body,
          f"Unseen anomaly types: mean test AUPRC on each anomaly type when it is part "
          f"of the training and calibration splits (seen) and when it is removed from "
          f"both (held out), over {t.groupby('rule').size().max()} types of "
          + ds_list(t.ds.unique()) + ". Methods that use no anomaly labels are unaffected by "
          "construction.", "tab:rev_unseen", "lrrr")
    # paired over the held-out types: does the self-only rule lose less than each method?
    c = t[~t.rule.isin(["Deep SVDD", "iForest"])].assign(cost=lambda x: x.unseen - x.seen)
    c = c.pivot_table(index=["ds", "t"], columns="rule", values="cost")
    so = "DP-NSA (self-only)"
    for other in ("XGBoost", "DeepSAD", "TabularResNet", "DP-NSA"):
        k = key(other).replace(" ", "").replace("(", "").replace(")", "").replace("=", "")
        mac(f"RevUnseenLess{k}", int((c[so] > c[other]).sum()), "{:d}")
        mac(f"RevUnseenLess{k}P", pfmt(wilcoxon(c[so], c[other]).pvalue), "{}")
        mac(f"RevUnseenMedCost{k}", c[other].median(), "{:+.3f}")
    mac("RevUnseenMedCostSelfOnly", c[so].median(), "{:+.3f}")
    # Holm over the 4 comparisons of the self-only rule
    others = ["XGBoost", "DeepSAD", "TabularResNet", "DP-NSA"]
    ps = pd.Series({o: wilcoxon(c[so], c[o]).pvalue for o in others}).sort_values()
    adj, run = {}, 0.0
    for i, (o, pv) in enumerate(ps.items()):
        run = max(run, min(1.0, (len(ps) - i) * pv))
        adj[o] = run
    for o in others:
        k = key(o).replace(" ", "").replace("(", "").replace(")", "").replace("=", "")
        mac(f"RevUnseenLess{k}PHolm", pfmt(adj[o]), "{}")
    # held-out level, paired over types: self-only against Deep SAD
    lv = t.pivot_table(index=["ds", "t"], columns="rule", values="unseen")
    mac("RevUnseenLevelWinsDeepSAD", int((lv[so] > lv["DeepSAD"]).sum()), "{:d}")
    mac("RevUnseenLevelDeepSADP", pfmt(wilcoxon(lv[so], lv["DeepSAD"]).pvalue), "{}")
    # per-type detail (supplement)
    cols = [so, "DP-NSA", "DeepSAD", "TabularResNet", "XGBoost", "DevNet"]
    cols = [x for x in cols if x in c.columns]
    tlab = {"old_MI(3,4)": "old MI", "rhythm_conduction(5,7,8,9,14,15)": "rhythm/cond."}
    body = ""
    for (dsn, ty_), r in c[cols].iterrows():
        body += (f"{FULLNAME.get(dsn, dsn)} & {tlab.get(ty_, ty_)} & "
                 + " & ".join(f"{r[x]:+.3f}" for x in cols) + " \\\\\n")
    body += "\\midrule\n\\multicolumn{2}{l}{Mean} & " + " & ".join(f"{c[x].mean():+.3f}" for x in cols) + " \\\\\n"
    body += "\\multicolumn{2}{l}{Median} & " + " & ".join(f"{c[x].median():+.3f}" for x in cols) + " \\\\\n"
    hdr = "Dataset & Type & " + " & ".join(NAME.get(x, x).replace("DP-NSA (self-only)", "Self-only")
                                         for x in cols) + " \\\\\n\\midrule\n"
    write("tab_rev_unseen_types.tex", hdr + body,
          "Change in test AUPRC on each anomaly type when it is held out of the training and "
          "calibration splits (held out minus seen), per type and method, averaged over 5 seeds.",
          "tab:rev_unseen_types", "ll" + "r" * len(cols))
    # sensitivity (post hoc): drop ceiling types, where no label-consuming method
    # changes by 0.05 AUPRC or more
    ceil = c[cols].abs().max(axis=1) < 0.05
    ci = c[~ceil]
    mac("RevUnseenCeilTypes", int(ceil.sum()), "{:d}")
    mac("RevUnseenInfTypes", int((~ceil).sum()), "{:d}")
    for o in cols:
        k = key(o).replace(" ", "").replace("(", "").replace(")", "").replace("=", "")
        mac(f"RevUnseenInfCost{k}", ci[o].mean(), "{:+.3f}")
    for o in others:
        k = key(o).replace(" ", "").replace("(", "").replace(")", "").replace("=", "")
        mac(f"RevUnseenInfLess{k}", int((ci[so] > ci[o]).sum()), "{:d}")
        mac(f"RevUnseenInfLess{k}P", pfmt(wilcoxon(ci[so], ci[o]).pvalue), "{}")
    tp = d[d.Holdout == "temporal"].groupby("Rule").AUPRC.agg(["mean", "std"])
    for rule, r in tp.iterrows():
        k = key(rule).replace(" ", "").replace("(", "").replace(")", "").replace("=", "")
        mac(f"RevTemporal{k}", r["mean"])


# ---------------------------------------------------------------- M8 / M10
def m8(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp16_pretrain_ssl_results.csv")))
    p = d.groupby(["Method", "Frac"]).AUPRC.mean().unstack()
    sd = d.groupby(["Method", "Frac"]).clone_AUPRC_std.mean().unstack()
    lab = {"DP-NSA": "DP-NSA", "DP-NSA+DAE": "DP-NSA, DAE init.",
           "DP-NSA+SCARF": "DP-NSA, SCARF init.",
           "DAE+FT": "DAE, fine-tuned", "SCARF+FT": "SCARF, fine-tuned",
           "DAE": "DAE, no labels"}
    fr = sorted(p.columns, reverse=True)
    body = ""
    for meth in lab:
        vals = " & ".join(f"{p.loc[meth, f]:.3f}" for f in fr)
        spread = f"{sd.loc[meth, 0.01]:.3f}" if meth in sd.index and not np.isnan(sd.loc[meth, 0.01]) else "---"
        body += f"{lab[meth]} & {vals} & {spread} \\\\\n"
        k = meth.replace("+", "").replace("-", "")
        mac(f"RevSSLFull{k}", p.loc[meth, 1.0])
        mac(f"RevSSLScarce{k}", p.loc[meth, 0.01])
        if spread != "---":
            mac(f"RevSSLSpread{k}", sd.loc[meth, 0.01])
    # paired per-dataset comparison with DP-NSA at 1% (Wilcoxon, Holm over the 2 fine-tuned baselines)
    pd_ = d[d.Frac == 0.01].groupby(["Method", "Dataset"]).AUPRC.mean()
    ref = pd_.loc["DP-NSA"]
    raw = {}
    for meth in ("DAE+FT", "SCARF+FT", "DP-NSA+DAE", "DP-NSA+SCARF"):
        o = pd_.loc[meth].reindex(ref.index)
        k = meth.replace("+", "").replace("-", "")
        mac(f"RevSSLWins{k}", int((ref > o).sum()), "{:d}")
        mac(f"RevSSLN{k}", int(len(ref)), "{:d}")
        raw[k] = wilcoxon(ref, o).pvalue
    ft = sorted(("DAEFT", "SCARFFT"), key=lambda k: raw[k])
    run = 0.0
    for i, k in enumerate(ft):
        run = max(run, min(1.0, (len(ft) - i) * raw[k]))
        mac(f"RevSSLHolm{k}", run, "{:.3f}")
    write("tab_rev_ssl.tex",
          "Method & " + " & ".join(f"{int(f*100)}\\%" for f in fr) + " & s.d. \\\\\n"
          "\\midrule\n" + body,
          "Unsupervised pre-training of the encoder and self-supervised baselines: mean "
          "AUPRC over the 10 original datasets by fraction of labelled anomalies (calibration "
          "subsampled to the same fraction; DP-NSA selects only $K$, as in the benchmark). Init.: the encoder of DP-NSA is pre-trained before the geometric "
          "phase; fine-tuned: the pre-trained encoder with a class-balanced classifier "
          "head. s.d.: standard deviation of AUPRC across the 5 clones of each "
          "repertoire at one per cent.", "tab:rev_ssl",
          "l" + "r" * (len(fr) + 1))


# ---------------------------------------------------------------- M2
def m2(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp12_covariance_results.csv")))
    b = d[d.Part == "B"]
    s = b.groupby("alpha")[["AUPRC_contrastive", "AUPRC_self_only", "alpha_used_mean"]].mean()
    wins = {}
    piv = b.groupby(["Dataset", "alpha"]).AUPRC_contrastive.mean().unstack()
    body = ""
    lab = {"0.1": "Fixed, $\\alpha=0.1$", "lw": "Ledoit--Wolf", "oas": "OAS"}
    for a in ["0.1", "lw", "oas"]:
        r = s.loc[a]
        w = "---" if a == "0.1" else f"{int((piv[a] > piv['0.1']).sum())}/{len(piv)} ({pfmt(wil(piv[a], piv['0.1']))})"
        body += (f"{lab[a]} & {r.alpha_used_mean:.3f} & {r.AUPRC_contrastive:.3f} & "
                 f"{r.AUPRC_self_only:.3f} & {w} \\\\\n")
        k = {"0.1": "Fixed", "lw": "LW", "oas": "OAS"}[a]
        mac(f"RevShrink{k}", r.AUPRC_contrastive)
        mac(f"RevShrinkAlpha{k}", r.alpha_used_mean)
        if a != "0.1":
            mac(f"RevShrink{k}Wins", int((piv[a] > piv["0.1"]).sum()), "{:d}")
            mac(f"RevShrink{k}P", pfmt(wil(piv[a], piv["0.1"])), "{}")
            dd = piv[a] - piv["0.1"]
            mac(f"RevShrink{k}MaxGain", dd.max())
            mac(f"RevShrink{k}MaxGainDs", dd.idxmax(), "{}")
            mac(f"RevShrink{k}MaxLoss", dd.min())
            mac(f"RevShrink{k}MaxLossDs", dd.idxmin(), "{}")
    write("tab_rev_shrink.tex",
          "Shrinkage & Mean $\\alpha$ & AUPRC & AUPRC (self-only) & Better than fixed \\\\\n"
          "\\midrule\n" + body,
          "Fixed shrinkage against the data-driven Ledoit--Wolf and OAS intensities, "
          "estimated for every component at every re-estimation, with the $K$ selected "
          "on calibration. Mean over the 10 original datasets; the last column counts the "
          "datasets on which the data-driven intensity improves on the fixed one, with "
          "the Wilcoxon $p$-value.", "tab:rev_shrink", "lrrrr")
    a = d[d.Part == "A"]
    a = a.assign(alpha=a.alpha.astype(float))
    pa = a.groupby(["K_cfg", "alpha", "eps"]).AUPRC_contrastive.mean().unstack()
    pc = np.log10(a.groupby(["K_cfg", "alpha", "eps"]).cond_mean.mean()).unstack()
    body = ""
    for (K, al), r in pa.iterrows():
        cvals = pc.loc[(K, al)]
        body += (f"{K} & {al:g} & " + " & ".join(f"{v:.3f}" for v in r.values) + " & "
                 + " & ".join(fmt_cond(v) for v in cvals.values) + " \\\\\n")
    eps = [f"$10^{{{int(np.log10(e))}}}$" for e in pa.columns]
    write("tab_rev_alphaeps.tex",
          "$K$ & $\\alpha$ & " + " & ".join(f"AUPRC {e}" for e in eps) + " & "
          + " & ".join(f"$\\log_{{10}}\\kappa$ {e}" for e in eps) + " \\\\\n\\midrule\n" + body,
          "Joint sensitivity to the shrinkage coefficient $\\alpha$ and the ridge term "
          "$\\epsilon$ (columns) on Arrhythmia, Musk and Mammography: mean AUPRC and "
          "mean $\\log_{10}$ condition number $\\kappa$ of the Self covariances. "
          "sing.: the condition number exceeds what single precision resolves, so the "
          "covariance cannot be recovered from the inverse used by the detector in at least "
          "one component.",
          "tab:rev_alphaeps", "rr" + "r" * (2 * len(eps)))
    # exp12 clamps non-positive eigenvalues at 1e-300, so log10(kappa) > 15 flags a
    # numerically singular covariance, not a measured condition number
    shrunk = pc[pc.index.get_level_values("alpha") >= 0.01]
    assert (shrunk <= COND_SING).all().all()
    mac("RevCondMaxFinite", shrunk.max().max(), "{:.1f}")  # with shrinkage alpha >= 0.01
    mac("RevSingCells", int((pc > COND_SING).sum().sum()), "{:d}")
    # Stability of Mahalanobis distances: Spearman correlation of test distances between
    # the fitted covariance and 20 bootstrap re-estimates, by component size (shrunk only)
    c = pd.read_csv(os.path.join(fz, "exp12_components_results.csv"))
    c = c[c.Part == "A"].assign(alpha=lambda x: x.alpha.astype(float))
    c = c[c.alpha >= 0.01]
    small, large = c[c.n_members <= 20], c[c.n_members > 100]
    mac("RevStabSmallN", 20, "{:d}")
    mac("RevStabSmall", small.dist_spearman.mean(), "{:.3f}")
    mac("RevStabSmallMin", small.dist_spearman.min(), "{:.3f}")
    mac("RevStabLarge", large.dist_spearman.mean(), "{:.3f}")


COND_SING = 15.0


def fmt_cond(v):
    return "sing." if v > COND_SING else f"{v:.1f}"


# ---------------------------------------------------------------- M3
def m3(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp13_radius_results.csv")))
    fixed = d[d.Radius.str.startswith("q=")]
    best = fixed.loc[fixed.groupby(["Dataset", "Seed"]).AUPRC_cal_contrastive.idxmax()]
    d = pd.concat([d, best.assign(Radius="calibration-selected")], ignore_index=True)
    s = d.groupby("Radius")[["AUPRC_contrastive", "AUPRC_self_only", "nominal_FPR", "FPR",
                             "recall", "F1"]].mean()
    order = ["q=0.80", "q=0.90", "q=0.95", "q=0.99", "contamination", "calibration-selected",
             "conformal"]
    lab = {"q=0.80": "$q=0.80$", "q=0.90": "$q=0.90$", "q=0.95": "$q=0.95$ (paper)",
           "q=0.99": "$q=0.99$", "contamination": "$q = 1-\\hat\\rho$",
           "calibration-selected": "$q$ selected on calibration",
           "conformal": "Split conformal, level $0.95$"}
    body = ""
    for r in order:
        x = s.loc[r]
        body += (f"{lab[r]} & {x.AUPRC_contrastive:.3f} & {x.AUPRC_self_only:.3f} & "
                 f"{x.nominal_FPR:.3f} & {x.FPR:.3f} & {x.recall:.3f} \\\\\n")
        k = {"q=0.80": "QEighty", "q=0.90": "QNinety", "q=0.95": "QNinetyFive",
             "q=0.99": "QNinetyNine", "contamination": "Contam",
             "calibration-selected": "CalSel", "conformal": "Conformal"}[r]
        mac(f"RevRadius{k}", x.AUPRC_contrastive)
        mac(f"RevRadiusFPR{k}", x.FPR)
        mac(f"RevRadiusNomFPR{k}", x.nominal_FPR)
    mac("RevRadiusRangeLo", s.loc[order].AUPRC_contrastive.min())
    mac("RevRadiusRangeHi", s.loc[order].AUPRC_contrastive.max())
    write("tab_rev_radius.tex",
          "Radius rule & AUPRC & AUPRC (self-only) & Nominal FPR & Test FPR & Recall \\\\\n"
          "\\midrule\n" + body,
          "Choice of the radius $R_k$: threshold-free AUPRC of both rules, and the "
          "operating point the radius defines (a test sample is flagged when it lies "
          "outside every Self ellipsoid), against the nominal false-positive rate "
          "$1-q$. Mean over the 10 original datasets.", "tab:rev_radius", "lrrrrr")


# ---------------------------------------------------------------- M4
def m4(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp14_rank_results.csv")))
    s = d.groupby("beta")[["AUPRC_contrastive", "AUPRC_self_only", "r_eff_mean"]].mean()
    for b, r in s.iterrows():
        k = {0.0: "Zero", 0.01: "Small", 0.1: "Mid", 1.0: "Large"}[b]
        mac(f"RevRankAUPRC{k}", r.AUPRC_contrastive)
        mac(f"RevRankReff{k}", r.r_eff_mean, "{:.1f}")
    p = d[d.beta == 0].groupby("Dataset")[["r_probe", "probe_input", "probe_full", "probe_top",
                                           "probe_rest", "chance"]].mean()
    body = "".join(
        f"{ds} & {r.r_probe:.0f} & {r.chance:.3f} & {r.probe_input:.3f} & {r.probe_full:.3f} & "
        f"{r.probe_top:.3f} & {r.probe_rest:.3f} \\\\\n" for ds, r in p.iterrows())
    mac("RevProbeInput", p.probe_input.mean())
    mac("RevProbeFull", p.probe_full.mean())
    mac("RevProbeTop", p.probe_top.mean())
    mac("RevProbeRest", p.probe_rest.mean())
    mac("RevProbeRestAboveChance", int((p.probe_rest > 2 * p.chance).sum()), "{:d}")
    mac("RevProbeCC", p.loc["CreditCard", "probe_rest"])
    mac("RevProbeCCTop", p.loc["CreditCard", "probe_top"])
    write("tab_rev_rank.tex",
          "Dataset & $r$ & Chance & Input & Latent & Top $r$ PCs & Remaining PCs \\\\\n"
          "\\midrule\n" + body,
          "Linear probes on the latent space of DP-NSA (clone 0, no rank penalty): test "
          "AUPRC of a class-balanced logistic regression fitted on the calibration split, "
          "using the input features, all latent coordinates, the leading $r=\\lceil r_{eff}"
          "\\rceil$ principal components of the Self latents, or the remaining ones.",
          "tab:rev_rank", "lrrrrrr")


# ---------------------------------------------------------------- M1
def m1(fz):
    d = ok(pd.read_csv(os.path.join(fz, "exp11_convergence_results.csv")))
    s = d.groupby(["K_protocol", "T_re"])[["AUPRC_contrastive", "AUPRC_self_only",
                                           "frac_reassign_last5"]].mean()
    body = ""
    for (proto, T), r in s.iterrows():
        body += (f"{'selected' if proto == 'selected' else '$K=5$'} & {T} & "
                 f"{r.AUPRC_contrastive:.3f} & {r.AUPRC_self_only:.3f} & "
                 f"{100 * r.frac_reassign_last5:.1f} \\\\\n")
    sel = s.loc["selected"]
    mac("RevTreLo", sel.AUPRC_contrastive.min())
    mac("RevTreHi", sel.AUPRC_contrastive.max())
    mac("RevReassignSel", 100 * sel.loc[20, "frac_reassign_last5"], "{:.1f}")
    mac("RevReassignForced", 100 * s.loc["forced"].loc[20, "frac_reassign_last5"], "{:.1f}")
    tr = pd.read_csv(os.path.join(fz, "exp11_trace_results.csv.gz"))
    t20 = tr[(tr.T_re == 20)]
    last = t20[t20.epoch >= t20.epoch.max() - 4]
    for k in (1, 3, 5):
        x = last[last.K == k]
        if len(x):
            mac(f"RevReassignK{k}", 100 * x.frac_reassign.median(), "{:.1f}")
            rj = ((x.loss_batch_new - x.loss_batch_old) /
                  x.loss_batch_old.abs().clip(lower=1e-9)).median()
            mac(f"RevJumpK{k}", 100 * rj, "{:+.0f}")
    k1 = t20[t20.K == 1].groupby("epoch").loss_train.median()
    mac("RevLossFirst", k1.iloc[0], "{:.2f}")
    mac("RevLossLast", k1.iloc[-1], "{:.2f}")
    write("tab_rev_conv.tex",
          "$K$ & $T_{re}$ & AUPRC & AUPRC (self-only) & Reassigned (\\%) \\\\\n\\midrule\n" + body,
          "Sensitivity to the re-estimation period $T_{re}$ ($20$ in every other experiment), with the "
          "$K$ selected on calibration and with $K=5$ forced. The last column is the mean "
          "percentage of Self samples whose recognizing ellipsoid changes at a "
          "re-estimation during the last 5 epochs.", "tab:rev_conv", "lrrrr")


# ---------------------------------------------------------------- M7
def m7():
    b = ok(pd.read_csv(os.path.join(REV, "exp1_benchmark_results.csv")))
    means = b.groupby(["Dataset", "Method"]).AUPRC.mean().unstack()
    mac("RevBenchDatasets", len(means), "{:d}")
    ranks = means.rank(axis=1, ascending=False).mean()
    for m_, v in ranks.items():
        k = key(m_).replace(" ", "").replace("(", "").replace(")", "").replace("-", "")
        mac(f"RevRank{k}", v, "{:.2f}")
    uns = [c for c in ["Deep SVDD", "Deep MS-SVDD", "iForest", "OCSVM", "ContrastiveAE"]
           if c in means]
    mac("RevBeatsUnsup", int((means["DP-NSA"] > means[uns].max(axis=1)).sum()), "{:d}")
    # best method per dataset (Supplementary, "Best method per dataset")
    sds = b.groupby(["Dataset", "Method"]).AUPRC.std().unstack()
    best = means.idxmax(axis=1)
    ours = best[best.isin(["DP-NSA", "DP-NSA (self-only)"])].index
    mac("RevBestXGBoost", int((best == "XGBoost").sum()), "{:d}")
    mac("RevBestDeepSAD", int((best == "DeepSAD").sum()), "{:d}")
    mac("RevBestOurs", len(ours), "{:d}")
    mac("RevBestOursList", ", ".join(sorted(ours)), "{}")
    mac("RevBestDeepSADList", " and ".join(sorted(best[best == "DeepSAD"].index)), "{}")
    marg, below = [], 0
    for ds in ours:
        srt = means.loc[ds].sort_values(ascending=False)
        marg.append(srt.iloc[0] - srt.iloc[1])
        below += int(srt.iloc[0] - srt.iloc[1] < sds.loc[ds, srt.index[0]])
    mac("RevBestOursMarginLo", min(marg), "{:.3f}")
    mac("RevBestOursMarginHi", max(marg), "{:.3f}")
    mac("RevBestOursBelowSd", below, "{:d}")
    body = ""
    for o in ["XGBoost", "DeepSAD", "TabularResNet", "DevNet", "DP-NSA (self-only)",
              "Deep SVDD", "iForest"]:
        dl, lo, hi, n = pooled_delta(means, "DP-NSA", o)
        body += f"{NAME.get(o, o)} & {dl:+.2f} & $[{lo:+.2f}, {hi:+.2f}]$ & {magnitude(dl)} \\\\\n"
        k = key(o).replace(" ", "").replace("(", "").replace(")", "").replace("-", "")
        mac(f"RevCliff{k}", dl, "{:+.2f}")
        mac(f"RevCliffLo{k}", lo, "{:+.2f}")
        mac(f"RevCliffHi{k}", hi, "{:+.2f}")
    write("tab_rev_cliff.tex",
          "DP-NSA against & $\\delta$ & 95\\% CI & Magnitude \\\\\n\\midrule\n" + body,
          f"Cliff's $\\delta$ of DP-NSA against each method, computed over the "
          f"per-dataset mean AUPRC of the {len(means)} benchmark datasets, with a "
          "bootstrap interval over datasets. $\\delta$ compares the two sets of per-dataset means as unpaired samples, so it measures the overlap of the distributions, not the paired win count. Magnitudes follow the conventional thresholds (negligible below 0.147, small below 0.33, medium below 0.474).",
          "tab:rev_cliff", "lrrl")
    rows = ""
    meths = ["DP-NSA", "DP-NSA (self-only)", "XGBoost", "DeepSAD", "TabularResNet"]
    from scipy import stats
    for ds in sorted(means.index):
        cells = []
        for m_ in meths:
            x = b[(b.Dataset == ds) & (b.Method == m_)].AUPRC.values
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            cells.append(f"{x.mean():.3f} $\\pm$ {h:.3f}")
        rows += f"{ds} & " + " & ".join(cells) + " \\\\\n"
    write("tab_rev_ci.tex",
          "Dataset & " + " & ".join(NAME.get(m_, m_) for m_ in meths) + " \\\\\n\\midrule\n" + rows,
          "Per-dataset AUPRC, mean over 5 seeds with the half-width of the 95\\% "
          "Student-$t$ interval.", "tab:rev_ci", "l" + "r" * len(meths))


# ---------------------------------------------------------------- slopes (interaction)
def slopes():
    """Bootstrap over datasets of the difference in slope (AUPRC vs log10 budget),
    as in experiments/exp9_trend_saliency.py, for both rules against each baseline."""
    e = pd.read_csv(os.path.join(REV, "exp6_escasez_results.csv"))
    e = e[~e.invariant].dropna(subset=["AUPRC"])
    fr = sorted(e.Frac.unique())
    x = np.log10(fr)
    sl = {}
    for m_, g in e.groupby("Method"):
        piv = g.groupby(["Dataset", "Frac"]).AUPRC.mean().unstack()[fr]
        sl[m_] = pd.Series([np.polyfit(x, r, 1)[0] for r in piv.values], index=piv.index)
    sl = pd.DataFrame(sl)
    rng = np.random.RandomState(0)
    idx = rng.randint(0, len(sl), (10000, len(sl)))
    for ref in ("DP-NSA (self-only)", "DP-NSA"):
        for o in ("DeepSAD", "TabularResNet", "XGBoost"):
            dd = (sl[ref] - sl[o]).values
            boots = dd[idx].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            tag = f"RevSlopeDiff{key(ref)}vs{o}"
            mac(tag, dd.mean())
            mac(tag + "Lo", lo)
            mac(tag + "Hi", hi)



# ---------------------------------------------------------------- M5: robustness and regimes
STATS = os.environ.get("DPNSA_STATS", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results", "revision", "dataset_stats.csv"))


def m5_robust(fz):
    """(i) Is the flatness of the self-only rule a floor effect? Datasets on which it is near
    chance at the full budget (AUPRC < 2 rho, rule fixed before looking at the outcome of the
    test) cannot degrade; the paired test is repeated without them.
    (ii) Is the gap to Deep SAD at 1% explained by N, d, N/d or rho (Spearman)?"""
    d = ok(pd.read_csv(os.path.join(fz, "exp10_tuned_results.csv")))
    m = d.groupby(["Method", "Frac", "Dataset"]).AUPRC.mean()
    st = pd.read_csv(STATS).set_index("Dataset")
    so = "DP-NSA (grid8, self-only)"
    miss = sorted(set(m[so, 1.0].index) - set(st.index))
    if miss:
        raise SystemExit(f"{STATS} lacks {miss}: run analysis/make_tables.py where data/ is complete")
    near = [ds for ds in m[so, 1.0].index if m[so, 1.0][ds] < 2 * st.rho[ds]]
    mac("RevNearChanceN", len(near), "{:d}")
    mac("RevNearChanceList", ", ".join(sorted(near)), "{}")
    keep = [ds for ds in m[so, 1.0].index if ds not in near]
    loss_so = (m[so, 1.0] - m[so, 0.01])[keep]
    for other in ("XGBoost", "TabularResNet", "DeepSAD"):
        lo = (m[other, 1.0] - m[other, 0.01])[keep]
        k = key(other)
        mac(f"RevRobFlat{k}Wins", int((loss_so < lo).sum()), "{:d}")
        mac(f"RevRobFlat{k}N", len(keep), "{:d}")
        p = wilcoxon(loss_so, lo).pvalue
        mac(f"RevRobFlat{k}P", pfmt(p), "{}")
    from scipy.stats import spearmanr
    gap = (m["DP-NSA (grid8)", 0.01] - m["DeepSAD", 0.01])
    st = st.loc[gap.index].assign(Nd=lambda x: x.N / x.d)
    rs = {c: spearmanr(gap, st[c]).statistic for c in ("N", "d", "Nd", "rho")}
    mac("RevGapDeepSADMaxAbsRho", max(abs(v) for v in rs.values()), "{:.2f}")
    worst = gap.sort_values().index[:4]
    mac("RevGapDeepSADWorstList", ", ".join(worst), "{}")
    mac("RevGapDeepSADWorstShare", gap[worst].sum() / gap[gap < 0].sum() * 100, "{:.0f}")
    best = gap[gap > 0].sort_values(ascending=False).index
    mac("RevGapDeepSADWinsList", ", ".join(best), "{}")
    mac("RevGapDeepSADWinsN", len(best), "{:d}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for fn in (m5, m5_robust, m6, m8, m2, m3, m4, m1):
        fn(a.frozen)
    m7()
    slopes()
    # smallest attainable two-sided Wilcoxon p-value with n paired datasets: 2^(1-n)
    for tag, n in (("Sweep", int(MAC["RevSweepDatasets"])), ("Bench", int(MAC["RevBenchDatasets"]))):
        e = int(np.floor(np.log10(2.0 ** (1 - n))))
        mac(f"RevMinP{tag}", f"{2.0 ** (1 - n) / 10 ** e:.1f} \\times 10^{{{e}}}", "{}")
    lines = [f"% Generated by analysis/make_revision_tables.py on {datetime.now():%Y-%m-%d %H:%M}\n"
             "% Source: the frozen revision runs. DO NOT EDIT BY HAND.\n"]
    for k in sorted(MAC):
        lines.append(f"\\newcommand{{\\dp{k}}}{{{MAC[k]}}}\n")
    open(os.path.join(OUT, "cifras_rev.tex"), "w", encoding="utf-8").write("".join(lines))
    print(f"  [OK] cifras_rev.tex ({len(MAC)} macros)")


if __name__ == "__main__":
    main()
