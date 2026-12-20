"""Final regeneration of every table, figure and in-text number of the revised paper, on the
server (where all datasets are available).

    python scripts/final_tables.py --frozen results/runs/frozen_20261204 [--out paper_final]

Steps (each one stops on error):
 1. analysis/build_revision_results.py  frozen set -> results/revision (checks SHA256)
 2. experiments/exp9_trend_saliency.py --parte tendencia
                                        Page's L test and slopes on the matched sweep
 3. analysis/make_tables.py             Table 1 (with the 14 datasets), Tables 3-5,
                                        cifras.tex and dataset_stats.csv
 4. analysis/make_revision_tables.py    revision tables and cifras_rev.tex
 5. analysis/make_r2_tables.py          second-round tables S12-S16 and cifras_r2.tex
                                        (from results/revision/r2)
 6. analysis/make_figures.py            figures
 7. packs <out>/ into <out>.zip for download (sync option 14)
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def run(cmd, env=None):
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})})
    if r.returncode:
        sys.exit(f"step failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", default="paper_final")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    py = sys.executable
    run([py, "analysis/build_revision_results.py", "--frozen", a.frozen])
    rev = os.path.join(ROOT, "results", "revision")
    run([py, "experiments/exp9_trend_saliency.py", "--parte", "tendencia"], {"DPNSA_RESULTS": rev})
    env = {"DPNSA_PAPER_RESULTS": os.path.join(ROOT, "results", "revision"), "DPNSA_OUT": out}
    run([py, "analysis/make_tables.py"], env)
    stats = os.path.join(out, "dataset_stats.csv")
    shutil.copy2(stats, os.path.join(ROOT, "results", "revision", "dataset_stats.csv"))
    run([py, "analysis/make_revision_tables.py", "--frozen", a.frozen],
        {**env, "DPNSA_STATS": stats})
    r2 = os.path.join(ROOT, "results", "revision", "r2")
    if os.path.isdir(r2):
        run([py, "analysis/make_r2_tables.py", "--runs", r2], env)
    run([py, "analysis/make_figures.py"], env)
    shutil.make_archive(out, "zip", out)
    print(f"\nOK -> {out}.zip  (tables, cifras.tex, cifras_rev.tex, dataset_stats.csv, figures)")


if __name__ == "__main__":
    main()
