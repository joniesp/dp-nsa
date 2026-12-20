"""Level 1: the tables, figures and in-text numbers of the paper are regenerated
from the released per-seed results and compared against the manuscript.

The reference is the revised manuscript (December 2026): results/revision/ holds
its result set, assembled from the frozen revision runs by
analysis/build_revision_results.py, and results/revision/r2/ the runs added for
reviewers 2 and 3. The submitted version remains reproducible from results/paper/
with the tables of the tagged submission.

Runs on CPU in about a minute; no GPU, no PyTorch, no datasets needed. The
dataset-characteristic numbers (Table 1 and the dpN/dpDim/... macros) are
checked only when the datasets have been downloaded (see data/README.md).
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "reference"
HAY_DATOS = (ROOT / "data" / "creditcard.csv").exists()
# Macros computed from the raw datasets rather than from the results.
MACROS_DATOS = re.compile(r"^dp(N|Dim|NAnom|NoverD|Rho)[A-Z]")
FIGURAS = [(4, "label_scarcity"), (5, "repulsion_effect"), (6, "anisotropy_effect"),
           (7, "granularity_repertoire"), (8, "shrinkage_sensitivity"), (9, "effective_rank")]


RES = ROOT / "results" / "revision"
# The revision tables are computed from the frozen per-run set, archived on Zenodo
# (results/runs/frozen_20261204/, see results/README.md); skipped when absent.
FROZEN = pathlib.Path(os.environ.get("DPNSA_FROZEN", ROOT / "results" / "runs" / "frozen_20261204"))

RESULTADOS = ["exp1_benchmark_results.csv", "exp2_ablacion_results.csv", "exp5_sensibilidad_results.csv",
              "exp6_escasez_results.csv", "exp7_shrinkage_Arrhythmia.csv", "exp7_shrinkage_CreditCard.csv",
              "exp7_shrinkage_Mammography.csv", "exp7_shrinkage_Musk.csv", "exp9_tendencia.csv",
              "exp9_saliencia_control.csv"]


def test_released_results_are_present():
    """The analysis scripts skip missing inputs with a warning, so check them first."""
    faltan = [f for f in RESULTADOS if not (RES / f).exists()]
    assert not faltan, f"missing in results/revision/: {faltan}"


def lineas(p):
    texto = p.read_text(encoding="utf-8").replace("\r", "")
    return [l for l in texto.splitlines() if l.strip() and not l.startswith("%")]


def macros(p):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", p.read_text(encoding="utf-8")))


def correr(script, out, *args, **extra):
    env = dict(os.environ, DPNSA_OUT=str(out), DPNSA_PAPER_RESULTS=str(RES),
               OPENBLAS_NUM_THREADS="4", MPLBACKEND="Agg", **extra)
    r = subprocess.run([sys.executable, str(ROOT / "analysis" / script), *args], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r


@pytest.fixture(scope="module")
def tablas(tmp_path_factory):
    out = tmp_path_factory.mktemp("paper")
    correr("make_tables.py", out)
    return out


@pytest.mark.parametrize("tabla", ["tabla3_benchmark.tex", "tabla4_ablacion.tex", "tabla5_saliencia.tex"])
def test_table_matches_manuscript(tablas, tabla):
    assert lineas(tablas / tabla) == lineas(REF / tabla)


def test_table1_matches_manuscript(tablas):
    if not HAY_DATOS:
        pytest.skip("datasets not downloaded: Table 1 is computed from the raw data")
    assert lineas(tablas / "tabla1_datasets.tex") == lineas(REF / "tabla1_datasets.tex")


def test_in_text_numbers_match_manuscript(tablas):
    ref, gen = macros(REF / "cifras.tex"), macros(tablas / "cifras.tex")
    distintos = {k: (ref.get(k), gen[k]) for k in gen if gen[k] != ref.get(k)}
    assert not distintos, f"{len(distintos)} macros differ, e.g. {list(distintos.items())[:5]}"
    faltan = [k for k in ref if k not in gen and (HAY_DATOS or not MACROS_DATOS.match(k))]
    assert not faltan, f"missing macros: {faltan[:10]}"


def test_figures_are_generated_with_paper_numbering(tmp_path):
    correr("make_figures.py", tmp_path)
    hechas = sorted(p.name for p in (tmp_path / "figures").glob("*.pdf"))
    assert hechas == sorted(f"Figure_{n}_{x}.pdf" for n, x in FIGURAS)


@pytest.mark.parametrize("tabla", ["tab_r2_contam.tex", "tab_r2_ops.tex", "tab_r2_group.tex",
                                   "tab_r2_ple.tex", "tab_r2_mincomp.tex", "cifras_r2.tex"])
def test_reviewer_round_two_tables(tmp_path_factory, tabla):
    out = tmp_path_factory.getbasetemp() / "r2"
    if not (out / "cifras_r2.tex").exists():
        out.mkdir(exist_ok=True)
        correr("make_r2_tables.py", out, "--runs", str(RES / "r2"))
    assert lineas(out / tabla) == lineas(REF / tabla)


def test_revision_tables(tmp_path):
    if not FROZEN.exists():
        pytest.skip("frozen revision runs not downloaded (Zenodo archive)")
    correr("make_revision_tables.py", tmp_path, "--frozen", str(FROZEN),
           DPNSA_STATS=str(RES / "dataset_stats.csv"))
    for ref in sorted(REF.glob("tab_rev_*.tex")) + [REF / "cifras_rev.tex"]:
        assert lineas(tmp_path / ref.name) == lineas(ref), ref.name
