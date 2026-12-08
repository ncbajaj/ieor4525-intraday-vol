"""Reruns the significance tests of model.ipynb in place (sections 8, 11 and 12), so the notebook holds the only copy of the code.

Tests: day-level Diebold-Mariano with fixed-b inference and Holm correction, through Neil's xgb_compare.dm_pair and
xgb_step6.holm (the procedure of the XGBoost section; see TESTING_NOTE.md). Clark-West is kept as a supplementary column
for nested models. Section 8 (top-decile classification) uses his 5-day moving-block bootstrap of the PR-AUC difference
(xgb_step6.pr_auc_bootstrap).

Executes the set-up cells (helpers, data, section 2 and the prediction export) and then the classification cells of section 8 and every code cell of sections 11-12,
and saves the outputs into the notebook. Writes model_linear/sig_ablation_tests.csv, sig_pipeline_tests.csv and
sig_interaction_tests.csv and classification_pr_auc_tests.csv. Takes about 45 minutes.
Pass cell indices to run only those cells, e.g. after the set-up cells.

    python significance_tests.py
"""
import os, time, nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.join(HERE, "model.ipynb")

def cells_to_run(nb):
    head = lambda c, h: c.cell_type == "markdown" and c.source.startswith(h)
    i2 = next(i for i, c in enumerate(nb.cells) if head(c, "## 2."))
    i3 = next(i for i, c in enumerate(nb.cells) if head(c, "## 3."))
    i11 = next(i for i, c in enumerate(nb.cells) if head(c, "## 11."))
    i13 = next(i for i, c in enumerate(nb.cells) if head(c, "## 13."))
    i7 = next(i for i, c in enumerate(nb.cells) if head(c, "## 7."))
    i8 = next(i for i, c in enumerate(nb.cells) if head(c, "## 8."))
    i81 = next(i for i, c in enumerate(nb.cells) if head(c, "### 8.1"))
    code = lambda a, b: [i for i in range(a, b) if nb.cells[i].cell_type == "code"]
    setup = [i for i in code(0, i2) if "import matplotlib" not in nb.cells[i].source[:200]]     # helpers and data, not the plotting helpers
    # section 7's first cell defines the time-of-day / regime labels that the classification cell needs
    return setup + code(i2, i3) + code(i7, i8)[:1] + code(i8, i81) + code(i11, i13)

if __name__ == "__main__":
    import sys
    nb = nbformat.read(NB, as_version=4); todo = [int(a) for a in sys.argv[1:]] or cells_to_run(nb); t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": HERE}})
    client.reset_execution_trackers()
    with client.setup_kernel():
        for i in todo:
            client.execute_cell(nb.cells[i], i); nbformat.write(nb, NB)
            print(f"cell {i} done {time.time() - t0:.0f}s", flush=True)
