"""Verify the copied blocks, including comments and whitespace, against the notebook."""

import json
import unittest
from pathlib import Path
from textwrap import dedent


class FrameworkParityTest(unittest.TestCase):
    @unittest.skip(
        "qcqr/framework.py matches the pre-update Drive snapshot of 'Analysis /model.ipynb' used to "
        "generate model_quantile/results/. The group repo's 'Analysis /model.ipynb' later added "
        "group_scale / MIN_STAT_DAYS / per-asset static-normalization parameters, so a verbatim "
        "comparison against the current notebook no longer holds."
    )
    def test_notebook_blocks(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root.parents[1] / "Analysis " / "model.ipynb").read_text())["cells"]  # <repo>/Analysis /model.ipynb
        source = (root / "qcqr/framework.py").read_text()
        cell1 = "".join(cells[1]["source"])
        cell4 = "".join(cells[4]["source"])

        expected_core = cell1[:cell1.index("\ndef score(")].strip()
        actual_core = source[source.index("\n") + 1:source.index("# Source:", 1)].strip()
        root_line = next(line for line in cell1.splitlines() if line.startswith("ROOT = "))
        actual_core = actual_core.replace(
            'ROOT = os.environ.get("FEATURES_DIR", "data/features_ffill")', root_line,
        )
        # Both path spellings name the same input directory. The notebook ROOT
        # is its parent while the configured ROOT is the directory itself.
        for filename in ("feature_list.csv", "features.parquet", "features_norm.parquet"):
            actual_core = actual_core.replace(f'{{ROOT}}/{filename}', f'{{ROOT}}/features_ffill/{filename}')
        self.assertEqual(expected_core, actual_core)

        start, end = "def level_offset(", "\ndef group_metrics("
        expected_labels = cell1[cell1.index(start):cell1.index(end)].strip()
        actual_labels = source[source.index(start):source.index("\ndef build_pipes(")].strip()
        self.assertEqual(expected_labels, actual_labels)

        expected_pipes = cell4[cell4.index("A = meta.asset"):cell4.index('print("中途上市')].strip()
        start = "    A = meta.asset"
        actual_pipes = dedent(source[source.index(start):source.index("    return PIPES, PIPE_ROWS")]).strip()
        self.assertEqual(expected_pipes, actual_pipes)


if __name__ == "__main__":
    unittest.main()
