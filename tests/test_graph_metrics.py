import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import graph_metrics as gm


class GraphTests(unittest.TestCase):
    def test_three_node_chain(self):
        w = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        result = gm.measure(w, "chain", 42, 3, True)
        self.assertAlmostEqual(result["efficiency"], 5 / 12)
        self.assertEqual(result["components"], 1)
        self.assertAlmostEqual(result["mean_pairwise_ari"], 1)
        self.assertEqual(result["best_seed"], 42)
        self.assertAlmostEqual(gm.measure(7 * w, "scaled", 42, 3, True)["efficiency"], 5 / 12)

    def test_missing_paths_contribute_zero(self):
        w = np.zeros((3, 3)); w[0, 1] = w[1, 0] = 1
        self.assertAlmostEqual(gm.efficiency(w), 1 / 3)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            gm.measure(w, "isolated", 42, 2, True)
        self.assertEqual(gm.measure(w, "thresholded", 42, 2, False)["isolated_nodes"], 1)

    def test_ties_in_density_mask(self):
        w = np.ones((5, 5)) - np.eye(5)
        reduced = gm.threshold(w, .2)
        self.assertEqual(list(zip(*np.triu(reduced, 1).nonzero())), [(0, 1), (0, 2)])

    def test_two_partitions(self):
        i, j = np.triu_indices(4, 1)
        a, b = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
        avg, ari, lowest = gm.compare_starts([a[i] == a[j], b[i] == b[j]], 0)
        self.assertAlmostEqual(avg, 2 / 3)
        self.assertAlmostEqual(ari, -0.5)
        self.assertAlmostEqual(lowest, -0.5)

    def test_matrix_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.tsv"
            for w in ([[0, 1], [0, 0]], [[1, 1], [1, 0]], [[0, -1], [-1, 0]],
                      [[0, np.nan], [np.nan, 0]], [[0, 0], [0, 0]]):
                with self.subTest(w=w):
                    np.savetxt(p, w, delimiter="\t")
                    with self.assertRaises(ValueError):
                        gm.read_weights(p, 2)

    def test_folder_and_csv_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "report.tsv"
            inputs = root / "inputs"
            inputs.mkdir()
            w = np.ones((4, 4)) - np.eye(4)
            matrix = inputs / "example.csv"
            np.savetxt(matrix, w, delimiter=",")
            common = [sys.executable, gm.__file__]
            for source in (inputs, matrix):
                subprocess.run([*common, str(source), "--pattern", "*.csv", "--output", str(dest),
                                "--nodes", "4", "--starts", "3", "--fixed-density", "--fixed-starts", "2"],
                               check=True)
                with dest.open() as f:
                    rows = list(csv.DictReader(f, delimiter="\t"))
                self.assertEqual(len(rows), 5)
                self.assertEqual(rows[0]["matrix"], "example.csv")
                self.assertAlmostEqual(float(rows[0]["efficiency"]), 1 / 6)


if __name__ == "__main__":
    unittest.main()
