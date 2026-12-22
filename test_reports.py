"""Check published aggregates without needing local model checkpoints."""
import json
import unittest
from pathlib import Path

import numpy as np

from neurovision.vision import NAMES

REPORTS = Path(__file__).parent / "reports"


class PublishedReports(unittest.TestCase):
    def test_recompute_scores(self):
        for name in NAMES:
            with self.subTest(name=name):
                report = json.loads((REPORTS / f"{name}.json").read_text())
                self.assertEqual(report["name"], name)
                self.assertFalse(report["pilot"])
                self.assertEqual((report["train"], report["validation"], report["test"]),
                                 (45000, 5000, 10000))
                best = min(report["history"], key=lambda e: e["validation_loss"])
                self.assertEqual(report["best_epoch"], best["epoch"])
                matrix = np.array(report["matrix"])
                self.assertEqual(matrix.shape, (10, 10))
                np.testing.assert_array_equal(matrix.sum(1), [1000]*10)
                scores = report["scores"]
                self.assertAlmostEqual(matrix.trace()/matrix.sum(), scores["accuracy"])
                precision = matrix.diagonal() / matrix.sum(0)
                recall = matrix.diagonal() / matrix.sum(1)
                macro = scores["macro avg"]
                self.assertAlmostEqual(precision.mean(), macro["precision"])
                self.assertAlmostEqual(recall.mean(), macro["recall"])
                f1 = 2*precision*recall/(precision+recall)
                self.assertAlmostEqual(f1.mean(), macro["f1-score"])

    def test_benchmark_coverage(self):
        report = json.loads((REPORTS / "benchmark.json").read_text())
        for name in NAMES:
            rows = report["results"][name]
            self.assertEqual({(r["device"].split(":")[0], r["batch"]) for r in rows},
                             {(d, b) for d in ("cpu", "cuda") for b in (1, 32)})
            for r in rows:
                self.assertGreater(r["median_ms"], 0)
                self.assertGreater(r["images_per_second"], 0)
                if r["device"].startswith("cuda"):
                    self.assertGreater(r["peak_bytes"], 0)
