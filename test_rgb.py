import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from neurovision import rgb


class ColorTests(unittest.TestCase):
    def test_partition(self):
        labels = np.repeat(np.arange(10), 20)
        a, b = rgb.partition(labels)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(set(a) | set(b)), len(labels))
        np.testing.assert_array_equal(b, rgb.partition(labels)[1])
        np.testing.assert_array_equal(np.bincount(labels[b]), [2]*10)

    def test_transform(self):
        x = torch.zeros(10, 32, 32, 3, dtype=torch.uint8)
        x[:, :, 0] = 255
        original = rgb.prepare(x)
        self.assertEqual(original.shape, (10, 3, 32, 32))
        self.assertEqual(original.max(), 1)
        self.assertEqual(original.min(), -1)
        rgb.prepare(x, augment=True)
        torch.testing.assert_close(rgb.prepare(x), original)
        with self.assertRaises(ValueError):
            rgb.prepare(x.float())

    def test_pipeline_on_random_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(4)
            train, test = root / "train.npz", root / "test.npz"
            for path, n in [(train, 100), (test, 10)]:
                np.savez(path, images=rng.integers(256, size=(n, 32, 32, 3), dtype=np.uint8),
                         labels=np.arange(n) % 10)
            with self.assertRaises(ValueError):
                rgb.experiment(train, train, root / "bad")
            result = rgb.experiment(train, test, root / "run", epochs=2)
            self.assertEqual(sum(map(sum, result["matrix"])), 10)
            self.assertEqual(result["train"], 90)
            self.assertEqual(len(result["history"]), 2)
            model = rgb.classifier()
            model.load_state_dict(torch.load(root / "run/best.pt", weights_only=True))
            scores = rgb.top_five(model, rgb.arrays(test)[0][0])
            self.assertEqual(len(set(name for name, _ in scores)), 5)
            self.assertEqual(scores, sorted(scores, key=lambda pair: -pair[1]))
