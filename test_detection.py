import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import app
from neurovision import detection as d


class DetectionTests(unittest.TestCase):
    def test_input_contract(self):
        x, size = d.prepare(Image.new("RGB", (400, 200), (10, 20, 30)))
        self.assertEqual(x.shape, (1, 3, 416, 416))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(size, [416, 208])
        np.testing.assert_array_equal(x[0, :, 0, 0], [30, 20, 10])
        np.testing.assert_array_equal(x[0, :, 300, 0], [114]*3)
        self.assertEqual(len(d.LABELS), 80)

    def test_nms_and_confidence(self):
        x = np.zeros((3549, 85), dtype=np.float32)
        # Same box in three neighboring cells, two classes.
        for i in range(3):
            x[i, :5] = (3-i, 2, 0, 0, .8)
            x[i, 5+(i == 2)] = (.9, .7, .65)[i]
        rows = d.decode(x, np.array([416, 208]), .5)
        self.assertEqual([o["label"] for o in rows], ["person", "bicycle"])
        self.assertAlmostEqual(rows[0]["score"], .72, places=5)
        np.testing.assert_allclose(rows[0]["box"], [20/416, 12/208, 28/416, 20/208])
        self.assertFalse(d.decode(x, np.array([416, 208]), .75))

    def test_route_limits(self):
        client = app.test_client()
        self.assertEqual(client.post("/api/detect", data=b"").status_code, 415)
        for raw, status in [(b"bad", 400), (bytes(2097153), 413)]:
            result = client.post("/api/detect", data=raw, content_type="image/jpeg")
            self.assertEqual(result.status_code, status)
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, format="JPEG")
        for value in ("nan", "0.09", "1", "oops"):
            result = client.post("/api/detect?threshold="+value,
                                 data=buf.getvalue(), content_type="image/jpeg")
            self.assertEqual(result.status_code, 400)
        with patch.object(d, "session", side_effect=FileNotFoundError):
            result = client.post("/api/detect", data=buf.getvalue(), content_type="image/jpeg")
            self.assertEqual(result.status_code, 503)

    @unittest.skipUnless(d.MODEL.is_file(), "Install the optional detector")
    def test_onnx_cpu(self):
        engine = d.session()
        self.assertEqual(engine.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(engine.get_inputs()[0].shape, [1, 3, 416, 416])
        self.assertEqual(engine.get_outputs()[0].shape, [1, 3549, 85])
        buf = io.BytesIO()
        Image.new("RGB", (640, 480)).save(buf, format="JPEG")
        result = app.test_client().post("/api/detect", data=buf.getvalue(), content_type="image/jpeg")
        self.assertEqual(result.status_code, 200)
        self.assertGreater(result.json["inference_ms"], 0)
        self.assertEqual(result.headers["Cache-Control"], "no-store")
