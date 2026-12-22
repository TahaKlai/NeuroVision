import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from app import app
from neurovision import photos
from neurovision.experiment import fit
from neurovision.vision import NAMES, build, explain_image, transform, tune


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        active = patch.object(photos, "RUN", self.root)
        active.start()
        self.addCleanup(active.stop)
        self.addCleanup(photos.load.cache_clear)

    def upload(self, model="custom", payload=None):
        if payload is None:
            buf = io.BytesIO()
            Image.new("RGB", (120, 80), "blue").save(buf, format="JPEG")
            payload = buf.getvalue()
        return self.client.post("/api/classify", data={
            "model": model, "image": (io.BytesIO(payload), "photo.jpg")})

    def test_bad_uploads(self):
        with self.client.get('/images') as response:
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/api/models").json["reports"], {})
        self.assertEqual(self.upload().status_code, 503)
        self.assertEqual(self.upload("../digits").status_code, 400)
        self.assertEqual(self.upload(payload=b"example").status_code, 400)
        response = self.client.post("/api/classify", data=bytes(6*1024*1024+1),
                                    content_type="multipart/form-data; boundary=test")
        self.assertEqual(response.status_code, 413)

    def test_gradcam_response(self):
        torch.save(build("custom").state_dict(), self.root / "custom.pt")
        (self.root / "custom.json").write_text(json.dumps(dict(name="custom", pilot=False)))
        result = self.upload().json["results"][0]
        self.assertEqual(result["name"], "custom")
        self.assertGreater(result["latency_ms"], 0)
        self.assertEqual(len(result["top"]), 5)
        self.assertEqual(len(result["heat"]), 8)
        self.assertTrue(all(0 <= v <= 1 for row in result["heat"] for v in row))

    def test_fallback(self):
        (self.root / "custom.pt").touch()
        (self.root / "custom.json").write_text(json.dumps(dict(name="custom", pilot=False)))
        with patch("torch.cuda.is_available", return_value=True), patch.object(
            photos, "classify", side_effect=[torch.cuda.OutOfMemoryError(), {"device": "cpu"}]
        ) as predict:
            self.assertEqual(self.upload().json["results"][0]["device"], "cpu")
            self.assertEqual(predict.call_args.args[-1], "cpu")

    def test_pilot_does_not_use_test_data(self):
        images = torch.randint(256, (32, 32, 32, 3), dtype=torch.uint8)
        labels = torch.arange(32) % 10
        report = fit("custom", (images, labels, list(range(24)), list(range(24, 32))),
                     self.root, "cpu", 8, 2, True)
        self.assertNotIn("scores", report)
        self.assertLess(report["history"][1]["lr"][0], report["history"][0]["lr"][0])
        self.assertTrue((self.root / "custom.pt").exists())
        self.assertEqual(self.upload().status_code, 503)

    @unittest.skipUnless(find_spec("torchvision"), "Requires the vision environment")
    def test_transfer_layers_and_explanations(self):
        for name in NAMES[1:]:
            model = build(name)
            tune(model, name)
            self.assertFalse(next(model.parameters()).requires_grad)
            x = transform(torch.ones(2, 32, 32, 3, dtype=torch.uint8), name, True)
            self.assertEqual(x.shape, (2, 3, 96, 96))
            model(x).sum().backward()
            self.assertIsNotNone(list(model.parameters())[-1].grad)
            top, heat = explain_image(model.eval(), name, x[:1])
            self.assertEqual(len(top), 5)
            self.assertEqual(len(heat), 3)
