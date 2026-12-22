"""Bounded local uploads and serialized model access for Grad-CAM hooks."""
import json
from functools import lru_cache
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from flask import Blueprint, current_app, request
from PIL import Image, ImageOps

from .rgb import CLASSES
from .portable import digest, restore
from .runtime import ROOT
from .vision import NAMES, build, explain_image, transform

photos = Blueprint("photos", __name__)
RUN = ROOT / "runs" / "cifar"
lock = Lock()


def ready(name: str) -> bool:
    path = RUN / f"{name}.json"
    if not (RUN / f"{name}.pt").is_file() or not path.is_file():
        return False
    try:
        report = json.loads(path.read_text())
        return report.get("pilot") is False and report.get("name") == name
    except (OSError, ValueError):
        return False


@photos.get("/images")
def page():
    return current_app.send_static_file("images.html")


@photos.get("/api/models")
def catalog():
    reports = {name: json.loads((RUN / f"{name}.json").read_text())
               for name in NAMES if ready(name)}
    return dict(classes=CLASSES, reports=reports)


@lru_cache(maxsize=6)
def load(name: str, device: str, modified: int) -> torch.nn.Module:
    folder = RUN / "cpu"
    stamp = folder / f"{name}.sha256"
    if device == "cpu" and stamp.is_file() and stamp.read_text() == digest(RUN / f"{name}.pt"):
        return restore(folder, name)
    model = build(name)
    model.load_state_dict(torch.load(RUN / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.eval().to(device)


def classify(name: str, image: torch.Tensor, device: str) -> dict:
    model = load(name, device, (RUN / f"{name}.pt").stat().st_mtime_ns)
    x = transform(image.to(device), name)
    with torch.inference_mode():
        model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        ms = (perf_counter()-start)*1000
    top, heat = explain_image(model, name, x)
    return dict(name=name, top=top, heat=heat, device=device, latency_ms=ms)


@photos.post("/api/classify")
def upload():
    name = request.form.get("model", "all")
    file = request.files.get("image")
    if name not in (*NAMES, "all") or not file:
        return {"error": "Select a model and an image."}, 400
    try:
        with Image.open(file.stream, formats=["JPEG", "PNG", "WEBP"]) as img:
            if img.width * img.height > 16_000_000 or getattr(img, "is_animated", False):
                return {"error": "Use a still image up to 16 megapixels."}, 400
            rgb = ImageOps.exif_transpose(img).convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            image = torch.from_numpy(np.array(rgb))[None]
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return {"error": "Choose a valid JPEG, PNG or WebP image."}, 400
    names = NAMES if name == "all" else [name]
    if not all(ready(n) for n in names):
        return {"error": "Train the selected checkpoints in runs/cifar first."}, 503
    results = []
    with lock:
        for n in names:
            try:
                results.append(classify(n, image, "cuda" if torch.cuda.is_available() else "cpu"))
            except torch.cuda.OutOfMemoryError:
                load.cache_clear()
                torch.cuda.empty_cache()
                results.append(classify(n, image, "cpu"))
            except ImportError:
                return {"error": "Start the image lab with the torchvision environment."}, 503
    return {"results": results}
