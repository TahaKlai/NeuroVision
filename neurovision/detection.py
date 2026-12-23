"""COCO detection with the pinned YOLOX-Nano ONNX release."""
import hashlib
import io
import shutil
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from flask import Blueprint, current_app, request
from PIL import Image

MODEL = Path(__file__).resolve().parents[1] / "runs/detection/yolox_nano.onnx"
URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
SHA = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
SIZE = 416
LABELS = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,"
    "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,"
    "baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,"
    "bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,"
    "oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"
).split(",")
detection = Blueprint("detection", __name__)
lock = threading.Lock()
UNAVAILABLE = "Detector unavailable. Install requirements-detection.txt and run python -m neurovision.detection."


def verify(path: Path) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected YOLOX model checksum")


def download() -> None:
    if MODEL.exists():
        verify(MODEL)
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(MODEL.parent).free
    print(f"{free/1e9:.2f} GB free. Model download 3.66 MB.")
    if free < 8_000_000:
        raise OSError("Insufficient disk space")
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as temp:
        staged = Path(temp) / MODEL.name
        with urlopen(URL, timeout=60) as response:
            staged.write_bytes(response.read(3_659_408))
        verify(staged)
        staged.replace(MODEL)


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort

    verify(MODEL)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def prepare(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    ratio = SIZE / max(img.size)
    w, h = (max(1, int(n * ratio)) for n in img.size)
    padded = np.full((SIZE, SIZE, 3), 114, dtype=np.float32)
    padded[:h, :w] = img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    # This ONNX asset expects unscaled BGR, unlike older normalized demos.
    return np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None]), np.array([w, h])


def grids() -> np.ndarray:
    levels = []
    for stride in (8, 16, 32):
        n = SIZE // stride
        y, x = np.mgrid[:n, :n]
        levels.append(np.stack([x, y, np.full_like(x, stride)], axis=-1).reshape(-1, 3))
    return np.concatenate(levels).astype(np.float32)


GRID = grids()


def decode(raw: np.ndarray, extent: np.ndarray, threshold: float) -> list[dict]:
    labels = raw[:, 5:].argmax(1)
    scores = raw[:, 4] * raw[np.arange(len(raw)), labels + 5]
    ids = np.flatnonzero(scores >= threshold)
    ids = ids[np.argsort(-scores[ids])]
    grid = GRID[ids]
    center = (raw[ids, :2] + grid[:, :2]) * grid[:, 2:]
    half = np.exp(raw[ids, 2:4]) * grid[:, 2:] / 2
    lo = np.clip((center - half) / extent, 0, 1)
    hi = np.clip((center + half) / extent, 0, 1)
    area = (hi - lo).prod(1)
    pending = np.flatnonzero(area > 0)
    result = []
    while pending.size and len(result) < 100:
        i, rest = pending[0], pending[1:]
        cls = labels[ids[i]]
        result.append(dict(label=LABELS[cls], score=float(scores[ids[i]]),
                           box=[*lo[i].tolist(), *hi[i].tolist()]))
        overlap = np.minimum(hi[i], hi[rest]) - np.maximum(lo[i], lo[rest])
        inter = np.maximum(overlap, 0).prod(1)
        iou = inter / (area[i] + area[rest] - inter)
        pending = rest[(labels[ids[rest]] != cls) | (iou <= 0.45)]
    return result


@detection.get("/detect")
def page():
    return current_app.send_static_file("detect.html")


@detection.post("/api/detect/ready")
def ready():
    # Initialize before video playback so cold startup cannot consume short clips.
    with lock:
        try:
            session()
        except (ImportError, OSError, ValueError):
            return {"error": UNAVAILABLE}, 503
    return {"ready": True}


@detection.post("/api/detect")
def detect():
    request.max_content_length = 2 * 1024 * 1024
    if request.mimetype != "image/jpeg":
        return {"error": "Expected a JPEG frame."}, 415
    try:
        threshold = float(request.args.get("threshold", "0.35"))
        if not 0.1 <= threshold <= 0.95:
            raise ValueError
        with Image.open(io.BytesIO(request.get_data(cache=False)), formats=["JPEG"]) as img:
            if max(img.size) > 1920:
                raise ValueError
            tensor, extent = prepare(img)
    except (ValueError, OSError, Image.DecompressionBombError):
        return {"error": "Invalid frame or threshold."}, 400
    with lock:
        try:
            engine = session()
        except (ImportError, OSError, ValueError):
            return {"error": UNAVAILABLE}, 503
        inputs = {engine.get_inputs()[0].name: tensor}
        start = time.perf_counter()
        raw = engine.run(None, inputs)[0][0]
        ms = (time.perf_counter() - start) * 1000
    return {"objects": decode(raw, extent, threshold), "inference_ms": ms}, 200, {"Cache-Control": "no-store"}


if __name__ == "__main__":
    download()
    print("Verified YOLOX-Nano", session().get_providers())
