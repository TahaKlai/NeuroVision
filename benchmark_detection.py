"""Measure the running local detector on a repeated JPEG without saving frames."""
import argparse
import io
import json
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


def benchmark(path: Path, port: int) -> dict:
    buf = io.BytesIO()
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1120, 1120))
        image.save(buf, format="JPEG", quality=89)
    request = Request(f"http://127.0.0.1:{port}/api/detect?threshold=0.35",
                      data=buf.getvalue(), headers={"Content-Type": "image/jpeg"})

    def run() -> dict:
        with urlopen(request, timeout=90) as response:
            return json.load(response)

    sample = run()
    for _ in range(10):
        run()
    start = time.perf_counter()
    times = [run()["inference_ms"] for _ in range(100)]
    elapsed = time.perf_counter() - start
    return dict(image_size=image.size, warmups=10, iterations=100, objects=sample["objects"],
                median_inference_ms=statistics.median(times), requests_per_second=100/elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--port", type=int, default=5052)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.image, args.port), indent=2))
