# Local detection protocol

## Model and storage

The detector is the 3,659,407-byte [YOLOX-Nano ONNX asset](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx) from the upstream 0.1.1rc0 release. The [YOLOX project](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) uses Apache 2.0 and [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) uses MIT. We fetch the upstream asset separately and distribute no weights. The project license does not establish rights to individual [COCO](https://cocodataset.org/) training images. Review upstream terms before redistribution.

The verified SHA-256 is `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`. The setup module checks available space, downloads once into a temporary directory and verifies the file before moving it to runs/detection/yolox_nano.onnx. The server verifies it again on first load. No download occurs on requests. A mismatch stops initialization. Inspect and move the suspect file aside before rerunning setup.

## Processing and privacy

```mermaid
flowchart LR
  A[User-selected source] --> B[Browser frame]
  B --> C[Local JPEG request]
  C --> D[Letterbox and convert to BGR]
  D --> E[YOLOX-Nano on CPU]
  E --> F[Decode and suppress duplicates]
  F --> G[Browser tracker]
  G --> H[Overlay and class counts]
  G --> I[Aggregate CSV or JSON]
```

Serve the application on 127.0.0.1. The browser reads JPEG, PNG, WebP and locally decodable video files. It requests webcam video only on explicit Start in webcam mode and never requests audio. Pause disables camera tracks while retaining the stream for resume. Stop or leaving the page releases it. The last video frame remains visible at the end of playback until Stop or a source change.

The browser sends one downscaled frame at a time, up to 1120 pixels on its long side. It samples video at playback speed and may skip frames under load. POST /api/detect/ready initializes the CPU session before playback. POST /api/detect?threshold=0.35 accepts a raw JPEG body up to 2 MiB and 1920 pixels per side. The response includes inference_ms and objects with label, score and normalized left, top, right, bottom coordinates. No video, frame history or tracking identifiers are persisted by the server.

The pinned graph takes unscaled float32 BGR pixels, padded on the right and bottom with 114 to 416 × 416. Decode strides 8, 16 and 32. Multiply objectness by the strongest class probability. Apply the chosen threshold from 10% to 95% and suppress lower scoring boxes of the same class when intersection over union exceeds 0.45. At most 100 boxes are returned. Scores are uncalibrated. A low threshold can give an object two different labels.

## Tracking and statistics

Per-tab tracks match only the same category. Greedy one-to-one matching uses the larger overlap with the previous box or a constant-velocity estimate. Minimum IoU is 0.25. A track survives five missed analyzed frames. Current counts include only visible detections. Peak counts, cumulative IDs and observations are distinct statistics. An observation is one detection in one processed frame. A new source or Start resets totals. Pause keeps them. Export before restarting. JSON includes threshold changes and inference timing. CSV summarizes each category. Neither contains images or source filenames.

This tracker does not recognize individuals. Motion, occlusion, crossing objects and changes to the threshold can cause lost tracks and ID swaps. The pretrained model supports 80 categories. No detection accuracy or tracking benchmark on an annotated dataset has been performed here.

## Reproduce the checks

Use the [setup instructions](README.md#run-object-detection-from-a-fresh-clone). With the server running, install the optional browser test dependency using Node 22 and Chrome. Use a local copy of the [aircraft photograph](https://commons.wikimedia.org/wiki/File:F-16_June_2008.jpg) for the recorded example.

```powershell
$env:LAB_URL = "http://127.0.0.1:5052"
npm install --no-save --ignore-scripts playwright-core@1.66.1
node detect-smoke.cjs .\plane.jpg
.\.venv\Scripts\python.exe -B benchmark_detection.py .\plane.jpg
```

The browser check uses Chrome's simulated video device, verifies start, pause, resume and release, and tests synthetic box sequences for reassociation and expiry. With a photo it checks detections, both exports, threshold changes, video playback and mobile overflow. It builds a three-second WebM test clip in memory from that still. Add --capture to refresh the two screenshots.

The [recorded run](reports/detection.json) used Windows, Ryzen 5 5600H, Python 3.13.7 and ONNX Runtime 1.32.0 with three intra-op threads and one inter-op thread. The benchmark prepares a quality-89 JPEG once, verifies a sample response, warms up ten times and sends 100 sequential requests. Median inference time covers session.run only. Requests per second includes local HTTP and response parsing. The dashboard instead computes processed FPS from up to 20 recent intervals between results. Its readings depend on source timing, machine load and browser behavior.
