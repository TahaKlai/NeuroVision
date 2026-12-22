# Architecture and audit

The original server read a checkpoint and unrelated metrics from the working directory at import. Training also ran on import, hardware text was fixed, and one module mixed dataset loading, network construction, thread settings and gradients. These choices made it easy to serve stale results or accidentally start training.

Flask stays because the workload is local, synchronous and small. The current canvas needs no build chain. Revisit streaming and component boundaries when video introduces concurrent sessions.

| Boundary | Responsibility |
|---|---|
| neurovision/data.py | Normalize the dataset, reproduce the split and validate drawing intensities |
| neurovision/network.py | Define the digit model and preserve checkpoint keys |
| neurovision/training.py | Fit on CPU and export weights and metrics through train.py |
| neurovision/runtime.py | Resolve paths from the package, load weights only, probe CUDA and fall back on startup memory exhaustion |
| neurovision/evaluation.py | Fit the linear reference and recompute reports and mistake indices from the active CNN |
| neurovision/inference.py | Differentiate the winning logit with respect to the last convolutional activations |
| app.py and static/ | HTTP transport, canvas sampling and rendering |
| model.py | Preserve original Python imports |

The server still initializes once per process and refits a small linear model on startup. For larger datasets, move evaluation offline and bind each report to the checkpoint digest and split manifest. Use only trusted local weights.

## Local HTTP contracts

- GET /system returns PyTorch version, CUDA build, device, GPU name and VRAM bytes. Null GPU fields mean PyTorch cannot access the hardware.
- GET /metrics returns train and test counts, correct count, baseline fraction, a true-row confusion matrix and per-class reports.
- GET /sample/0 returns pixels, label and test index. Append ?errors to cycle through mistakes. Empty selections return 404.
- POST /predict accepts JSON with a pixels field containing eight rows of eight numbers in [0,1], with some ink. Returns ten scores and an 8 × 8 heat map. Invalid data returns 400, oversized requests above 16 KiB return 413, unsupported media returns 415 and CUDA memory exhaustion during prediction returns 503.

## RGB experiment

```mermaid
flowchart TD
  A[Official training split] --> B[Stratified split]
  B --> C[90% training with flips]
  B --> D[10% validation without flips]
  C --> E[AdamW updates]
  E --> F[Validation loss]
  D --> F
  F --> G[Best checkpoint]
  G --> H[Final evaluation]
  I[Separate test file] --> H
  H --> J[JSON report]
```

The checkpoint changes only when validation loss improves. Three consecutive misses stop training. Repeated design choices based on test scores would leak test information into model selection. Keep the final test run separate from development decisions.

## Photo inference and model lifecycle

The original offline NPZ runner remains available in neurovision/rgb.py. The comparative study in neurovision/experiment.py uses torchvision's verified CIFAR-10 splits. The shared model factory and transforms live in neurovision/vision.py. The Flask blueprint in neurovision/photos.py loads only finalized checkpoints under runs/cifar, using CPU deserialization and weights-only loading. No downloads occur on web requests.

```mermaid
flowchart LR
  A[Local photo] --> B[Validate file and orientation]
  B --> C[RGB 32 by 32]
  C --> D[Custom CNN]
  C --> E[Resize to 96 and normalize]
  E --> F[ResNet18]
  E --> G[MobileNetV3 Small]
  D --> H[Top five and Grad-CAM]
  F --> H
  G --> H
  H --> I[Browser comparison]
  J[Local JSON reports] --> K[Learning curves and confusion matrices]
```

- GET /images serves the image laboratory.
- GET /api/models returns the class order and reports for locally installed final checkpoints. A missing training run yields an empty reports object.
- POST /api/classify accepts a multipart image and a model field containing custom, resnet18, mobilenet_v3_small or all. The request limit is 6 MiB including form overhead. JPEG, PNG and WebP stills up to 16 million pixels are supported. Invalid data returns 400, oversize requests return 413 and missing models return 503.
- Each result includes name, device, latency_ms, five label and score pairs in top, and a normalized heat array. Hooks are removed after the forward pass. A lock serializes requests to protect shared hooks. Out-of-memory errors trigger a CPU retry. The application stores no user image files.

See [the experiment protocol](EXPERIMENTS.md) for training and benchmark details.
