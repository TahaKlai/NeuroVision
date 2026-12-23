# NeuroVision handoff

## Current release

The digit laboratory and CIFAR-10 comparison are operational. The CPU environment remains at .venv with PyTorch 2.16.0+cpu. Training used a temporary .venv-gpu with Python 3.13.7, PyTorch 2.14.1+cu132 and torchvision 0.29.1+cu132. After CPU verification the GPU environment, CIFAR-10 files and pilot weights were removed. The NVIDIA driver remains 621.24.

To resume with existing local checkpoints, run the following in PowerShell from the project root. Use a free port if 5052 is already occupied.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m unittest -v
.\serve-cpu.ps1
```

Open [Images](http://127.0.0.1:5052/images) or [Digits](http://127.0.0.1:5052/). Select Compare all three, upload a photo and adjust the overlay. Review the loss curves and open the confusion matrices. For new machines see [EXPERIMENTS.md](EXPERIMENTS.md). Keep data/, runs/, digits.pt, .venv and .venv-gpu out of Git.

## Storage and CPU serving

Keep digits.pt, runs/cifar/*.pt, runs/cifar/cpu and all JSON reports together. The four .pt2 files are weightless inference graphs with an explicit boundary for Grad-CAM. Their combined size is about 2.58 MB. The loader checks the original checkpoint digest before using each graph. No torchvision or dataset is required by the exported CPU application. Launch with -B to avoid recreating bytecode caches.

The CPU-only runtime reproduced the 353/360 digit result. All three RGB models matched the native reference on 64 CIFAR-10 images each, with maximum absolute logit error below 0.000023. Eight Grad-CAM maps per model matched within 0.000003. The original benchmark reports describe the training environment.

## Phase 1

Original tests passed. Fresh CPU training reproduced every digit parameter and the confusion matrix. CNN 353/360 and logistic regression 344/360. Training, evaluation, inference and runtime responsibilities are separated.

## Phase 2

RTX 3050 Ti Laptop, 4 GiB, compute capability 8.6. CUDA forward and backward passed against CPU reference values. Synchronized benchmarks cover single images and batches of 32. CUDA gave higher batch throughput across all four networks. CPU gave lower single-image latency on digits and MobileNetV3 Small. The training runner halves the batch on CUDA memory exhaustion and eventually retries on CPU. GPU fallback was tested by simulation. The real runs fit in memory at batch 128.

**Interview practice**

1. **Why synchronize?** GPU kernels run asynchronously. Waiting for completion includes device work in wall time.
2. **Why scale gradients?** Small FP16 gradients can underflow. Scaling the loss before backpropagation and unscaling before the optimizer step preserves more of that signal.
3. **Why can CPU inference win?** Kernel dispatch and synchronization can dominate small workloads. Batching amortizes that overhead across images.

## Phase 3

Pilot runs used 2,048 training and 512 validation images for two epochs. Estimated combined training time was 173 seconds. Full fits took 167.4 seconds combined, excluding setup and final test evaluation. Training used 45,000 examples, validation used 5,000 and testing used 10,000. Best epochs were 8, 7 and 8 for custom CNN, ResNet18 and MobileNetV3 Small. Test accuracy was 73.78%, 92.33% and 87.67% respectively. See [aggregate reports](reports/) for loss histories, confusion matrices, memory, timings and per-class metrics.

All 16 tests passed with the vision environment. The original CPU environment skips one torchvision-specific test. Chrome checks covered digits, a real upload, comparison, single-model selection, invalid files, curves, matrices and narrow layouts. To repeat interactive checks, install playwright-core as described in README and run node photo-smoke.cjs with a local photo path and LAB_URL pointing at the running server.

**Interview practice**

1. **Why freeze layers?** Early pretrained filters can transfer to new images. Freezing reduces gradient storage, and evaluation mode protects the frozen batch normalization statistics.
2. **Why restore ResNet18 epoch 7?** Validation loss was lower than epoch 8 even though training loss continued falling. The test set had no role in that decision.
3. **Why does macro recall equal accuracy here?** Each test class has exactly 1,000 images, so equal class weighting and example weighting give the same result.

## Phase 4

YOLOX-Nano runs in the original CPU environment with ONNX Runtime 1.32.0. Use /detect on port 5052. Recover the optional detector with python -B -m neurovision.detection after installing requirements-detection.txt. See [the protocol](DETECTION.md) for browser tests, performance and limitations. The CUDA environment remains removed.

Chrome checks used a simulated webcam, an aircraft photo and a WebM clip made from that photo. The clip kept one ID for 36 analyzed frames. The laptop camera was never opened. Hardware camera performance and tracking in crowded scenes remain unverified.

**Interview practice**

1. **Why suppress overlapping boxes?** Nearby grid cells can predict the same object. Class-wise non-maximum suppression keeps the stronger prediction while allowing overlapping objects of different categories.
2. **Why can track counts exceed object counts?** Occlusions or abrupt motion can break overlap matching. An object can acquire a new ID when it returns.
3. **Why is processed FPS lower than inverse model latency?** Capture, encoding, transfer, resizing, postprocessing and drawing take additional time.

## Next milestone

Phase 5 will examine calibration, confidence distributions and explanation sensitivity across the classification models.
