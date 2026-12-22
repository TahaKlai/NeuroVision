# Reproducing the CIFAR-10 study

## Environment

Use 64-bit Python 3.13. On the reference laptop the NVIDIA driver is 621.24 and the GPU is an RTX 3050 Ti Laptop with 4 GiB of dedicated memory. CUDA wheels include runtime libraries. No system toolkit installation is part of this procedure.

From a fresh clone on Windows, use PowerShell.

```powershell
$free = (Get-PSDrive -Name (Get-Location).Drive.Name).Free
"Free space in GB: $($free/1e9). Allow about 7 GB during setup and training."
if ($free -lt 7000000000) { throw "Insufficient space for the temporary GPU install" }
python -m venv .venv-gpu
$py = ".\.venv-gpu\Scripts\python.exe"
& $py -m pip install --no-cache-dir -r requirements-gpu.txt
& $py -m pip check
& $py train.py
& $py gpu_check.py
& $py -m unittest -v
& $py benchmark.py
```

If you already have a local digits.pt, skip train.py to preserve that checkpoint. For CPU-only RGB use a separate environment with requirements-vision.txt and skip gpu_check.py. The original requirements.txt remains sufficient for digits.

## Data and protocol

The [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton contains 32 × 32 color images in ten classes. Torchvision verifies and extracts the official archive under runs/temp/data/, reusing data/ if the original archive or dataset is present. Initial model construction downloads the ImageNet weights to the PyTorch hub cache. Subsequent app launches load local state dictionaries.

```powershell
& $py -m neurovision.experiment runs/pilot --pilot --epochs 2
```

The pilot uses a stratified subset of 2,048 training and 512 validation images. It skips test evaluation and cannot be served as a finished experiment. Measure steady-state time using the second epoch before scaling up. Each run needs a new directory to protect prior checkpoints.

```powershell
& $py -m neurovision.experiment runs/cifar --epochs 8
& $py compare.py
& $py app.py
```

The main experiment uses 45,000 training images and 5,000 validation images from the official training split. All three runs use the same stratified indices. Seed 42 initializes Python, NumPy and PyTorch. Exact CUDA results can vary across runs, drivers and library versions. The official 10,000 test images are evaluated after checkpoint selection for each architecture. The validation metric is mean cross-entropy. Test data do not affect gradients, the scheduler or checkpoint selection.

| Model | Starting weights | Trainable layers | Input |
|---|---|---|---|
| Custom CNN | Random | All three convolution layers and linear head | 32 × 32, scaled to [-1,1] |
| ResNet18 | ImageNet-1K V1 | layer4 and replacement linear head | 96 × 96, ImageNet normalization |
| MobileNetV3 Small | ImageNet-1K V1 | Final three feature blocks and classifier with replacement output | 96 × 96, ImageNet normalization |

All three receive the same augmentation policy during training. Reflect-pad four pixels, sample a 32 × 32 crop and flip horizontally with probability 0.5. Transfer models use bilinear upsampling. This retains the original information content and gives a 3 × 3 final feature map. The scratch model uses an 8 × 8 map before its last pooling layer.

Use AdamW, weight decay 0.01, cosine decay and cross-entropy. Initial learning rates are 0.001 for the custom CNN and transfer heads, 0.0002 for unfrozen backbone layers. Frozen blocks stay in evaluation mode to preserve batch normalization statistics. CUDA training uses automatic mixed precision and gradient scaling. Validation and inference use float32. At three consecutive epochs without lower validation loss, stop and restore the best checkpoint. Default batch size is 128. On CUDA memory exhaustion restart the affected fit at a smaller batch size and ultimately on CPU. Use --cpu to force CPU training.

## Compact CPU deployment

While the training environment is still present, run the following from the repository root.

```powershell
& $py -B -m neurovision.portable
.\.venv\Scripts\python.exe -B -m unittest -v
.\serve-cpu.ps1
```

Use the original CPU .venv with requirements.txt. For a fresh environment use pip install --no-cache-dir --no-compile -r requirements.txt. The export creates separate evaluation graphs for the transfer models' feature and classifier layers. Parameter placeholders point back to the best checkpoints at load time. The graphs accept a single image, matching the upload endpoint. Re-export after changing the checkpoints. Keep the original weights and reports for training and benchmarking.

Check both labs on port 5052 with a real image before removing any temporary environment, pilot checkpoints or dataset. Preserve runs/cifar/cpu and all final weights. A fresh GPU training setup temporarily needs about 7 GB including installation staging. The final CPU project uses about 0.87 GB with bytecode caching disabled. Leave shared caches and drivers alone.

## Outputs and interpretation

Each model writes a local .pt checkpoint and matching JSON report with epoch history, best epoch, timing, parameter counts, memory, test scores and a confusion matrix. Reported training time includes validation and checkpoint writes, excluding weight downloads, initial model construction and final test evaluation. Peak training memory is the maximum allocated by PyTorch across setup, training and validation. Reserved memory includes the allocator cache. Neither measurement is total graphics card usage.

Open [the image lab](http://127.0.0.1:5050/images) to compare scores and inspect learning curves. Each upload is converted to RGB after EXIF orientation correction and resized to a square, which can distort aspect ratios. An unknown object still receives one of ten labels. Confidence is uncalibrated. A CAM uses the gradient of the winning logit and highlights positive evidence. An all-zero map means no positive signal at that layer.

For the standalone benchmarks, use the same environment and stop competing GPU workloads. compare.py measures final RGB checkpoints. benchmark.py measures the digit model. Each measures wall time using perf_counter_ns on resident inputs, with 20 warm-ups and 200 timed passes per device and batch size. CUDA is synchronized before the first measurement and at each forward completion. Median batch latency and aggregate images per second answer different questions. API timings use one warm-up and one forward for responsiveness. Timings exclude I/O, preprocessing, host-to-device copies and explanations.

This study compares end-to-end modeling choices. Input resolution, pretraining and the number of updated layers differ. One seed cannot quantify run-to-run uncertainty. Inspect precision, recall and macro F1 alongside accuracy, and repeat on more seeds before generalizing.
