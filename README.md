# NeuroVision

NeuroVision runs three local experiments. Detect and track objects in live video, compare three CIFAR-10 classifiers with Grad-CAM, or draw a digit and inspect a misclassification.

## Run object detection from a fresh clone

Use 64-bit Python 3.13 on Windows. From the repository root, skip environment creation if the original CPU environment already exists. Check free space first. Allow approximately 1.5 GB for fresh installation staging or 100 MB when adding detection to the existing CPU setup.

```powershell
Get-PSDrive C
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -B -m pip install --no-cache-dir --no-compile -r requirements.txt -r requirements-detection.txt
if (!(Test-Path digits.pt)) { & $py -B train.py }
& $py -B -m neurovision.detection
& $py -B -m unittest -v
& $py -B -m flask --app app run --host 127.0.0.1 --port 5052
```

Open [Object detection](http://127.0.0.1:5052/detect). Choose **Open file** for a photo or a browser-supported video. For live input choose **Webcam** and then **Start**. Pause suspends analysis. Stop releases the camera. Frames go only to the local server, and the application saves no recordings. CSV and JSON export session statistics without media or filenames.

The setup command retrieves the [YOLOX-Nano ONNX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0), verifies its SHA-256 digest and reuses the local copy. We use this pretrained COCO model directly. The server also loads the digit CNN at startup, which is why the initial setup trains it. For CIFAR-10 weights follow [the separate training and CPU export instructions](EXPERIMENTS.md). No dataset or model weights are stored in Git.

![YOLOX-Nano detecting an aircraft in the local browser](detection.png)

A [repeatable CPU benchmark](reports/detection.json) on the Ryzen 5 5600H measured 11.65 ms median ONNX inference and 27.7 sequential localhost requests per second. The test used one 1120 × 774 JPEG, ten warm-ups and 100 measured requests. These figures describe one run with no camera or rendering. [Detection protocol and limitations](DETECTION.md) cover tracking, thresholds, hardware, test inputs and exports.

<details>
<summary>Video playback and tracking dashboard</summary>

![Video controls and track ID on a test clip](detection-video.png)

The playback test encoded a still aircraft photograph into a short WebM clip. Both detection screenshots use the [public-domain USAF photograph by Master Sgt. Andy Dunaway](https://commons.wikimedia.org/wiki/File:F-16_June_2008.jpg). Live dashboard readings are individual samples.

</details>

## Image classification

![Local image comparison using a real photograph](classification.png)

The example uses a [public-domain U.S. Air Force photograph by Master Sgt. Andy Dunaway](https://commons.wikimedia.org/wiki/File:F-16_June_2008.jpg). The displayed scores come from the local checkpoints. One photograph cannot establish generalization.

## CIFAR-10 experiment

**How much classification accuracy does transfer learning buy, and what does it cost in memory and latency on a 4 GiB laptop GPU?**

We trained a three-layer CNN from scratch and fine-tuned ResNet18 and MobileNetV3 Small on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Krizhevsky, Nair and Hinton. The models share a stratified 45,000 / 5,000 training and validation split, seed 42 and an eight-epoch budget. The best validation loss selects each checkpoint before evaluation on the official 10,000-image test set.

| Model | Best epoch | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 8 | 73.78% | 73.70% | 73.78% | 73.59% |
| ResNet18 | 7 | 92.33% | 92.35% | 92.33% | 92.33% |
| MobileNetV3 Small | 8 | 87.67% | 87.74% | 87.67% | 87.68% |

| Model | Parameters | Trainable | Checkpoint MiB | Training s | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 113,738 | 113,738 | 0.44 | 17.2 | 214.1 |
| ResNet18 | 11,181,642 | 8,398,858 | 42.73 | 80.3 | 476.9 |
| MobileNetV3 Small | 1,528,106 | 1,245,738 | 5.96 | 69.9 | 259.1 |

Training used mixed precision on a GeForce RTX 3050 Ti Laptop GPU, batches of 128, random crops and flips, AdamW, cosine decay and early stopping with patience three. The transfer models use upsampled 96 × 96 inputs and frozen early layers. The custom model sees 32 × 32 inputs. Pretraining, resolution and trainable capacity all differ, so this comparison cannot isolate the effect of architecture alone. A single seed gives no estimate of between-run variance.

![Training and validation losses for the three models](learning.png)

### Inference measurements

Windows 11, Ryzen 5 5600H, two CPU threads, RTX 3050 Ti Laptop, driver 621.24, Python 3.13.7, PyTorch 2.14.1+cu132 and torchvision 0.29.1+cu132. Timings are median milliseconds per batch in FP32. Throughput is total images divided by total measured time. Peak GPU memory is PyTorch allocation during inference, including the loaded model and resident inputs.

| Model | Batch | CPU ms | CUDA ms | CPU images/s | CUDA images/s | CUDA MiB |
|---|---:|---:|---:|---:|---:|---:|
| Digit CNN | 1 | 0.155 | 0.462 | 5,346 | 2,068 | 8.4 |
| Digit CNN | 32 | 0.978 | 0.467 | 31,106 | 66,374 | 8.8 |
| Custom CNN | 1 | 0.681 | 0.533 | 1,446 | 1,806 | 9.3 |
| Custom CNN | 32 | 10.965 | 0.594 | 2,778 | 51,739 | 16.9 |
| ResNet18 | 1 | 11.984 | 3.520 | 79 | 277 | 64.1 |
| ResNet18 | 32 | 183.991 | 6.902 | 172 | 4,624 | 90.8 |
| MobileNetV3 Small | 1 | 4.810 | 7.024 | 199 | 141 | 17.8 |
| MobileNetV3 Small | 32 | 21.492 | 7.333 | 1,454 | 4,207 | 28.7 |

ResNet18 had the highest accuracy. MobileNetV3 Small needed only 5.96 MiB of checkpoint storage and had lower single-image latency on the CPU than on CUDA. At batch 32, CUDA delivered greater throughput for every model.

Each row uses 20 warm-up iterations and 200 measured forwards, with CUDA synchronization. Transfers, preprocessing, Flask and Grad-CAM are excluded. Interactive timings vary with system load. See the [raw aggregate reports](reports/) and [reproduction protocol](EXPERIMENTS.md).

## Run the image lab

Follow [the environment and training instructions](EXPERIMENTS.md). Datasets and checkpoints are excluded from Git. After training, start the server with the vision environment and open [Image classification](http://127.0.0.1:5050/images). For compact local deployment, [export the CPU graphs](EXPERIMENTS.md#compact-cpu-deployment) and run `.\serve-cpu.ps1` on port 5052. Use a JPEG, PNG or WebP photograph below 6 MiB and up to 16 megapixels.

Supported classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. Scores are uncalibrated. The model must choose one of those classes even for a completely unfamiliar subject. Each map has its own scale, and warm regions show positive evidence for the predicted class.

## Run the digit lab on Windows

Use Python 3.13 x64 and PowerShell from the repository root. Skip environment creation if the project environment already exists. The CPU dependency installation includes PyTorch.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --no-cache-dir --no-compile -r requirements.txt
& $py train.py
& $py -m unittest -v
& $py benchmark.py
& $py app.py
```

Open [localhost on port 5050](http://127.0.0.1:5050). Training writes local weights and a JSON report. Restart after retraining. The server binds to loopback and processes drawings in memory.

For the optional browser test, use Node 22 and Chrome. In a second terminal run `npm install --no-save --ignore-scripts playwright-core@1.66.1` followed by `node smoke.cjs`. Add `--capture` to refresh both screenshots.

## Digit experiment

The [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) comes from [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). We divide each 8 × 8 intensity by 16. A stratified split with seed 42 assigns 1,437 images to training and 360 to testing. Both classifiers use the same examples.

| Model | Correct | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 344/360 | 95.56% | 95.52% | 95.52% | 95.49% |
| Custom CNN | 353/360 | 98.06% | 98.07% | 98.04% | 98.04% |

A fresh CPU fit reproduced the saved CNN parameters and confusion matrix. The baseline fits 64 flattened inputs with a 1,000-iteration limit. The CNN uses three padded 3 × 3 convolutions (24, 32, 48 channels), ReLU, max pooling after layer two and a linear head. Training uses seed 42, AdamW at 0.002, cross-entropy, batches of 64 and 25 epochs. Macro scores give each digit equal weight.

The CNN got nine more images right overall. Of seven CNN mistakes, three were eights. Two became ones and one became a seven. This single image-level split cannot establish performance on unseen writers. Browser drawings also undergo cropping and resizing. Scores are uncalibrated, and upsampling the 4 × 4 map adds no spatial evidence.

<details>
<summary>Inspect a real mistake and the full confusion matrix</summary>

![Misclassification with the test confusion matrix expanded](mistake.png)

</details>


![Handwritten digit classification](preview.png)

## Architecture

```mermaid
flowchart LR
  D[Digits] --> S[Seeded split]
  S --> T[Train CNN]
  T --> W[Local checkpoint]
  W --> M[Model on CPU or CUDA]
  S --> E[Held-out evaluation]
  M --> E
  E --> A[Flask API]
  B[Browser canvas] --> A
  A --> P[Validate pixels]
  P --> M
  M --> G[Scores and Grad-CAM]
  G --> A
  A --> B
```

See [architecture and contracts](ARCHITECTURE.md), [development status](PROJECT_STATUS.md) and [roadmap](ROADMAP.md).


## One-minute demo

Drop a photograph into the image lab and compare the three rankings. Reduce heatmap opacity to inspect the original subject. Open the learning curves and confusion matrices, then explain the trade-off between latency and accuracy. Switch to digits and inspect a misclassified sample.
