# NeuroVision

**How much accuracy does a small convolutional network buy over a linear classifier, and what does inference cost on a laptop?**

NeuroVision is a local computer vision lab built with PyTorch, scikit-learn and Flask. Draw a digit, inspect all ten class scores, and adjust a Grad-CAM overlay. Choose **Show a mistake** to compare a known label with the model's decision. The separate RGB experiment runs from the command line.

![Digit lab showing an actual held-out prediction and activation map](preview.png)

## Run on Windows

Use Python 3.13 x64 and PowerShell from the repository root. Skip environment creation if the project environment already exists. The CPU dependency installation includes PyTorch.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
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

### Inference measurements

One run on Windows 11, Ryzen 5 5600H, two PyTorch threads, Python 3.13.7 and PyTorch 2.16.0+cpu, FP32. For each batch size, `benchmark.py` repeats the first test batch with 20 warm-ups and 200 timed forwards. Median latency covers a whole batch. Throughput divides total images by summed elapsed time. Inputs are already on device. Timings exclude transfers, Flask, preprocessing and Grad-CAM.

| CPU batch | Median latency | Images/s |
|---:|---:|---:|
| 1 | 0.135 ms | 6,652 |
| 32 | 0.892 ms | 34,949 |

Timing varies with load and power settings. GPU performance and baseline latency remain unmeasured.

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

## RGB classification foundation

The offline runner accepts separate training and test NPZ files following the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) class order defined in `neurovision/rgb.py`. Supply trusted, disjoint official splits with `images` as uint8 (N,32,32,3) and `labels` as integers (N,) from 0 to 9. Preserve the official test boundary. The runner rejects identical paths but cannot establish provenance or detect all duplicate images.

```powershell
& $py -m neurovision.rgb data/train.npz data/test.npz runs/rgb01 --epochs 20
```

Use a fresh output directory. The CPU runner trains a new CNN from scratch with random horizontal flips on training images, selects a checkpoint by validation loss and writes loss history and test metrics. The pipeline has only been exercised with small random test fixtures. No CIFAR-10 result or pretrained model is claimed.

## One-minute demo

Start with a held-out sample. Draw the same digit and compare scores. Show a mistake, lower the overlay opacity, then locate the error in the matrix. Finish by showing the active device and explaining why a batch timing differs from interactive latency.
