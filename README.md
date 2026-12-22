# NeuroVision · Handwritten digit lab

Draw a digit or inspect a held-out example. Compare ten class scores and view a Grad-CAM map for the predicted digit. Choose **Show a mistake** to explore classification errors.

![Local application](preview.png)

## Reproduce on Windows

Tested with Python 3.13 and CPU PyTorch. From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5050. Training creates digits.pt and metrics.json. Restart the server after retraining. Drawings are processed locally without saving the image.

## First experiment

[Scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) provides 1,797 grayscale images from UCI optical digits. A stratified random split (seed 42) yields 1,437 training and 360 test images. Intensities are divided by 16.

| Classifier | Correct | Test accuracy |
| --- | ---: | ---: |
| Logistic regression on 64 pixels | 344 | 95.56% |
| Three convolution layers, max pooling and linear head | 353 | 98.06% |

The CNN trains for 25 epochs using AdamW and cross-entropy. Of the seven errors, three were handwritten eights. Two were classified as ones and one as a seven.

These results describe one image-level split. They do not establish accuracy for new writers or browser drawings. The canvas crops and resizes strokes to 8×8. Softmax scores are uncalibrated. The Grad-CAM view upsamples a coarse 4×4 activation map.

Next experiment: measure the effect of stroke width and centering on a separate drawing set.
