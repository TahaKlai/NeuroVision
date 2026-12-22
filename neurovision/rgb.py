"""CPU reference experiment for pre-split CIFAR-10 arrays. No network access."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from .data import SEED

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def classifier() -> nn.Module:
    layers = []
    channels = 3
    for width in (32, 64, 128):
        layers.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * 4 * 4, len(CLASSES)))


def partition(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train, valid = train_test_split(np.arange(len(labels)), stratify=labels,
                                    test_size=0.1, random_state=SEED)
    return train, valid


def prepare(images: torch.Tensor, augment: bool = False) -> torch.Tensor:
    if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError("Expected uint8 NHWC images with shape (N,32,32,3)")
    x = images.permute(0, 3, 1, 2).float() / 127.5 - 1
    if augment:
        mask = torch.rand(len(x), 1, 1, 1) < 0.5
        x = torch.where(mask, x.flip(3), x)
    return x


@torch.inference_mode()
def top_five(model: nn.Module, image: torch.Tensor) -> list[tuple[str, float]]:
    scores, ids = model.eval()(prepare(image[None])).softmax(1)[0].topk(5)
    return [(CLASSES[i], float(score)) for i, score in zip(ids, scores)]


def arrays(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(path, allow_pickle=False) as data:
        x, y = data["images"], data["labels"]
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or set(y.tolist()) != set(range(10)):
        raise ValueError("Expected one integer per image and all ten classes")
    images = torch.from_numpy(x)
    prepare(images[:1])
    return images, torch.from_numpy(y.astype(np.int64))


@torch.inference_mode()
def predict(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(prepare(batch)) for batch in images.split(32)])


def experiment(train_file: Path, test_file: Path, output: Path, epochs: int = 20) -> dict:
    if train_file.samefile(test_file) or epochs < 1:
        raise ValueError("Provide distinct splits and at least one epoch")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    x, y = arrays(train_file)
    train, valid = partition(y.numpy())
    output.mkdir(parents=True, exist_ok=False)
    model = classifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best_loss, best_epoch = float("inf"), 0
    history = []
    checkpoint = output / "best.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids in torch.as_tensor(train)[torch.randperm(len(train))].split(32):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(prepare(x[ids], augment=True)), y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        validation = F.cross_entropy(predict(model, x[valid]), y[valid]).item()
        history.append(dict(epoch=epoch, train_loss=total / len(train), validation_loss=validation))
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= 3:
            break
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    test, labels = arrays(test_file)
    predicted = predict(model, test).argmax(1)
    report = dict(seed=SEED, best_epoch=best_epoch, history=history,
                  train=len(train), validation=len(valid), test=len(labels),
                  matrix=confusion_matrix(labels, predicted).tolist(),
                  scores=classification_report(labels, predicted, target_names=CLASSES,
                                               output_dict=True, zero_division=0))
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("train_file", "test_file", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    print(experiment(**vars(parser.parse_args()))["scores"]["accuracy"])
