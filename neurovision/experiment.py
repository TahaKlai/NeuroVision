"""Train the three CIFAR-10 models sequentially on the same split."""
import argparse
import json
import random
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from .data import SEED
from .rgb import CLASSES, partition
from .runtime import ROOT
from .vision import NAMES, build, transform, tune


def data_root() -> Path:
    """Reuse an existing local archive or extracted dataset before downloading."""
    legacy = ROOT / "data"
    if any((legacy / name).exists() for name in ("cifar-10-batches-py", "cifar-10-python.tar.gz")):
        return legacy
    return ROOT / "runs" / "temp" / "data"


def check_storage(directory: Path) -> None:
    # Budget for archive, extraction, both pretrained files and checkpoints.
    for target, budget in ((ROOT, 700_000_000), (directory, 100_000_000)):
        parent = target.resolve()
        while not parent.exists():
            parent = parent.parent
        free = shutil.disk_usage(parent).free
        print(f"{target.name}: {free / 1e9:.2f} GB free, allow {budget / 1e6:.0f} MB")
        if free < budget:
            raise OSError("Insufficient free space for the training run")


def dataset(pilot: bool) -> tuple:
    from torchvision.datasets import CIFAR10

    data = CIFAR10(data_root(), train=True, download=True)
    assert tuple(data.classes) == CLASSES
    labels = np.asarray(data.targets)
    train, valid = partition(labels)
    if pilot:
        train = train_test_split(train, train_size=2048, stratify=labels[train], random_state=SEED)[0]
        valid = train_test_split(valid, train_size=512, stratify=labels[valid], random_state=SEED)[0]
    return torch.from_numpy(data.data), torch.from_numpy(labels), train, valid


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def infer(model, name, x, batch):
    model.eval()
    return torch.cat([model(transform(b, name)) for b in x.split(batch)])


def fit(name: str, splits: tuple, directory: Path, device: str, batch: int,
        epochs: int, pilot: bool) -> dict:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    gpu = device == "cuda"
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    images, labels, train, valid = splits
    model = build(name, pretrained=True).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(tune(model, name))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)
    x, y = images.to(device), labels.to(device)
    ids, val = torch.as_tensor(train, device=device), torch.as_tensor(valid, device=device)
    checkpoint = directory / f"{name}.pt"
    history = []
    best, selected = float("inf"), 0
    sync(device)
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        model.train()
        tune(model, name)
        total = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        order = ids[torch.randperm(len(ids), device=device)]
        for idx in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=gpu):
                scores = model(transform(x[idx], name, augment=True))
                loss = F.cross_entropy(scores, y[idx])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(idx)
            correct += (scores.detach().argmax(1) == y[idx]).sum()
        logits = infer(model, name, x[val], batch)
        validation = F.cross_entropy(logits, y[val]).item()
        row = dict(epoch=epoch, train_loss=total.item()/len(ids), validation_loss=validation,
                   train_accuracy=correct.item()/len(ids),
                   validation_accuracy=(logits.argmax(1) == y[val]).float().mean().item(),
                   lr=schedule.get_last_lr(), seconds=perf_counter()-tick)
        history.append(row)
        print(name, json.dumps(row), flush=True)
        if validation < best:
            selected, best = epoch, validation
            torch.save(model.state_dict(), checkpoint)
        elif epoch - selected >= 3:
            break
        schedule.step()
    report = dict(name=name, seed=SEED, device=device, batch=batch, amp=gpu, pilot=pilot,
                  train=len(ids), validation=len(val), best_epoch=selected, history=history,
                  training_seconds=perf_counter()-start, parameters=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  checkpoint_bytes=checkpoint.stat().st_size,
                  peak_allocated=torch.cuda.max_memory_allocated() if gpu else None,
                  peak_reserved=torch.cuda.max_memory_reserved() if gpu else None)
    if not pilot:
        from torchvision.datasets import CIFAR10

        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        test = CIFAR10(data_root(), train=False)
        pred = infer(model, name, torch.from_numpy(test.data).to(device), batch).argmax(1).cpu()
        report.update(test=len(test), matrix=confusion_matrix(test.targets, pred).tolist(),
                      scores=classification_report(test.targets, pred, target_names=CLASSES,
                                                   output_dict=True, zero_division=0))
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(name, "seconds", report["training_seconds"], "peak MiB",
          (report["peak_allocated"] or 0)/2**20, "accuracy", report.get("scores", {}).get("accuracy"),
          flush=True)
    return report


def run(directory: Path, epochs: int, pilot: bool, batch: int, cpu: bool) -> None:
    if epochs < 1 or batch < 2:
        raise ValueError("Positive epoch and batch size of at least two required")
    check_storage(directory)
    torch.set_num_threads(2)
    directory.mkdir(parents=True, exist_ok=False)
    splits = dataset(pilot)
    for name in NAMES:
        size = batch
        device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
        while True:
            try:
                fit(name, splits, directory, device, size, epochs, pilot)
                break
            except torch.cuda.OutOfMemoryError:
                if device == "cpu":
                    raise
                if size <= 16:
                    device = "cpu"
                else:
                    size //= 2
                print("Restarting after CUDA memory exhaustion", name, device, size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    run(**vars(parser.parse_args()))
