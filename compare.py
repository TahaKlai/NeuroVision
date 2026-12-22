"""Benchmark final RGB checkpoints on identical resident CIFAR inputs."""
import json
import platform

import torch
from torchvision.datasets import CIFAR10

from benchmark import measure
from neurovision.photos import RUN
from neurovision.experiment import data_root
from neurovision.vision import NAMES, build, transform


def compare() -> dict:
    torch.set_num_threads(2)
    gpu = torch.cuda.is_available()
    test = torch.from_numpy(CIFAR10(data_root(), train=False).data[:32])
    results = {}
    for name in NAMES:
        model = build(name).eval()
        model.load_state_dict(torch.load(RUN / f"{name}.pt", map_location="cpu", weights_only=True))
        results[name] = []
        for device in (["cpu", "cuda"] if gpu else ["cpu"]):
            model.to(device)
            x = transform(test.to(device), name)
            for size in (1, 32):
                result = measure(model, x[:size])
                print(name, result, flush=True)
                results[name].append(result)
        del model, x
    return dict(torch=str(torch.__version__), threads=torch.get_num_threads(), cpu=platform.processor(),
                gpu=torch.cuda.get_device_name() if gpu else None, os=platform.platform(),
                warmup=20, forwards=200, results=results)


if __name__ == "__main__":
    (RUN / "benchmark.json").write_text(json.dumps(compare(), indent=2))
