"""Measure steady-state digit forwards with inputs already on the target device."""
import json
import platform
from statistics import median
from time import perf_counter_ns

import torch

from neurovision.data import split
from neurovision.runtime import load_model, system_info


@torch.inference_mode()
def measure(model: torch.nn.Module, x: torch.Tensor) -> dict:
    def forward() -> None:
        model(x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    for _ in range(20):
        forward()
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats(x.device)
    times = []
    for _ in range(200):
        start = perf_counter_ns()
        forward()
        times.append((perf_counter_ns() - start) / 1e6)
    return dict(device=str(x.device), batch=len(x), median_ms=median(times),
                images_per_second=len(times) * len(x) * 1000 / sum(times),
                peak_bytes=torch.cuda.max_memory_allocated(x.device) if x.is_cuda else None)


if __name__ == "__main__":
    model = load_model()
    info = system_info(model)
    test = split()[1]
    results = []
    for device in dict.fromkeys(["cpu", info["device"]]):
        model.to(device)
        for batch in (1, 32):
            results.append(measure(model, test[:batch].to(device)))
    print(json.dumps(dict(runtime=info, cpu=platform.processor(), os=platform.platform(),
                          threads=torch.get_num_threads(), results=results), indent=2))
