"""Fail loudly when the requested GPU validation cannot actually run."""
import torch
import torchvision

from neurovision.runtime import load_model, system_info


def verify() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")
    model = load_model()
    print(system_info(model), torchvision.__version__)
    torch.cuda.reset_peak_memory_stats()
    x = torch.linspace(0, 1, 64, device="cuda").reshape(1, 1, 8, 8).requires_grad_()
    output = model(x)
    output.square().sum().backward()
    torch.cuda.synchronize()
    assert output.is_cuda and x.grad.is_cuda and x.grad.isfinite().all() and x.grad.norm() > 0
    cpu = x.detach().cpu().requires_grad_()
    reference = model.cpu()(cpu)
    reference.square().sum().backward()
    torch.testing.assert_close(output.cpu(), reference, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x.grad.cpu(), cpu.grad, atol=1e-3, rtol=1e-3)
    print("Gradient norm", x.grad.norm().item(), "peak allocated bytes", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    verify()
