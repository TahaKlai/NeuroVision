# Handoff

## Phase 1 complete

The original three tests passed before changes. The modular digit lab keeps its original URLs, entry points and checkpoint keys. Fresh CPU training matched every saved parameter. CNN 353/360, logistic regression 344/360. Nine Python tests and Chrome checks passed locally. See [README](README.md) for the commands, benchmark protocol and one-minute demo.

## Phase 2 preflight

Windows 11, Ryzen 5 5600H, RTX 3050 Ti Laptop GPU, 4096 MiB, compute capability 8.6. NVIDIA driver 621.24 reports CUDA UMD 13.5. This is driver capability, not evidence of a locally installed toolkit. Python 3.13.7 in .venv uses torch 2.16.0+cpu. CUDA availability is false.

The [PyTorch CUDA 13.2 index](https://download.pytorch.org/whl/cu132/torch/) lists a Windows x64 CPython 3.13 wheel for 2.16.0+cu132. The driver meets the [NVIDIA compatibility requirements](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). Kernel execution remains unverified. No system or environment changes were made.

Next, discuss the large download before creating .venv-gpu. Use the same non-torch pins and the CUDA wheel instead of the CPU pin. Check torch.cuda.is_available(), run a synchronized forward and gradient calculation, run the suite and benchmark.py. Check memory before increasing batch sizes. Digit and RGB training currently use CPU.

## Phase 3 foundation

The RGB module and tests are offline. No dataset, pretrained weights or real RGB training run yet. Agree on download size and training budget before proceeding. Avoid tuning against test results.

## Interview practice

**Why stratify?** It keeps digit frequencies similar across splits. It cannot guarantee that writers are independent.

**Why differentiate logits for Grad-CAM?** A class logit measures evidence before softmax saturation. Spatially averaged gradients weight feature maps, and ReLU keeps positive contributions. The result is coarse and cannot establish causality.

**Why synchronize CUDA?** GPU work is queued asynchronously. Waiting for completion prevents measuring just the time to queue kernels. Batch throughput and single-request latency answer different questions.
