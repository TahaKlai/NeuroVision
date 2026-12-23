# Research roadmap

**Question** How do accuracy, macro F1, memory and latency change as we move from linear models to custom CNNs and fine-tuned networks on a 4 GiB laptop GPU?

1. **Digit reference complete.** Preserve existing routes and checkpoint compatibility. Reproduce the original split, fit and errors.
2. **GPU validation complete.** Verified CUDA forward and backward passes and measured synchronized CPU and GPU inference. Future work will vary batch size and precision under controlled power settings.
3. **CIFAR-10 comparison implemented.** Train the custom CNN and fine-tune ResNet18 and MobileNetV3 Small. Serve local photo uploads with Top-5 results, latency, Grad-CAM and side-by-side learning curves. Repeat across seeds before drawing broader conclusions.
4. **Local object detection implemented.** YOLOX-Nano runs on CPU with photo, video and opt-in webcam inputs. Track IDs, per-class counts, timing and CSV/JSON exports are available. Evaluate ID switches on annotated moving scenes before making tracking accuracy claims.
5. **Explainability in progress.** Grad-CAM works across models. Add quantitative sensitivity checks, error cohorts and validation-only calibration.
6. **Benchmark dashboard planned.** Repeat across seeds, log training duration, parameters, model size, RAM and VRAM. Export JSON and CSV with hardware metadata.
7. **Interface planned.** Add overview, digits, images, detection, explanations, comparison, history and system views as capabilities become available. Test keyboard and responsive navigation.
8. **Engineering ongoing.** Extend automated checks with clean container builds, structured logs and upload safety tests.
9. **Portfolio ongoing.** Update screenshots and measurements only after reproducing each milestone.
