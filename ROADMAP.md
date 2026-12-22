# Research roadmap

**Question** How do accuracy, macro F1, memory and latency change as we move from linear models to custom CNNs and fine-tuned networks on a 4 GiB laptop GPU?

1. **Digit reference complete.** Preserve existing routes and checkpoint compatibility. Reproduce the original split, fit and errors.
2. **Device validation in progress.** After download approval, build an isolated CUDA environment. Check device capability, execute a tensor operation and compare CPU and GPU scores, latency and peak memory. Test batch reduction and mixed precision before using them for training.
3. **RGB foundation implemented.** Verify CIFAR-10 provenance and split integrity before training. Compare the scratch CNN with a fine-tuned MobileNetV3 or ResNet18 under a common validation protocol. Track pretrained weights separately. Add learning curves, bounded image uploads, Top-5 display and explanations.
4. **Detection planned.** Review license and memory requirements before choosing weights. Add opt-in local camera and file analysis with thresholds, counts, FPS and playback controls. Retain no recordings by default.
5. **Explainability planned.** Compare maps across models and evaluate calibration on separate validation data.
6. **Benchmark dashboard planned.** Repeat across seeds, log training duration, parameters, model size, RAM and VRAM. Export JSON and CSV with hardware metadata.
7. **Interface planned.** Add overview, digits, images, detection, explanations, comparison, history and system views as capabilities become available. Test keyboard and responsive navigation.
8. **Engineering ongoing.** Extend automated checks with clean container builds, structured logs and upload safety tests.
9. **Portfolio ongoing.** Update screenshots and measurements only after reproducing each milestone.
