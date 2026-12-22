import torch
from torch import nn


def explain(net: nn.Module, x: torch.Tensor) -> tuple[list, list]:
    features = net.features(x)
    logits = net.head(features)
    scores = logits.softmax(1)[0].detach()
    gradients, = torch.autograd.grad(logits[0, scores.argmax()], features)
    weights = gradients.mean((2, 3), keepdim=True)
    heat = (weights * features.detach()).sum(1).relu()
    heat = nn.functional.interpolate(heat[:, None], size=8, mode="bilinear",
                                     align_corners=False)[0, 0]
    return scores.tolist(), (heat / heat.max().clamp_min(1e-8)).tolist()
