"""Shared preprocessing, architectures and explanations for CIFAR-10."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .rgb import CLASSES, classifier

NAMES = ("custom", "resnet18", "mobilenet_v3_small")


def build(name: str, pretrained: bool = False) -> nn.Module:
    if name == "custom":
        return classifier()
    from torchvision import models

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    elif name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    else:
        raise ValueError("Unknown architecture")
    return model


def tune(model: nn.Module, name: str) -> list[dict]:
    """Keep frozen batch norm statistics fixed throughout transfer."""
    if name == "custom":
        return [dict(params=model.parameters(), lr=0.001)]
    model.requires_grad_(False).eval()
    if name == "resnet18":
        tail, head = model.layer4, model.fc
    else:
        tail, head = model.features[-3:], model.classifier
    tail.requires_grad_(True).train()
    head.requires_grad_(True).train()
    return [dict(params=tail.parameters(), lr=0.0002),
            dict(params=head.parameters(), lr=0.001)]


@lru_cache(maxsize=4)
def normalization(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.tensor(v, device=device).view(1, 3, 1, 1)
                 for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))


def transform(images: torch.Tensor, name: str, augment: bool = False) -> torch.Tensor:
    """NHWC uint8 32x32 to normalized model input."""
    x = images.permute(0, 3, 1, 2).float() / 255
    if augment:
        n = len(x)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=x.device)
        axis = torch.arange(32, device=x.device)
        rows = offsets[0] + axis[:, None]
        cols = offsets[1] + axis
        x = x.permute(0, 2, 3, 1)[torch.arange(n, device=x.device)[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2)
        x = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
    if name == "custom":
        return x * 2 - 1
    mean, std = normalization(x.device)
    return (F.interpolate(x, size=96, mode="bilinear", align_corners=False) - mean) / std


def activation(model: nn.Module, name: str) -> nn.Module:
    if name == "custom":
        return model[-4]
    if isinstance(model, nn.Sequential):
        return model[0]
    if name == "resnet18":
        return model.layer4
    return model.features[-1]


def explain_image(model: nn.Module, name: str, x: torch.Tensor) -> tuple[list, list]:
    maps = []
    hook = activation(model, name).register_forward_hook(lambda _, inputs, out: maps.append(out))
    try:
        logits = model(x.detach().requires_grad_(True))
    finally:
        hook.remove()
    scores, ids = logits.detach().softmax(1)[0].topk(5)
    features = maps[0]
    gradient, = torch.autograd.grad(logits[0, ids[0]], features)
    heat = (features.detach() * gradient.mean((2, 3), keepdim=True)).sum(1).relu()[0]
    heat = heat / heat.max().clamp_min(1e-12)
    return [dict(label=CLASSES[i], score=p) for i, p in zip(ids.tolist(), scores.tolist())], heat.tolist()
