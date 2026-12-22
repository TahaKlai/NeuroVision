"""Export weightless evaluation graphs for a torch-only CPU installation."""
from collections import OrderedDict
import hashlib
import tempfile
from pathlib import Path

import torch
from torch import nn

from .runtime import ROOT
from .vision import NAMES, build, explain_image, transform


class Portable(nn.Sequential):
    """The boundary between the two frozen graphs remains visible to Grad-CAM."""


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(folder: Path, name: str) -> Portable:
    state = torch.load(folder.parent / f"{name}.pt", map_location="cpu", weights_only=True)
    modules = []
    for part in ("features", "head"):
        graph = torch.export.load(folder / f"{name}-{part}.pt2").module()
        graph.load_state_dict({key: state[key] for key in graph.state_dict()}, assign=True)
        modules.append(graph)
    return Portable(nn.Sequential(modules[0]), modules[1])


def export(run: Path, name: str, folder: Path) -> None:
    source = run / f"{name}.pt"
    model = build(name)
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    model.eval()
    if name == "resnet18":
        features = nn.Sequential(OrderedDict(list(model.named_children())[:-2]))
        head = nn.Sequential(OrderedDict(avgpool=model.avgpool, flatten=nn.Flatten(), fc=model.fc))
    else:
        features = nn.Sequential(OrderedDict(features=model.features))
        head = nn.Sequential(OrderedDict(avgpool=model.avgpool, flatten=nn.Flatten(),
                                         classifier=model.classifier))
    generator = torch.Generator().manual_seed(42)
    images = torch.randint(256, (8, 32, 32, 3), generator=generator, dtype=torch.uint8)
    x = transform(images, name)
    with torch.no_grad():
        sample = x[:1]
        for part, module in (("features", features), ("head", head)):
            graph = torch.export.export(module.eval(), (sample,))
            for key, value in graph.state_dict.items():
                stub = value.to("meta")
                graph.state_dict[key] = nn.Parameter(stub) if isinstance(value, nn.Parameter) else stub
            torch.export.save(graph, folder / f"{name}-{part}.pt2")
            sample = module(sample)
        portable = restore(folder, name)
        torch.testing.assert_close(torch.cat([portable(i) for i in x.split(1)]), model(x), atol=1e-4, rtol=1e-4)
    for network in (model, portable):
        _, heat = explain_image(network, name, x[:1])
        if network is model:
            reference = torch.tensor(heat)
        else:
            torch.testing.assert_close(torch.tensor(heat), reference, atol=1e-4, rtol=1e-4)
    (folder / f"{name}.sha256").write_text(digest(source))
    print(name, "verified logits and Grad-CAM")


if __name__ == "__main__":
    torch.set_num_threads(2)
    run = ROOT / "runs" / "cifar"
    destination = run / "cpu"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        folder = Path(tmp)
        for name in NAMES[1:]:
            export(run, name, folder)
        for path in sorted(folder.iterdir()):
            path.replace(destination / path.name)
