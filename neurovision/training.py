import json
from pathlib import Path

import torch

from .data import SEED, split
from .evaluation import evaluate
from .network import Network
from .runtime import ROOT


def train(root: Path = ROOT) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    x, _, y, _ = split()
    net = Network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(25):
        for idx in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            loss = loss_fn(net(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
    metrics, *_ = evaluate(net)
    torch.save(net.state_dict(), root / "digits.pt")
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
