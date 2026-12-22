import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(2)


def split():
    data = load_digits()
    x = torch.tensor(data.images, dtype=torch.float32)[:, None] / 16
    y = torch.tensor(data.target)
    return train_test_split(x, y, stratify=y, test_size=0.2, random_state=42)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 16, 10))

    def forward(self, x):
        return self.head(self.features(x))


def explain(net, x):
    features = net.features(x)
    logits = net.head(features)
    scores = logits.softmax(1)[0].detach()
    gradients, = torch.autograd.grad(logits[0, scores.argmax()], features)
    weights = gradients.mean((2, 3), keepdim=True)
    heat = (weights * features.detach()).sum(1).relu()
    heat = nn.functional.interpolate(heat[:, None], size=8, mode="bilinear",
                                     align_corners=False)[0, 0]
    return scores.tolist(), (heat / heat.max().clamp_min(1e-8)).tolist()

