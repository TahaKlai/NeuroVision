import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from .data import split


def evaluate(net: torch.nn.Module) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    x, test, y, labels = split()
    baseline = LogisticRegression(max_iter=1000).fit(x.flatten(1), y)
    linear = baseline.predict(test.flatten(1))
    device = next(net.parameters()).device
    net.eval()
    with torch.inference_mode():
        pred = torch.cat([net(batch.to(device)).argmax(1).cpu() for batch in test.split(32)])
    reports = {
        name: classification_report(labels, result, output_dict=True, zero_division=0)
        for name, result in (("cnn", pred), ("logistic", linear))
    }
    metrics = dict(train=len(y), test=len(labels), correct=int((labels == pred).sum()),
                   baseline=reports["logistic"]["accuracy"], reports=reports,
                   matrix=confusion_matrix(labels, pred).tolist())
    return metrics, test, labels, pred
