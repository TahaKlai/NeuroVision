import json
from pathlib import Path
import torch
from flask import Flask, request, abort
from model import Network, split, explain

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16384
net = Network()
net.load_state_dict(torch.load("digits.pt", weights_only=True))
net.eval()
_, test, _, labels = split()
metrics = json.loads(Path("metrics.json").read_text())
with torch.no_grad():
    predicted = net(test).argmax(1)


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/metrics")
def report():
    return metrics


@app.get("/sample/<int:i>")
def sample(i):
    ids = torch.where(predicted != labels)[0] if "errors" in request.args else torch.arange(len(labels))
    if not len(ids):
        abort(404)
    idx = int(ids[i % len(ids)])
    return dict(pixels=test[idx, 0].tolist(), label=int(labels[idx]), id=idx)


@app.post("/predict")
def predict():
    try:
        pixels = request.get_json()["pixels"]
        x = torch.tensor(pixels, dtype=torch.float32)
        if x.shape != (8, 8) or not ((x >= 0) & (x <= 1)).all() or x.max() == 0:
            abort(400)
    except (TypeError, ValueError, KeyError, RuntimeError, OverflowError):
        abort(400)
    scores, heat = explain(net, x[None, None])
    return dict(scores=scores, heat=heat)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)

