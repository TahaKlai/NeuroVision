import torch
from flask import Flask, abort, request

from neurovision.data import drawing
from neurovision.detection import detection
from neurovision.evaluation import evaluate
from neurovision.inference import explain
from neurovision.photos import photos
from neurovision.runtime import load_model, system_info

app = Flask(__name__)
app.register_blueprint(photos)
app.register_blueprint(detection)
app.config["MAX_CONTENT_LENGTH"] = 16384
net = load_model()
metrics, test, labels, predicted = evaluate(net)


@app.before_request
def upload_limit():
    if request.endpoint == "photos.upload":
        request.max_content_length = 6 * 1024 * 1024


@app.get("/system")
def system() -> dict:
    return system_info(net)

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
        x = drawing(request.get_json()["pixels"])
    except (KeyError, TypeError, ValueError):
        abort(400)
    try:
        scores, heat = explain(net, x.to(next(net.parameters()).device))
    except torch.cuda.OutOfMemoryError:
        return {"error": "Insufficient GPU memory. Free memory and retry."}, 503
    return dict(scores=scores, heat=heat)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
