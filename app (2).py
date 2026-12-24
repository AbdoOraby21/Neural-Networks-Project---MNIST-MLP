"""Flask app: predict digits from an uploaded image or a drawing on the canvas."""
import base64
import io
import os

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

from model import MLP

MODEL_PATH = os.environ.get("MODEL_PATH", "mnist_mlp.pt")
app = Flask(__name__, template_folder=".")

model = MLP()
checkpoint = None
if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
model.eval()


def _to_array(image):
    """PIL image -> float array with white ink on a black background."""
    image = image.convert("L")
    arr = np.asarray(image, dtype=np.float32)
    if arr.mean() > 127:          # photo of dark ink on light paper
        arr = 255.0 - arr
    return arr


def _segment(arr, threshold=60):
    """Split a row of digits into boxes by looking at ink columns."""
    ink = arr > threshold
    cols = ink.any(axis=0)
    boxes, start = [], None
    for x, filled in enumerate(cols):
        if filled and start is None:
            start = x
        elif not filled and start is not None:
            if x - start >= 2:
                boxes.append((start, x))
            start = None
    if start is not None and len(cols) - start >= 2:
        boxes.append((start, len(cols)))
    merged = []
    for box in boxes:
        if merged and box[0] - merged[-1][1] < 5:
            merged[-1] = (merged[-1][0], box[1])
        else:
            merged.append(list(box) if False else (box[0], box[1]))
    boxes = merged
    out = []
    for x0, x1 in boxes:
        rows = np.where(ink[:, x0:x1].any(axis=1))[0]
        if rows.size == 0:
            continue
        out.append((x0, rows[0], x1, rows[-1] + 1))
    return out


def _prepare(arr, box):
    """Crop one digit, fit it in 20x20 keeping its shape, centre it by mass of ink."""
    x0, y0, x1, y1 = box
    crop = Image.fromarray(arr[y0:y1, x0:x1].astype(np.uint8))
    w, h = crop.size
    longest = max(w, h)
    if longest > 20 or longest < 12:            # normalise size the way MNIST does
        scale = 20.0 / longest
        crop = crop.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    pixels = np.asarray(crop, dtype=np.float32)
    total = pixels.sum()
    if total > 0:                                # place the ink's centre of mass at the middle
        ys, xs = np.nonzero(pixels)
        cy = float((ys * pixels[ys, xs]).sum() / total)
        cx = float((xs * pixels[ys, xs]).sum() / total)
    else:
        cx, cy = crop.size[0] / 2.0, crop.size[1] / 2.0
    left = int(round(14 - cx))
    top = int(round(14 - cy))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, (left, top))
    tensor = torch.tensor(np.asarray(canvas, dtype=np.float32) / 255.0)
    return (tensor - 0.1307) / 0.3081


def predict(image):
    arr = _to_array(image)
    if arr.max() < 30:
        return {"text": "", "digits": [], "detail": "no ink found in the image"}
    ink = arr > 60
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    whole = (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)
    width, height = whole[2] - whole[0], whole[3] - whole[1]
    if width / max(height, 1) <= 1.1:      # a single digit, not a row of them
        boxes = [whole]
    else:
        boxes = _segment(arr) or [whole]
    batch = torch.stack([_prepare(arr, b) for b in boxes])
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)
    digits = []
    for prob in probs:
        confidence, label = prob.max(dim=0)
        digits.append({"digit": int(label), "confidence": round(float(confidence), 4)})
    return {"text": "".join(str(d["digit"]) for d in digits), "digits": digits}


@app.route("/")
def index():
    return render_template("index.html", accuracy=(checkpoint or {}).get("test_accuracy"))


@app.route("/predict", methods=["POST"])
def predict_route():
    if checkpoint is None:
        return jsonify({"error": "no trained model found; run train.py first"}), 503
    if "file" in request.files:
        raw = request.files["file"].read()
    else:
        payload = (request.get_json(silent=True) or {}).get("image", "")
        if "," in payload:
            payload = payload.split(",", 1)[1]
        if not payload:
            return jsonify({"error": "send a file field or a base64 image"}), 400
        raw = base64.b64decode(payload)
    try:
        image = Image.open(io.BytesIO(raw))
    except Exception:
        return jsonify({"error": "that file is not an image I can read"}), 400
    return jsonify(predict(image))


@app.route("/health")
def health():
    return jsonify({"model_loaded": checkpoint is not None,
                    "test_accuracy": (checkpoint or {}).get("test_accuracy")})


if __name__ == "__main__":
    app.run(debug=True)
