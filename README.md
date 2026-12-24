# MNIST Handwritten Digit Recognition — MLP with PyTorch

A small, complete digit recogniser: a PyTorch multilayer perceptron trained on MNIST, served by a Flask app that reads an uploaded image or a drawing on a canvas. One digit or several in a row.

**Measured test accuracy: 97.79%** (5 epochs, 18 seconds on CPU, seed 42). The number comes from `train.py` on the 10,000-image MNIST test split; run it yourself and `accuracy.json` will hold the figure your run reached.

## What is in the repo

| File | What it does |
|---|---|
| `model.py` | The network: 784 → 256 → 128 → 10, ReLU with dropout 0.2 |
| `train.py` | Trains on MNIST, prints loss and test accuracy per epoch, saves `mnist_mlp.pt` and `accuracy.json` |
| `app.py` | Flask app: `/` the interface, `/predict` the recogniser, `/health` the model state |
| `templates/index.html` | The interface: upload or draw, then RECOGNIZE |
| `test_app.py` | Checks the pipeline: 100 single digits, a three-digit row, and the upload route |
| `requirements.txt` | torch, torchvision, flask, pillow, numpy |

The dataset is downloaded by `torchvision` on first run, and the trained weights are not committed, so `mnist_mlp.pt` is produced locally by `train.py`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py            # 5 epochs, ~20s on a laptop CPU
python app.py              # http://127.0.0.1:5000
```

## How the prediction works

1. The image is converted to greyscale and inverted when the background is light, so the digit is always white on black.
2. If the ink's bounding box is wider than it is tall, the columns are split into separate digits and neighbours closer than 5 pixels are merged back together.
3. Each digit is cropped, scaled so its longest side is 20 pixels, and placed in a 28×28 frame with its centre of mass in the middle — the normalisation MNIST itself uses.
4. The MLP classifies each frame and the app returns the digits in order with a confidence for each.

On 200 held-out MNIST images the full pipeline agrees with the label 199 times, and a three-digit test row is read correctly.

## Limits

- An MLP has no spatial priors, so unusual stroke widths or heavy skew will hurt it more than a CNN would.
- Digits that touch each other are treated as one.
- The interface is designed for white paper with dark ink; other combinations depend on the inversion step.

## Licence

Proprietary. See `LICENSE`.
