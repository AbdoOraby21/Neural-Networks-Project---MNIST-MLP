# MNIST Handwritten Digit Recognition — MLP with PyTorch

**Neural Networks Course Project · Faculty of Artificial Intelligence · BUA**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org)
[![Accuracy](https://img.shields.io/badge/Val%20Accuracy-97.65%25-green)]()

---

## Problem Description

Handwritten digit recognition (0–9) using a **Multilayer Perceptron (MLP)** built with PyTorch.  
The model takes a 28×28 grayscale image and classifies it into one of 10 digit classes.  
A Flask web app allows uploading images or drawing digits directly, with support for **multi-digit detection** in a single image.

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — MNIST in CSV](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) |
| Train file | `train.csv` — 42,000 samples |
| Test file | `test.csv` — 28,000 samples |
| Format | Each row: `label` + 784 pixel values (28×28) |

### Preprocessing Steps

| Step | Method | Detail |
|---|---|---|
| Missing values | `df.isnull().sum()` | 0 missing in MNIST |
| Normalization | `StandardScaler` | fit on train only |
| Encoding | — | labels already 0–9 integers |
| Split | `train_test_split(stratify=y)` | 85% train / 15% val |

---

## Model Architecture — MLP (PyTorch)

```
Input Layer      →  784 neurons  (28×28 flattened)
Hidden Layer 1   →  512 neurons  (ReLU + Dropout 0.2)
Hidden Layer 2   →  256 neurons  (ReLU + Dropout 0.2)
Hidden Layer 3   →  128 neurons  (ReLU + Dropout 0.2)
Output Layer     →   10 neurons  (CrossEntropyLoss)
```

- **Loss**: `nn.CrossEntropyLoss`
- **Optimizer**: `Adam`
- **Weight init**: Xavier Uniform
- **Batch size**: 128

---

## Experimentation Results

| Metric | Exp 1 — ReLU ⭐ | Exp 2 — Tanh |
|---|---|---|
| Architecture | 784→512→256→128→10 | 784→256→128→10 |
| Activation | **ReLU** | Tanh |
| Learning Rate | 0.001 | 0.0005 |
| Dropout | 0.2 | 0.0 |
| **Val Accuracy** | **97.65%** | 96.62% |
| Val MSE | 0.003884 | 0.005589 |
| Final Val Loss | 0.1404 | 0.1726 |

**Conclusion:** ReLU with a deeper network outperforms Tanh.  
ReLU avoids the vanishing gradient problem that limits Tanh in deeper layers.  
Dropout regularization in Exp1 also helps prevent overfitting.

---

## Project Structure

```
mnist_torch/
├── train.py              # MLP model + training + 2 experiments
├── app.py                # Flask web server + multi-digit detection
├── requirements.txt
├── README.md
├── train.csv             # ← download from Kaggle (link above)
├── test.csv              # ← download from Kaggle (link above)
├── templates/
│   └── index.html        # Web interface (upload + canvas draw)
├── model/
│   ├── best_model.pth    # saved weights  (generated after training)
│   └── best_model.json   # scaler + architecture metadata
└── results/
    ├── training_curves.png
    ├── cm_exp1.png
    ├── cm_exp2.png
    └── summary.json
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset
Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)  
and place them in the project root folder.

### 3. Train the model
```bash
python train.py
```
Output: trained model saved to `model/`, plots saved to `results/`

### 4. Run the web app
```bash
python app.py
```
Open [http://localhost:5000](http://localhost:5000)

### 5. Use the web interface
- **Upload Image** tab: upload PNG/JPG with white background and black digit(s)
- **Draw Digit** tab: draw directly on the canvas
- Supports **multiple digits** in one image — detected and classified separately

---

## Requirements

```
torch>=2.0.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
flask>=3.0.0
pillow>=10.0.0
scipy>=1.10.0
```

---

## Evaluation Criteria Coverage

| Criterion | Status |
|---|---|
| MLP: input + hidden + output layers | ✅ |
| Appropriate activation + loss functions | ✅ ReLU/Tanh + CrossEntropy |
| Training monitored (loss + accuracy per epoch) | ✅ |
| Test evaluation: Accuracy + MSE + Loss | ✅ |
| ≥ 2 experiments with comparison table | ✅ |
| Training vs Validation curves plot | ✅ |
| Confusion matrix | ✅ |
| Dropout regularization | ✅ Exp1 |
| Web interface | ✅ Flask + Canvas |
| Multi-digit detection | ✅ Connected Components |
# Neural-Networks-Project---MNIST-MLP
