"""Train the MLP on MNIST and report the accuracy it actually reaches."""
import argparse
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import MLP


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="mnist_mlp.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST("data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=512)

    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, labels in train_dl:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            opt.step()
            running += loss.item() * images.size(0)
        train_loss = running / len(train_ds)

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_dl:
                images, labels = images.to(device), labels.to(device)
                correct += (model(images).argmax(1) == labels).sum().item()
        acc = correct / len(test_ds)
        print(f"epoch {epoch}/{args.epochs}  train_loss {train_loss:.4f}  test_accuracy {acc * 100:.2f}%", flush=True)

    elapsed = time.time() - started
    torch.save({"state_dict": model.state_dict(), "test_accuracy": acc, "epochs": args.epochs}, args.out)
    with open("accuracy.json", "w") as fh:
        json.dump({"test_accuracy": round(acc, 4), "epochs": args.epochs, "train_seconds": round(elapsed, 1)}, fh, indent=2)
    print(f"final test accuracy {acc * 100:.2f}%  saved to {args.out}  ({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
