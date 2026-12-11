"""Entraînement de la baseline : petit CNN de 3 couches, de zéro."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from data import SEED, eval_tf, make_loader, make_splits


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def baseline(n_classes):
    return nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128),
        nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        nn.Dropout(0.3), nn.Linear(128 * 4 * 4, n_classes),
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred += model(x.to(device)).argmax(1).cpu().tolist()
        y_true += y.tolist()
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="models")
    p.add_argument("--epochs", type=int, default=15)
    args = p.parse_args()

    set_seed()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = make_splits(args.data, out / "splits.json")
    train_dl, classes = make_loader(args.data, splits["train"], eval_tf, shuffle=True)
    val_dl, _ = make_loader(args.data, splits["val"], eval_tf)

    model = baseline(len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, start = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        acc, f1 = evaluate(model, val_dl, device)
        print(f"époque {epoch:2d} | loss {total / len(splits['train']):.3f} "
              f"| val acc {acc:.3f} | val F1 macro {f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), out / "baseline.pt")
    print(f"Meilleur F1 macro (validation) : {best_f1:.3f}")
    print(f"Temps d'entraînement : {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
