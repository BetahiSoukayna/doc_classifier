"""Évaluation finale sur le jeu de test (à lancer une seule fois)."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch import nn
from torchvision import models

from data import eval_tf, make_loader, make_splits
from train import baseline


def mobilenet(n_classes):
    model = models.mobilenet_v2()
    model.classifier[1] = nn.Linear(model.last_channel, n_classes)
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval().to(device)
    y_true, y_pred, conf = [], [], []
    for x, y in loader:
        prob = model(x.to(device)).softmax(1)
        c, pred = prob.max(1)
        y_true += y.tolist()
        y_pred += pred.cpu().tolist()
        conf += c.cpu().tolist()
    return y_true, y_pred, conf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--final", default="ft_20_bn", help="modèle choisi sur la validation")
    args = p.parse_args()

    out = Path(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = make_splits(args.data, out / "splits.json")
    loader, classes = make_loader(args.data, splits["test"], eval_tf)
    (out / "classes.json").write_text(json.dumps(classes))

    candidates = [("baseline", baseline), ("head", mobilenet), (args.final, mobilenet)]
    for name, build in candidates:
        model = build(len(classes))
        model.load_state_dict(torch.load(out / f"{name}.pt", map_location="cpu"))
        y_true, y_pred, conf = predict(model, loader, device)
        print(f"{name:10s} | test acc {accuracy_score(y_true, y_pred):.3f} "
              f"| test F1 macro {f1_score(y_true, y_pred, average='macro'):.3f}")

    # détails du modèle final (dernier de la liste)
    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    print(report)
    (out / "classification_report.txt").write_text(report)

    plt.figure(figsize=(9, 7))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)

    # les 20 erreurs où le modèle était le plus sûr de lui
    errors = sorted((i for i in range(len(y_true)) if y_true[i] != y_pred[i]),
                    key=lambda i: -conf[i])[:20]
    fig, axes = plt.subplots(4, 5, figsize=(15, 14))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, errors):
        ax.imshow(Image.open(Path(args.data) / splits["test"][i]))
        ax.set_title(f"vrai : {classes[y_true[i]]}\nprédit : {classes[y_pred[i]]} "
                     f"({conf[i]:.0%})", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "errors.png", dpi=120)


if __name__ == "__main__":
    main()
