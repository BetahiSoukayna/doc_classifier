"""MobileNetV2 pré-entraîné : étape A (tête seule) puis étape B (fine-tuning)."""
import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

from data import MEAN, STD, eval_tf, make_loader, make_splits
from train import evaluate, set_seed

# Augmentation légère simulant des scans imparfaits (pas de retournement)
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(3, fill=255),
    transforms.ColorJitter(brightness=0.2, contrast=0.3),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

FIRST_TRAINABLE = 14  # étape B : blocs features[14:] dégelés


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=["head", "finetune"], required=True)
    p.add_argument("--epochs", type=int)
    p.add_argument("--freeze-bn", action="store_true")
    p.add_argument("--name", help="nom du fichier de sortie (sans .pt)")
    args = p.parse_args()

    set_seed()
    out = Path(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)

    splits = make_splits(args.data, out / "splits.json")
    train_dl, classes = make_loader(args.data, splits["train"], train_tf, shuffle=True)
    val_dl, _ = make_loader(args.data, splits["val"], eval_tf)

    head = args.stage == "head"
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if head else None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    if not head:
        model.load_state_dict(torch.load(out / "head.pt", map_location="cpu"))
    model.to(device)

    for param in model.features.parameters():
        param.requires_grad = False
    trainable = [] if head else list(model.features[FIRST_TRAINABLE:])
    for block in trainable:
        for param in block.parameters():
            param.requires_grad = True

    epochs, lr = (5, 1e-3) if head else (8, 1e-4)
    epochs = args.epochs or epochs
    optimizer = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    target = out / f"{args.name or ('head' if head else 'doc_classifier')}.pt"

    best_f1, best_acc, start = -1.0, 0.0, time.time()
    if not head:  # point de départ : le modèle de l'étape A
        best_acc, best_f1 = evaluate(model, val_dl, device)
        torch.save(model.state_dict(), target)

    for epoch in range(1, epochs + 1):
        # les couches gelées restent en mode eval (statistiques BatchNorm inchangées)
        model.train()
        model.features.eval()
        for block in trainable:
            block.train()
        if args.freeze_bn:  # garder les statistiques BatchNorm d'ImageNet
            for m in model.features.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        acc, f1 = evaluate(model, val_dl, device)
        print(f"époque {epoch} | loss {total / len(splits['train']):.3f} "
              f"| val acc {acc:.3f} | val F1 macro {f1:.3f}")
        if f1 > best_f1:
            best_f1, best_acc = f1, acc
            torch.save(model.state_dict(), target)
    print(f"Meilleur modèle : val acc {best_acc:.3f} | val F1 macro {best_f1:.3f}")
    print(f"Temps d'entraînement : {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
