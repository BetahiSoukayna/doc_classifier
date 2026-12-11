"""Chargement des données, split stratifié 70/15/15 et transformations."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # statistiques ImageNet

# Pas d'augmentation au jour 1 : la baseline sert de point de référence
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def make_splits(data_dir, out_file):
    """Crée le split une seule fois, puis le relit aux exécutions suivantes."""
    out_file = Path(out_file)
    if out_file.exists():
        return json.loads(out_file.read_text())

    ds = datasets.ImageFolder(data_dir)
    seen, paths, labels = set(), [], []
    for path, label in ds.samples:
        digest = hashlib.md5(Path(path).read_bytes()).hexdigest()
        if digest in seen:  # doublon exact : on ne le garde qu'une fois
            continue
        seen.add(digest)
        paths.append(Path(path).relative_to(data_dir).as_posix())
        labels.append(label)
    print(f"Doublons exacts retirés : {len(ds.samples) - len(paths)}")

    train_p, rest_p, _, rest_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    val_p, test_p = train_test_split(
        rest_p, test_size=0.50, stratify=rest_y, random_state=SEED)

    splits = {"train": train_p, "val": val_p, "test": test_p}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(splits))
    return splits


def make_loader(data_dir, files, transform, batch_size=32, shuffle=False):
    ds = datasets.ImageFolder(data_dir, transform=transform)
    index = {Path(p).relative_to(data_dir).as_posix(): i
             for i, (p, _) in enumerate(ds.samples)}
    subset = Subset(ds, [index[f] for f in files])
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=2), ds.classes


def class_counts(files):
    return Counter(f.split("/")[0] for f in files)
