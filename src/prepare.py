"""Redimensionne les images une seule fois (224x224) pour accélérer l'entraînement."""
import sys
from pathlib import Path

from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
files = [f for f in src.glob("*/*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}]
for f in files:
    out = dst / f.relative_to(src)  # mêmes noms : splits.json reste valable
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR).save(out, quality=95)
print(f"{len(files)} images préparées dans {dst}")
