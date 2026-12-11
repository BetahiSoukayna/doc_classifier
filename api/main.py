"""API et interface web de classification de documents. Lancement : uvicorn api.main:app"""
import io
import json
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from torch import nn
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
MAX_BYTES = 10 * 1024 * 1024

classes = json.loads((MODELS / "classes.json").read_text())

model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model.load_state_dict(torch.load(MODELS / "doc_classifier.pt", map_location="cpu"))
model.eval()

normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Classification de documents")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux (10 Mo maximum)")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Ce fichier n'est pas une image lisible")
    # même redimensionnement que prepare.py
    x = normalize(image.resize((224, 224), Image.BILINEAR)).unsqueeze(0)
    with torch.no_grad():
        prob = model(x).softmax(1)[0]
    ranked = sorted(zip(classes, prob.tolist()), key=lambda t: -t[1])
    return {
        "classe": ranked[0][0],
        "probabilite": round(ranked[0][1], 4),
        "probabilites": [{"classe": c, "probabilite": round(p, 4)} for c, p in ranked],
    }