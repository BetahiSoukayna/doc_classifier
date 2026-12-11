# Classification de documents scannés par CNN

Reconnaître le type d'un document (lettre, mémo, formulaire…) à partir de son image, avec MobileNetV2 en transfer learning (PyTorch), exposé par une API FastAPI.

## Données
- **Tobacco3482**, via Kaggle `patrickaudriaz/tobacco3482jpg` ; 3 482 images, 10 classes
- Licence : À COMPLÉTER
- 5 doublons exacts retirés, puis split stratifié 70/15/15 (seed 42)
- Les images et les poids ne sont pas versionnés

## Méthode
1. Baseline : CNN de 3 couches convolutives entraîné de zéro (15 époques)
2. MobileNetV2 pré-entraîné sur ImageNet : tête seule (5 époques, lr 1e-3)
3. Fine-tuning à partir de `features[14]` (20 époques, lr 1e-4, BatchNorm figée)

Entrée 224×224. Augmentation (étapes 2 et 3) : rotation, contraste, flou. Le modèle est choisi sur la validation ; le test n'a servi qu'à l'évaluation finale.

## Résultats (test)
| Modèle | Accuracy | F1 macro |
|---|---|---|
| Baseline | 0.749 | 0.733 |
| MobileNetV2, tête seule |  0.807 | 0.760 |
| MobileNetV2, fine-tuning | 0,852 | 0,838 |

![Matrice de confusion](docs/confusion_matrix.png)

## Analyse des erreurs
- Classes les plus difficiles : Report (23/40 retrouvés) et Note (19/30)
- Report est confondu avec Scientific et Letter (pages de texte dense) ; Note avec Form (papier ligné)
- Certaines erreurs sont faites avec une confiance très élevée : la probabilité n'est pas une garantie

## Limites
- Texte illisible en 224×224 : le modèle s'appuie surtout sur la mise en page
- Documents en anglais issus de l'industrie du tabac : pas de généralisation démontrée à d'autres documents
- Quasi-doublons non détectés ; certaines étiquettes semblent discutables
- Une seule graine et un petit jeu de test (522 images)

## Lancement
Entraînement (GPU, sous Colab) :
```bash
python src/prepare.py DATA data224
python src/train.py --data DATA --out models
python src/train_transfer.py --data data224 --out models --stage head
python src/train_transfer.py --data data224 --out models --stage finetune --epochs 20 --freeze-bn --name ft_20_bn
python src/evaluate.py --data data224 --out models
```
API (copier `ft_20_bn.pt` sous le nom `models/doc_classifier.pt`, avec `models/classes.json`) :
```bash
pip install -r requirements.txt
uvicorn api.main:app
```
Puis ouvrir http://127.0.0.1:8000 : interface web (import d'une image, type probable et probabilités des 10 classes). La documentation de l'API est sur http://127.0.0.1:8000/docs
