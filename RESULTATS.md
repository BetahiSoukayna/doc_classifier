# Journal des expériences (seed = 42), validation

| Expérience | Accuracy | F1 macro | Temps |
|---|---|---|---|
| Baseline, 15 époques (sans pré-redimensionnement) | 0,749 | 0,733 | 48,8 min |
| Tête seule, 5 époques | 0,669 | 0,631 | 0,9 min |
| Fine-tuning, 8 époques | 0,807 | 0,760 | 1,5 min |
| Fine-tuning, 20 époques | 0,845 | 0,820 | 3,6 min |
| Fine-tuning, 20 époques, BatchNorm figée (retenu) | 0,852 | 0,828 | 3,7 min |
