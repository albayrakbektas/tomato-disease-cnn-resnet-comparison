# Dissertation Experiment Notes (FINAL)

This `notes.md` records the **final** experimental outputs used for Chapter 4 (Findings/Analysis/Discussion) and for aligning the Abstract/Conclusion metrics.

## 1) Dataset

- Source: PlantVillage-derived tomato leaf dataset (segmented single-leaf RGB images)
- Classes: **10** (balanced)
- Images per class (raw dataset statement): **~1000 images per class** (~10,000 total)

### Class list (folder names)

1. `Tomato___Bacterial_spot`  
2. `Tomato___Early_blight`  
3. `Tomato___Late_blight`  
4. `Tomato___Leaf_Mold`  
5. `Tomato___Septoria_leaf_spot`  
6. `Tomato___Spider_mites Two-spotted_spider_mite`  
7. `Tomato___Target_Spot`  
8. `Tomato___Tomato_Yellow_Leaf_Curl_Virus`  
9. `Tomato___Tomato_mosaic_virus`  
10. `Tomato___healthy`

## 2) Preprocessing & Split (processed dataset)

- Image size: **224 × 224**
- Train/Val/Test split: **70% / 15% / 15%**
- Processed directory structure:
  - `data/processed/train` → **7000 images**
  - `data/processed/val` → **1500 images**
  - `data/processed/test` → **1500 images**
- Test set is balanced: **150 images per class** (support=150 each)

Class index mapping (Keras):
```text
{'Tomato___Bacterial_spot': 0, 'Tomato___Early_blight': 1, 'Tomato___Late_blight': 2,
 'Tomato___Leaf_Mold': 3, 'Tomato___Septoria_leaf_spot': 4,
 'Tomato___Spider_mites Two-spotted_spider_mite': 5, 'Tomato___Target_Spot': 6,
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 7, 'Tomato___Tomato_mosaic_virus': 8,
 'Tomato___healthy': 9}
```

## 3) Model A — Baseline CNN (custom)

### Training run
- Script: `code/train_baseline_cnn.py`
- Epochs: up to **20** with checkpointing + restore best weights (best epoch restored: **16**)

### Architecture summary
- Sequential CNN with 3 conv blocks + dense head
- Total params: **11,170,250** (trainable: 11,170,250; non-trainable: 0)

### Test results (FINAL)
- **Test accuracy:** 0.7373  
- **Test loss:** 1.0729  

Classification report (test set; support=150 each):
```text
                                               precision    recall  f1-score   support
                      Tomato___Bacterial_spot       0.94      0.74      0.83       150
                        Tomato___Early_blight       0.68      0.65      0.66       150
                         Tomato___Late_blight       0.88      0.75      0.81       150
                           Tomato___Leaf_Mold       0.87      0.91      0.89       150
                  Tomato___Septoria_leaf_spot       0.67      0.74      0.70       150
Tomato___Spider_mites Two-spotted_spider_mite       0.85      0.51      0.64       150
                         Tomato___Target_Spot       0.61      0.30      0.40       150
       Tomato___Tomato_Yellow_Leaf_Curl_Virus       0.98      0.91      0.94       150
                 Tomato___Tomato_mosaic_virus       0.95      0.88      0.91       150
                             Tomato___healthy       0.43      0.99      0.60       150

                                     accuracy                           0.74      1500
                                    macro avg       0.79      0.74      0.74      1500
                                 weighted avg       0.79      0.74      0.74      1500
```

Confusion matrix (rows=true, cols=pred):
```text
[[111  15   1   2   9   0  10   2   0   0]
 [  1  97   7   3  24   0   2   0   1  15]
 [  1  21 112   1   5   1   6   0   0   3]
 [  0   2   3 137   3   1   1   1   1   1]
 [  0   3   5  10 111   1   3   0   1  16]
 [  0   2   0   0   0  76   4   0   3  65]
 [  0   1   0   0   1   3  45   0   1  99]
 [  5   1   0   0   2   5   1 136   0   0]
 [  0   0   0   4  10   2   1   0 132   1]
 [  0   0   0   0   0   0   1   0   0 149]]
```

Figures (generated):
- `figures/baseline_cnn_acc.png`
- `figures/baseline_cnn_loss.png`
- `figures/baseline_cnn_confusion_matrix.png`

Model checkpoint:
- `models/baseline_cnn/baseline_best.h5`

## 4) Model B — ResNet50 Transfer Learning (frozen backbone)

### Training run
- Script: `code/train_resnet_transfer.py`
- Epochs: up to **10** with checkpointing + restore best weights (best epoch restored: **10**)

### Architecture summary
- ResNet50 backbone (ImageNet pretrained), `include_top=False`, **frozen**
- Head: GlobalAveragePooling2D → Dropout → Dense(10, softmax)
- Total params: **23,608,202**
  - Trainable: **20,490**
  - Non-trainable: **23,587,712**

### Test results (FINAL)
- **Test accuracy:** 0.8013  
- **Test loss:** 0.6569  

Classification report (test set; support=150 each):
```text
                                               precision    recall  f1-score   support
                      Tomato___Bacterial_spot       0.88      0.76      0.82       150
                        Tomato___Early_blight       0.72      0.57      0.64       150
                         Tomato___Late_blight       0.86      0.73      0.79       150
                           Tomato___Leaf_Mold       0.88      0.85      0.87       150
                  Tomato___Septoria_leaf_spot       0.70      0.71      0.70       150
Tomato___Spider_mites Two-spotted_spider_mite       0.78      0.86      0.82       150
                         Tomato___Target_Spot       0.70      0.73      0.71       150
       Tomato___Tomato_Yellow_Leaf_Curl_Virus       1.00      0.92      0.96       150
                 Tomato___Tomato_mosaic_virus       0.79      0.95      0.87       150
                             Tomato___healthy       0.74      0.93      0.82       150

                                     accuracy                           0.80      1500
                                    macro avg       0.81      0.80      0.80      1500
                                 weighted avg       0.81      0.80      0.80      1500
```

Confusion matrix (rows=true, cols=pred):
```text
[[114   4   1   1  16   1   5   0   3   5]
 [  6  86   7   4  18   4  15   0   5   5]
 [  0  13 110   6   3   2   5   0   8   3]
 [  2   1   5 128   5   5   2   0   1   1]
 [  4  12   3   4 106   2   7   0  10   2]
 [  0   0   0   0   0 129   3   0   7  11]
 [  2   2   0   0   1  13 109   0   1  22]
 [  1   0   0   1   1   7   0 138   1   1]
 [  0   1   2   1   2   1   0   0 143   0]
 [  0   0   0   0   0   1   9   0   1 139]]
```

Figures (generated):
- `figures/resnet_transfer_acc.png`
- `figures/resnet_transfer_loss.png`
- `figures/resnet_transfer_confusion_matrix.png`

Model checkpoint:
- `models/resnet_transfer/resnet_best.h5`

## 5) Headline comparison (FINAL)

- Baseline CNN: accuracy **0.7373**, macro F1 **0.74**
- ResNet50 transfer: accuracy **0.8013**, macro F1 **0.80**
- Accuracy improvement (absolute): **+0.0640** (6.40 percentage points)

These values should be used consistently in:
- Chapter 4 (Tables/Figures)
- Abstract (summary metrics)
- Chapter 5 (conclusion and RQ mapping)
