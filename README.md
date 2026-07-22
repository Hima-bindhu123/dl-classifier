# Deep Learning Image Classifier — CNN with Transfer Learning (PyTorch)

## Project Overview
A convolutional neural network (CNN) trained to classify handwritten digit images using a **2-phase transfer learning** strategy:

- **Phase 1** — Freeze the backbone, train only the classification head (8 epochs)
- **Phase 2** — Unfreeze all layers, fine-tune end-to-end with a lower learning rate (12 epochs)

**Result: 100% validation accuracy | Macro F1: 1.00**

---

## Architecture

```
Input (1×8×8)
    └── Backbone (Feature Extractor)
            ├── Conv2d(1→32) + BN + ReLU
            ├── Conv2d(32→32) + BN + ReLU + MaxPool + Dropout
            ├── Conv2d(32→64) + BN + ReLU
            └── Conv2d(64→64) + BN + ReLU + MaxPool + Dropout
    └── Head (Classifier)
            ├── Flatten → Dense(256→128) → ReLU → Dropout(0.3)
            ├── Dense(128→64) → ReLU → Dropout(0.2)
            └── Dense(64→5)

Total parameters: 106,853
```

---

## Repository Structure

```
dl_classifier/
├── dl_classifier_notebook.py   # Full training notebook (12 cells)
├── inference.py                # Inference script with CLI
├── saved_model/
│   └── best_model.pth          # Saved PyTorch model checkpoint
├── plots/
│   ├── 01_training_curves.png  # Loss, accuracy, LR schedule
│   ├── 02_confusion_matrix.png # Confusion matrix (val set)
│   ├── 03_per_class_metrics.png# Precision/Recall/F1 per class
│   ├── 04_predictions.png      # Sample images + predictions
│   └── 05_phase_comparison.png # Phase 1 vs Phase 2 accuracy
├── metrics_summary.json        # Final metrics
├── training_history.json       # Per-epoch training history
├── DL_Classifier_Report.docx   # Full project report
└── README.md                   # This file
```

---

## Environment Setup

### Requirements
- Python 3.8+
- PyTorch 2.0+

### Step 1 — Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### Step 2 — Install dependencies
```bash
pip install torch torchvision scikit-learn numpy matplotlib seaborn
```

---

## How to Run

### Train the model
```bash
python dl_classifier_notebook.py
```
This trains the CNN for 20 epochs (8 head-only + 12 fine-tuning), saves the best model to `saved_model/best_model.pth`, and generates all 5 plots.

### Run inference
```bash
# Single prediction (class 'zero')
python inference.py --class 0

# Test one sample from each class
python inference.py --all

# Use custom model path
python inference.py --all --model saved_model/best_model.pth
```

---

## Results Summary

| Metric | Value |
|---|---|
| Best Val Accuracy | **100.00%** |
| Phase 1 Best Val Acc | 91.16% (head-only) |
| Phase 2 Best Val Acc | **100.00%** (fine-tuned) |
| Macro Precision | 100.00% |
| Macro Recall | 100.00% |
| Macro F1 | **1.00** |
| Total Parameters | 106,853 |
| Epochs | 8 (Phase 1) + 12 (Phase 2) = 20 total |

### Per-Class Results

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| zero | 1.00 | 1.00 | 1.00 | 36 |
| one | 1.00 | 1.00 | 1.00 | 37 |
| two | 1.00 | 1.00 | 1.00 | 35 |
| three | 1.00 | 1.00 | 1.00 | 37 |
| four | 1.00 | 1.00 | 1.00 | 36 |

---

## Key Techniques

| Technique | Details |
|---|---|
| Transfer Learning | 2-phase: head-only then full fine-tune |
| Data Augmentation | Random flip + Gaussian noise |
| Optimizer | Adam (Phase 1) / AdamW (Phase 2) |
| LR Schedule | StepLR (Phase 1) / CosineAnnealingLR (Phase 2) |
| Regularization | BatchNorm + Dropout2d + Dropout + Weight Decay |
| Loss Function | CrossEntropyLoss with label smoothing (0.1) |

---

## GitHub Repository

```bash
git init
git add .
git commit -m "Deep Learning CNN Classifier with Transfer Learning"
git remote add origin https://github.com/Hima-bindhu123/dl-classifier.git
git push -u origin main
```
