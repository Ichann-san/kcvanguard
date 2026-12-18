# NSFW Image Classifier — Project Documentation

## KCVanguard — ResNet50 + Knowledge Distillation

> Binary image classification model (safe/nsfw) built using **ResNet50 Transfer Learning** with a pre-trained **MobileNet V2 NSFW detector** as teacher model for **Knowledge Distillation**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Pipeline Architecture](#pipeline-architecture)
4. [Phase 1 — Dataset Labeling](#phase-1--dataset-labeling)
5. [Phase 2 — Model Training](#phase-2--model-training)
6. [Setup & Installation](#setup--installation)
7. [How to Run](#how-to-run)
8. [File Reference](#file-reference)
9. [Technical Details](#technical-details)
10. [Troubleshooting](#troubleshooting)

---

## Project Overview

### Goal
Classify images as **safe** or **nsfw** using a lightweight ResNet50 student model trained through Knowledge Distillation from a high-accuracy MobileNet V2 teacher model.

### Approach
1. **Teacher Model** (MobileNet V2) auto-labels ~6,800 raw images with 5-category probability scores
2. **Student Model** (ResNet50) learns from both hard labels (binary 0/1) and soft labels (teacher probabilities)
3. Knowledge Distillation transfers the teacher's nuanced understanding to the student

### Key Metrics (Teacher Model)
| Metric | Value |
|--------|-------|
| Teacher Model | MobileNet V2 140×224 |
| Teacher Accuracy | ~92.5% validation |
| Dataset Size | 6,812 images |
| Successfully Classified | 6,798 (99.79%) |
| Safe Images | 4,093 (60.09%) |
| NSFW Images | 2,705 (39.71%) |

---

## Folder Structure

```
kcvanguard/
├── final/                          # Final deliverables
│   ├── code/
│   │   └── fp.ipynb                # Training notebook (PyTorch)
│   └── data/
│       ├── dataset_labels.csv      # Basic labels (no, name, ext, size, status)
│       ├── teacher_soft_labels.csv # Detailed 5-category probabilities
│       ├── labeling_summary.txt    # Labeling statistics report
│       ├── raw.zip                 # Raw dataset (~4.2 GB compressed)
│       └── safe.zip                # Trusted safe images (~3.1 GB compressed)
│
├── data/
│   ├── raw/                        # Raw unlabeled images (6,812 files)
│   └── safe/                       # Trusted manually-labeled safe images (2,444 files)
│
├── mobilenet_v2_140_224/           # Teacher model files
│   ├── saved_model.tflite          # TFLite model (used for inference)
│   ├── saved_model.h5              # Keras H5 model
│   ├── saved_model.pb              # TensorFlow SavedModel
│   ├── class_labels.txt            # Class names: drawings, hentai, neutral, porn, sexy
│   ├── train_results.txt           # Teacher's original training logs
│   └── variables/                  # TF SavedModel variables
│
├── nsfw_detector-1.1.1/            # NSFW detector library (reference)
│   ├── nsfw_detector/
│   │   └── predict.py              # Original TF-based prediction code
│   └── README.md                   # Library documentation
│
├── label_dataset.py                # Phase 1: Basic labeling script
├── generate_soft_labels.py         # Phase 1: Detailed soft labels generator
├── _build_notebook.py              # Helper: Notebook generator script
├── _test_model.py                  # Helper: Quick model inference test
├── _check_nb.py                    # Helper: Notebook structure validator
│
├── dataset_labels.csv              # Output: Basic labels
├── teacher_soft_labels.csv         # Output: Detailed soft labels
└── labeling_summary.txt            # Output: Statistics report
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PIPELINE OVERVIEW                            │
└─────────────────────────────────────────────────────────────────────┘

 PHASE 1: AUTO-LABELING                    PHASE 2: TRAINING
 ─────────────────────                    ──────────────────

 ┌──────────┐    ┌──────────────┐         ┌──────────────────┐
 │ Raw      │───►│ MobileNet V2 │────────►│ teacher_soft_    │
 │ Images   │    │ (Teacher)    │         │ labels.csv       │
 │ 6,812    │    │ TFLite       │         │ 5-cat probs      │
 └──────────┘    └──────────────┘         └────────┬─────────┘
                                                   │
                                                   ▼
                                          ┌──────────────────┐
                                          │ ResNet50 Student  │
                                          │ Knowledge Distill │
                                          │ Hard + Soft Loss  │
                                          └────────┬─────────┘
                                                   │
                                                   ▼
 ┌──────────┐                             ┌──────────────────┐
 │ data/    │────────────────────────────►│ Evaluation        │
 │ safe/    │  Ground Truth               │ Confusion Matrix  │
 │ 2,444    │                             │ ROC-AUC, F1       │
 └──────────┘                             └──────────────────┘
```

---

## Phase 1 — Dataset Labeling

### What it does
Uses the pre-trained MobileNet V2 teacher model to classify every image in `data/raw/` as safe or nsfw, producing two CSV files.

### Scripts
| Script | Purpose | Output |
|--------|---------|--------|
| `label_dataset.py` | Basic labeling (status only) | `dataset_labels.csv` |
| `generate_soft_labels.py` | Detailed 5-category probabilities | `teacher_soft_labels.csv` |

### Runtime
- **Python**: 3.13+ (uses `ai-edge-litert` instead of TensorFlow)
- **Model**: `mobilenet_v2_140_224/saved_model.tflite`
- **Speed**: ~4.6 images/second on CPU
- **Total time**: ~25 minutes for 6,812 images

### Output: dataset_labels.csv
Basic binary labels with file metadata.
```csv
no,name,extension,size(byte),status
1,pic (1),gif,1466368,nsfw
2,pic (1),jpeg,2767,nsfw
3,pic (1),jpg,50057,nsfw
4,pic (1),png,154327,safe
```

### Output: teacher_soft_labels.csv
Detailed 5-category probability scores for Knowledge Distillation.
```csv
filename,drawings,hentai,neutral,porn,sexy,nsfw_score,status
pic (1).gif,0.020086,0.057994,0.019616,0.033736,0.868567,0.960298,nsfw
pic (1).jpeg,0.023367,0.028646,0.034963,0.871897,0.041126,0.941669,nsfw
```

### Classification Logic
- **NSFW** if `hentai + porn + sexy > 0.5` (confidence threshold)
- **Safe** if `drawings + neutral > 0.5`
- **GIF handling**: Extract 3 frames (first, middle, last), classify each, majority vote

### Category Distribution
| Category | Count | Percentage |
|----------|-------|-----------|
| drawings (safe) | 2,473 | 36.38% |
| neutral (safe) | 1,667 | 24.52% |
| porn (nsfw) | 2,160 | 31.77% |
| sexy (nsfw) | 389 | 5.72% |
| hentai (nsfw) | 109 | 1.60% |

---

## Phase 2 — Model Training

### What it does
Trains a ResNet50 student model using Knowledge Distillation from the teacher's soft labels.

### Notebook: `fp.ipynb`
Complete PyTorch training pipeline with 11 code cells:

| Cell | Title | Description |
|------|-------|-------------|
| 1 | **Setup & Config** | Imports, GPU/CPU toggle, hyperparameters |
| 2 | **Load Data** | Read `teacher_soft_labels.csv`, scan raw + safe images |
| 3 | **Data Exploration** | Teacher score distributions, confidence zones |
| 4 | **Dataset & DataLoader** | Custom PyTorch Dataset, augmentation, 80/20 stratified split |
| 5 | **Model Architecture** | ResNet50 (frozen) + custom classification head |
| 6 | **Training** | Knowledge Distillation loop (hard + soft BCE loss) |
| 7 | **Visualization** | Loss/accuracy curves, training summary table |
| 8 | **Evaluation** | Confusion matrix, ROC-AUC, Precision-Recall |
| 9 | **Ground Truth Eval** | Test against `data/safe/` + high-confidence NSFW |
| 10 | **Student vs Teacher** | Compare predictions, agreement analysis, scatter plot |
| 11 | **Inference** | `classify_single_image()` and `classify_batch()` functions |

### Model Architecture
```
ResNet50 (ImageNet pre-trained, FROZEN)
    │
    └──► Global Average Pooling
              │
              └──► Linear(2048, 256) + ReLU
                        │
                        └──► Dropout(0.5)
                                  │
                                  └──► Linear(256, 1) + Sigmoid
                                            │
                                            └──► NSFW probability (0.0 - 1.0)
```

- **Total Parameters**: ~23.6M
- **Trainable (head only)**: ~525K
- **Frozen (ResNet50)**: ~23.1M

### Knowledge Distillation Loss
```
total_loss = α × BCE(hard_label, prediction) + (1-α) × BCE(soft_label, prediction)
```
- `α = 0.7` → 70% weight on hard labels (binary 0/1)
- `1-α = 0.3` → 30% weight on soft labels (teacher probability)
- Soft labels teach nuance: "0.65 nsfw" vs "0.99 nsfw"

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 20 |
| Learning Rate | 1e-4 |
| Optimizer | Adam |
| KD Alpha | 0.7 (hard) / 0.3 (soft) |
| Val Split | 20% (stratified) |
| Augmentation | RandomResizedCrop, HorizontalFlip, Rotation(15°), ColorJitter |

### Data Sources
| Source | Count | Usage |
|--------|-------|-------|
| `data/raw/` | 6,798 valid | Training + Validation (teacher soft labels) |
| `data/safe/` | 2,444 | Ground truth evaluation (trusted safe) |
| High-confidence NSFW | ~2,000+ | Pseudo ground truth (teacher score > 0.9) |

### Output
- `best_student_model.pth` — Trained model weights

---

## Setup & Installation

### Prerequisites
- Python 3.13+ (tested on 3.13.12)
- pip package manager

### Phase 1 Dependencies (Labeling)
```bash
pip install ai-edge-litert Pillow numpy tqdm
```

### Phase 2 Dependencies (Training)
```bash
# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU (CUDA 12.1) — recommended for training
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Additional
pip install scikit-learn matplotlib pandas tqdm Pillow
```

### Why not TensorFlow?
TensorFlow does not support Python 3.13+. The project uses:
- **`ai-edge-litert`** (TFLite runtime) for teacher model inference — lightweight, Python 3.13 compatible
- **PyTorch** for student model training — full Python 3.13 support

---

## How to Run

### Reproduce Phase 1 (Labeling)
```bash
cd kcvanguard

# Step 1: Basic labels
python label_dataset.py

# Step 2: Detailed soft labels
python generate_soft_labels.py
```

### Run Phase 2 (Training)

#### On CPU (slow, ~2-3 hours for 20 epochs)
1. Open `final/code/fp.ipynb`
2. Ensure Cell 1 has `DEVICE = torch.device('cpu')`
3. Run all cells

#### On GPU (recommended, ~15-30 minutes)
1. Copy project to GPU-equipped machine
2. Install PyTorch with CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
3. Open `final/code/fp.ipynb`
4. In Cell 1, change to:
   ```python
   DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   ```
5. Run all cells

> **Note**: The notebook expects `teacher_soft_labels.csv` in `../data/` relative to the notebook. If running from `final/code/`, ensure `final/data/teacher_soft_labels.csv` exists.

---

## File Reference

### Core Scripts

#### `label_dataset.py`
- **Input**: `data/raw/` images + `mobilenet_v2_140_224/saved_model.tflite`
- **Output**: `dataset_labels.csv`, `labeling_summary.txt`
- **Function**: Classify each image as safe/nsfw using simple threshold
- **GIF handling**: 3-frame extraction (first, middle, last) with majority vote

#### `generate_soft_labels.py`
- **Input**: `data/raw/` images + `mobilenet_v2_140_224/saved_model.tflite`
- **Output**: `teacher_soft_labels.csv`
- **Function**: Generate full 5-category probability scores
- **GIF handling**: 3-frame extraction with averaged scores

#### `fp.ipynb`
- **Input**: `teacher_soft_labels.csv`, `data/raw/`, `data/safe/`
- **Output**: `best_student_model.pth`
- **Function**: Full training pipeline with evaluation and inference
- **Framework**: PyTorch (torchvision ResNet50)

### Utility Scripts
| Script | Description |
|--------|-------------|
| `_build_notebook.py` | Generates `fp.ipynb` programmatically (avoids JSON escaping issues) |
| `_test_model.py` | Quick test to verify TFLite model inference works |
| `_check_nb.py` | Validates notebook JSON structure |

---

## Technical Details

### Teacher Model: MobileNet V2
- **Architecture**: MobileNet V2 (alpha=1.4, input=224×224)
- **Training**: Trained on 60GB+ NSFW dataset, 5 epochs
- **Validation Accuracy**: 92.5%
- **Output Classes**: drawings, hentai, neutral, porn, sexy
- **Format Used**: TFLite (`saved_model.tflite`, 24.4 MB)
- **Inference Engine**: `ai-edge-litert` (Google's official TFLite for Python 3.13)

### Student Model: ResNet50
- **Architecture**: ResNet50 (ImageNet pre-trained, frozen) + custom classification head
- **Training**: Knowledge Distillation with α=0.7
- **Loss**: Weighted BCE (hard labels + teacher soft labels)
- **Optimizer**: Adam (lr=1e-4)
- **Framework**: PyTorch

### Data Processing
- **Image Formats**: JPG, JPEG, PNG, GIF, BMP, WebP
- **Normalization**: ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- **Augmentation** (training only): RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter
- **Corrupt Image Handling**: `PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`

---

## Troubleshooting

### "No module named 'tensorflow'"
Expected. This project doesn't use TensorFlow. It uses `ai-edge-litert` for TFLite inference and `PyTorch` for training.

### "No module named 'ai_edge_litert'"
```bash
pip install ai-edge-litert
```

### "No module named 'torch'"
```bash
# CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### "Soft labels CSV not found"
Run the soft labels generator first:
```bash
python generate_soft_labels.py
```

### UnicodeEncodeError on Windows
The labeling scripts handle this automatically with `io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')`. If you see encoding errors in other scripts, add this at the top.

### Notebook paths not working
The notebook uses relative paths. Ensure the folder structure matches:
```
your_folder/
├── code/
│   └── fp.ipynb
└── data/
    ├── raw/           (or raw.zip extracted)
    ├── safe/          (or safe.zip extracted)
    └── teacher_soft_labels.csv
```

---

*Documentation generated on 2026-04-13*
*Project: KCVanguard — NSFW Image Classifier*
