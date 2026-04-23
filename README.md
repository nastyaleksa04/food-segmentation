# FoodSegNet: Semantic Segmentation of Food Ingredients

> Multi-architecture benchmark for semantic segmentation of food images — comparing FCN, U-Net, FPN, and UperNet decoders on a remapped food ingredient dataset, with UNet++ (SMP) as the final best model.

---

## Overview

FoodSegNet solves the task of pixel-level food ingredient classification: given a photo of a dish, the model produces a segmentation mask labeling each ingredient region. Original fine-grained classes are remapped into **17 semantic food clusters** (fruits, meat, dairy, seafood, etc.) to improve generalization and handle class imbalance.

**Applications:** automated calorie counting, smart restaurant POS systems, FoodTech inventory automation, dietary assistant apps.

---

## What's Inside

| Section | Description |
|---|---|
| 📦 Dataset | Food segmentation dataset from HuggingFace (`datasets`), loaded with `load_dataset` |
| 🗂️ Class Remapping | 60+ original classes → 17 semantic clusters (e.g. all fruits merged, all leafy vegetables merged) |
| 🔄 Augmentation | `albumentations`: `HorizontalFlip`, `RandomBrightnessContrast`, `ShiftScaleRotate` |
| 🧠 Architecture Search | 4 decoder variants on frozen ResNet34 backbone: FCN, U-Net, FPN, UperNet |
| 📏 Metrics | IoU (excluding background class 0), DiceLoss |
| 🏆 Best Model | UNet++ via `segmentation_models_pytorch` with pretrained encoder |
| 🖼️ Visualization | Side-by-side: input image / predicted mask / ground truth mask |

---

## Class Remapping

Original fine-grained labels are grouped into 17 semantic clusters:

| ID | Cluster |
|---|---|
| 0 | background |
| 1 | sweets & desserts |
| 2 | snacks & fast food |
| 3 | bakery |
| 4 | dairy & eggs |
| 5 | beverages |
| 6 | nuts & legumes |
| 7 | fruits |
| 8 | meat & poultry |
| 9 | processed meats |
| 10 | seafood |
| 11 | staples & grains |
| 12 | tofu & soups |
| 13 | leafy & salad vegetables |
| 14 | other vegetables |
| 15 | mushrooms |
| 16 | sauces & misc |

---

## Architecture Comparison

All custom models share a **frozen ResNet34 backbone** (ImageNet pretrained), with different decoder heads trained from scratch:

```
FCN        — single Conv head on feat4, bilinear upsample to input size
U-Net      — 3× ConvTranspose2d upsampling with skip-free decoder
FPN        — lateral connections across feat1–feat4, top-down feature fusion
UperNet    — Pyramid Pooling Module (PPM) + multi-scale feature aggregation
UNet++     — nested dense skip connections via segmentation_models_pytorch (best)
```

**Why frozen backbone?** With a moderately sized food dataset, freezing prevents overfitting while allowing fast decoder experimentation.

---

## Stack

```
Python                  3.x
PyTorch                 torch, torchvision
segmentation_models_pytorch (SMP)   UNet++, pretrained encoders
albumentations          augmentation pipeline
datasets (HuggingFace)  dataset loading
PyTorch Lightning       training callbacks (EarlyStopping, LR Monitor, Checkpoint)
matplotlib / cv2        visualization
Platform                Google Colab (CUDA)
```

---

## How to Run

**1. Install dependencies**
```bash
pip install torch torchvision segmentation-models-pytorch albumentations \
            datasets pytorch-lightning opencv-python matplotlib tqdm scipy
```

**2. Run the notebook**
```bash
jupyter notebook FoodSegNet.ipynb
```

The dataset is loaded automatically via HuggingFace `datasets`. No manual download required.

---

## Project Structure

```
.
├── FoodSegNet.ipynb
└── README.md
```

---

## Future Work

- **Nutrition estimation** — combine segmentation masks with depth estimation to approximate portion volume → calories via Nutritionix API
- **Instance Segmentation** — upgrade to Mask R-CNN or SOLOv2 to distinguish multiple instances of the same class (e.g. three separate apples)
- **Edge AI** — quantize and export to ONNX / TensorRT for real-time mobile inference
- **Multi-Modal Learning** — incorporate dish text descriptions alongside images for improved recognition

---

*Author: Anastasia Alexandrova · MIPT · 2025*
