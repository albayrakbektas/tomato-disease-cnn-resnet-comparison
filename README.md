# Tomato Leaf Disease Classification (Baseline CNN vs ResNet50 Transfer)

This repository contains the code, experiments, and outputs for a multi-class tomato leaf disease classification study using a public image dataset. Two models are compared under a consistent protocol:

- **Baseline CNN** (trained from scratch)
- **ResNet50 Transfer Learning** (ImageNet-pretrained backbone + task-specific head)

The project also produces reproducible figures and file outputs intended to be included in the dissertation (e.g., accuracy/loss curves, confusion matrices, and dataset EDA visuals).

---

## Project Overview

**Task:** 10-class image classification (9 disease categories + 1 healthy)  
**Input size:** 224×224 RGB  
**Split:** Train / Validation / Test (fixed split used across models)  
**Metrics:** Accuracy + class-wise Precision/Recall/F1 + confusion matrix

---

## Repository Structure

