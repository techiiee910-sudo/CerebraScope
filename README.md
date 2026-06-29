---
title: Brain Tumor Detection
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Brain Tumor MRI Classification Platform

An end-to-end Deep Learning and Computer Vision application built to classify brain MRI scans into four distinct categories and automatically generate comprehensive clinical diagnostic reports.

## 🧠 Model & Architecture
* **Core Model:** EfficientNet-B0 (via `timm`) utilized for fine-tuning and state-of-the-art feature extraction.
* **Baseline Comparison:** Reconstructed a custom ResNet18 architecture with an optimized 512-unit head for performance benchmarking.
* **Training Optimization:** Integrated learning rate schedulers (`ReduceLROnPlateau`) and customized `EarlyStopping` loops to ensure highly stable convergence.

## 🚀 Key Features
* **Multi-Class Diagnostic Support:** Successfully classifies scans across **glioma, meningioma, pituitary tumors**, and **no_tumor** conditions.
* **Clinical Report Generation:** An interactive Flask web UI that allows users to upload an MRI scan and instantly download a professionally formatted PDF report containing class probabilities and timestamps via `reportlab`.

## 📁 Repository Structure
* `app.py`: Flask application core running local model inference routes.
* `model.py`: Deep Learning training pipeline featuring data augmentation logic.
* `report.py`: Model evaluation script calculating metrics like Precision, Recall, and F1-Score.

## 🛠️ Setup Instructions

1. Clone the repository:
   ```bash
   git clone [https://github.com/Abhinav1296/brain-tumor-mri-classifier.git](https://github.com/Abhinav1296/brain-tumor-mri-classifier.git)
   cd brain-tumor-mri-classifier
   
2. Install Dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. Run the application:
    ```bash
    python app.py
    ```