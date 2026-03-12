# Super Lung Change Tracker

## AI-Powered Chest X-Ray Analysis Platform

A web application that uses deep learning to classify chest X-ray images across **6 lung disease categories** and track changes between scans over time. Built with **EfficientNetB0** (transfer learning), **FastAPI** backend, and a modern responsive frontend.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Model Architecture](#model-architecture)
6. [Dataset](#dataset)
7. [API Reference](#api-reference)
8. [Setup & Installation](#setup--installation)
9. [Docker Deployment](#docker-deployment)
10. [Hugging Face Spaces Deployment](#hugging-face-spaces-deployment)
11. [Screenshots](#screenshots)

---

## Overview

Super Lung Change Tracker is a medical imaging analysis tool that:
- **Classifies** chest X-rays into 6 categories: COVID, Lung Cancer, Non-COVID, Normal, Pneumonia, and Tuberculosis
- **Compares** two X-rays (before/after) to track disease progression or recovery
- **Generates** detailed analysis reports with assessment, confidence scores, metrics, findings, and recommendations

> **Disclaimer:** This tool is for research and educational purposes only. Not intended for clinical diagnosis.

---

## Features

| Feature | Description |
|---------|-------------|
| **6-Class Classification** | COVID, Lung Cancer, Non-COVID, Normal, Pneumonia, Tuberculosis |
| **Change Tracking** | Compare before/after X-rays to detect improvement, stability, or worsening |
| **Detailed Reports** | Auto-generated findings, summary, and clinical recommendations |
| **Metrics Dashboard** | Left lung, right lung, opacity reduction, and nodule activity metrics |
| **Image Comparison** | Side-by-side, overlay, and heatmap view modes |
| **Export Reports** | Download analysis reports for records |
| **REST API** | Full API with Swagger documentation at `/docs` |
| **Docker Ready** | One-command deployment with Docker |

---

## Tech Stack

### Backend
| Technology | Version | Purpose |
|-----------|---------|---------|
| Python | 3.13 | Runtime |
| TensorFlow | 2.20.0 | Deep learning framework |
| Keras | Bundled with TF | Model building & training |
| FastAPI | ≥0.104.0 | REST API framework |
| Uvicorn | ≥0.24.0 | ASGI server |
| Pillow | ≥10.0.0 | Image processing |
| NumPy | ≥1.24.0 | Numerical operations |

### Frontend
| Technology | Purpose |
|-----------|---------|
| HTML5 | Page structure |
| CSS3 | Styling (glassmorphism, dark theme, animations) |
| Vanilla JavaScript | Logic, API calls, DOM manipulation |

### Deployment
| Technology | Purpose |
|-----------|---------|
| Docker | Containerization |
| Hugging Face Spaces | Cloud hosting (free tier) |

---

## Project Structure

```
Mini project/
│
├── app.py                      # FastAPI backend (API + model inference)
├── index.html                  # Frontend HTML
├── styles.css                  # Frontend CSS (dark theme, animations)
├── app.js                      # Frontend JavaScript (API calls, UI logic)
│
├── best_lung_model_v2.keras    # Trained model (6-class, ~33MB)
├── model_info_v2.json          # Model metadata (classes, accuracy, config)
│
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker build configuration
├── .dockerignore               # Files excluded from Docker image
│
├── train_multi_disease.ipynb   # Training notebook (6-class model)
├── train_model.ipynb           # Original training notebook (3-class)
│
├── covid/                      # Dataset: COVID X-rays (792 images)
├── non-covid/                  # Dataset: Non-COVID X-rays (800 images)
├── normal/                     # Dataset: Normal X-rays (809 images)
├── Pnemonia/                   # Dataset: Pneumonia X-rays (500 images)
├── TB/                         # Dataset: Tuberculosis X-rays (450 images)
└── Lung Cancer/                # Dataset: Lung Cancer images (1,643 images)
    ├── Data/
    │   ├── train/
    │   ├── test/
    │   └── valid/
    └── Test cases/
```

---

## Model Architecture

### Base Model
**EfficientNetB0** with ImageNet pre-trained weights (transfer learning).

### Classification Head
```
EfficientNetB0 (frozen/fine-tuned)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization → Dropout(0.4)
    ↓
Dense(256, ReLU)
    ↓
BatchNormalization → Dropout(0.3)
    ↓
Dense(128, ReLU) → Dropout(0.2)
    ↓
Dense(6, Softmax)  →  [covid, lung_cancer, non-covid, normal, pneumonia, tuberculosis]
```

### Training Strategy

| Phase | Description | Epochs | Learning Rate |
|-------|-------------|--------|---------------|
| **Phase 1** | Transfer learning (base frozen) | 15 | 1e-3 |
| **Phase 2** | Fine-tuning (top 30 layers unfrozen) | 15 | 1e-5 |

### Training Features
- **Class balancing** via oversampling (after train/test split to prevent data leakage)
- **Data augmentation**: rotation, shifts, zoom, flip, brightness
- **Callbacks**: ModelCheckpoint, EarlyStopping (patience=5), ReduceLROnPlateau
- **Input**: 224×224 RGB images in [0, 255] range (EfficientNet handles normalization internally)

### Performance

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 86.49% |
| **Test Loss** | 0.2771 |
| **Total Images** | 4,994 |
| **Train (after balancing)** | 7,884 |
| **Test** | 999 |

---

## Dataset

| Class | Images | Source |
|-------|--------|-------|
| COVID | 792 | Chest X-ray dataset |
| Non-COVID | 800 | Chest X-ray dataset |
| Normal | 809 | Chest X-ray dataset |
| Pneumonia | 500 | Chest X-ray dataset |
| Tuberculosis | 450 | Chest X-ray dataset |
| Lung Cancer | 1,643 | CT scan slices (adenocarcinoma, squamous cell, large cell, benign, malignant) |
| **Total** | **4,994** | |

---

## API Reference

### `GET /health`
Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "classes": ["covid", "lung_cancer", "non-covid", "normal", "pneumonia", "tuberculosis"]
}
```

### `POST /predict`
Classify a single chest X-ray image.

**Request:** `multipart/form-data` with field `file` (image)

**Response:**
```json
{
  "predicted_class": "covid",
  "confidence": 95.94,
  "probabilities": {
    "covid": 95.94,
    "lung_cancer": 0.12,
    "non-covid": 2.31,
    "normal": 0.89,
    "pneumonia": 0.52,
    "tuberculosis": 0.22
  }
}
```

### `POST /analyze`
Compare two X-rays (before/after) and generate a change analysis report.

**Request:** `multipart/form-data` with fields `before` and `after` (images)

**Response:**
```json
{
  "assessment": "improving",
  "confidence": 93,
  "before_prediction": { "predicted_class": "covid", "confidence": 95.94, "probabilities": {...} },
  "after_prediction": { "predicted_class": "normal", "confidence": 90.50, "probabilities": {...} },
  "metrics": {
    "leftLung": { "value": 50.0, "status": "improving" },
    "rightLung": { "value": 41.0, "status": "improving" },
    "opacity": { "value": -90.0, "status": "improving" },
    "nodule": { "value": "Stable", "status": "stable" }
  },
  "findings": [
    { "status": "improving", "text": "Previous covid findings have resolved significantly" },
    { "status": "improving", "text": "Lung fields appear clearer compared to baseline" }
  ],
  "summary": "The AI analysis detected a positive change...",
  "recommendations": "Continue current treatment protocol..."
}
```

### `GET /`
Serves the frontend application.

### `GET /docs`
Interactive Swagger UI API documentation.

---

## Setup & Installation

### Prerequisites
- Python 3.10+ (recommended: 3.13)
- pip

### Local Setup

```bash
# 1. Clone or navigate to the project
cd "Mini project"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn app:app --host 0.0.0.0 --port 8090

# 4. Open in browser
# http://localhost:8090
```

### Verify Installation
```bash
# Check health
curl http://localhost:8090/health

# Check API docs
# Open http://localhost:8090/docs
```

---

## Docker Deployment

### Build & Run

```bash
# Build the image
docker build -t lung-tracker .

# Run the container
docker run -d --name lung-app -p 7860:7860 lung-tracker

# Access the app
# http://localhost:7860

# View logs
docker logs lung-app

# Stop and remove
docker stop lung-app && docker rm lung-app
```

### Docker Image Details
- **Base Image:** python:3.13-slim
- **Image Size:** ~2.5 GB (includes TensorFlow + model)
- **Exposed Port:** 7860

---

## Hugging Face Spaces Deployment

1. **Create a new Space** on [huggingface.co](https://huggingface.co/new-space)
   - Select **Docker** as the SDK
   - Choose **CPU basic** (free tier)

2. **Upload these files** to the Space repository:
   - `app.py`
   - `index.html`
   - `styles.css`
   - `app.js`
   - `best_lung_model_v2.keras`
   - `model_info_v2.json`
   - `requirements.txt`
   - `Dockerfile`

3. **Push and deploy** — Hugging Face will auto-build and give you a public URL.

---

## Screenshots

### Home Page
Upload before/after X-ray images for comparison analysis.

### Analysis Results
- **Assessment Card**: Shows IMPROVING / STABLE / WORSENING with confidence score
- **Image Comparison**: Side-by-side view of before/after X-rays
- **Metrics Dashboard**: Left lung, right lung, opacity reduction, nodule activity
- **Detailed Report**: Summary, key findings, and clinical recommendations

### Swagger API Documentation
Interactive API documentation available at `/docs` endpoint.

---

## Disease Severity Scoring

The system uses a severity scale to determine assessment:

```
normal (0) → non-covid (1) → pneumonia (2) → covid (3) → tuberculosis (4) → lung_cancer (5)
```

- **Before severity > After severity** → IMPROVING
- **Before severity < After severity** → WORSENING
- **Same severity** → Uses probability shifts to determine STABLE / slight IMPROVING or WORSENING

---

## Key Design Decisions

1. **EfficientNetB0 over larger models** — Best accuracy-to-size ratio for deployment on free-tier platforms
2. **FastAPI over Flask** — Async support, auto-generated docs, better performance
3. **No manual [0,1] normalization** — EfficientNet has built-in preprocessing, keeping images in [0, 255]
4. **Oversampling after split** — Prevents data leakage that inflates test accuracy
5. **Two-phase training** — Phase 1 trains the head quickly; Phase 2 fine-tunes for domain-specific features
6. **Docker for deployment** — Ensures consistent environment across platforms

---

## License

This project is for educational and research purposes only.

---

## Authors

Built as a Mini Project for Lung Disease Detection using Deep Learning.
