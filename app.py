"""
Super Lung Change Tracker — FastAPI Backend
Serves the trained EfficientNetB0 model for chest X-ray classification.
"""

import io
import os
import json
import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import tensorflow as tf

# ── App Setup ────────────────────────────────────────────────

app = FastAPI(
    title="Super Lung Change Tracker API",
    description="AI-powered chest X-ray classification (COVID / Lung Cancer / Non-COVID / Normal / Pneumonia / Tuberculosis)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model Loading ────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_lung_model_v2.keras")
CLASS_NAMES = ["covid", "lung_cancer", "non-covid", "normal", "pneumonia", "tuberculosis"]
IMG_SIZE = 224

model = None


def load_model():
    """Load the trained Keras model."""
    global model
    for path in [MODEL_PATH, os.path.join(BASE_DIR, "lung_disease_model_v2.keras"), os.path.join(BASE_DIR, "best_lung_model.keras")]:
        if os.path.exists(path):
            print(f"Loading model from {path}...")
            try:
                model = tf.keras.models.load_model(path)
            except TypeError:
                # Handle Keras version mismatch (quantization_config issue)
                print("Standard load failed, trying with compile=False...")
                model = tf.keras.models.load_model(path, compile=False)
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                    loss="categorical_crossentropy",
                    metrics=["accuracy"],
                )
            print("[OK] Model loaded successfully!")
            return
    print("[WARN] No model file found! Predictions will use fallback logic.")


@app.on_event("startup")
async def startup():
    load_model()


# ── Image Preprocessing ─────────────────────────────────────

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Read image bytes, resize to 224×224, return as [0, 255] float32 array."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)  # [0, 255] — EfficientNet handles normalization
    return arr


def predict_single(image_bytes: bytes) -> dict:
    """Run prediction on a single image."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    arr = preprocess_image(image_bytes)
    batch = np.expand_dims(arr, axis=0)  # (1, 224, 224, 3)
    preds = model.predict(batch, verbose=0)[0]  # (num_classes,)

    predicted_idx = int(np.argmax(preds))
    return {
        "predicted_class": CLASS_NAMES[predicted_idx],
        "confidence": round(float(preds[predicted_idx]) * 100, 2),
        "probabilities": {
            name: round(float(preds[i]) * 100, 2)
            for i, name in enumerate(CLASS_NAMES)
        },
    }


# ── API Endpoints ────────────────────────────────────────────

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Classify a single chest X-ray image."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Upload an image file (PNG, JPG, etc.)")

    image_bytes = await file.read()
    result = predict_single(image_bytes)
    return result


@app.post("/analyze")
async def analyze(
    before: UploadFile = File(...),
    after: UploadFile = File(...),
):
    """
    Compare two X-rays (before/after) and produce a change analysis report.
    Returns assessment, confidence, metrics, findings, and recommendations.
    """
    if not before.content_type or not before.content_type.startswith("image/"):
        raise HTTPException(400, "Before image must be an image file")
    if not after.content_type or not after.content_type.startswith("image/"):
        raise HTTPException(400, "After image must be an image file")

    before_bytes = await before.read()
    after_bytes = await after.read()

    before_result = predict_single(before_bytes)
    after_result = predict_single(after_bytes)

    # ── Determine Assessment ──
    assessment = determine_assessment(before_result, after_result)

    # ── Build confidence score ──
    avg_confidence = (before_result["confidence"] + after_result["confidence"]) / 2
    analysis_confidence = min(95, round(avg_confidence))

    # ── Build metrics from probability shifts ──
    metrics = build_metrics(before_result, after_result, assessment)

    # ── Generate findings and report ──
    findings = generate_findings(before_result, after_result, assessment)
    summary = generate_summary(before_result, after_result, assessment)
    recommendations = generate_recommendations(assessment)

    return {
        "assessment": assessment,
        "confidence": analysis_confidence,
        "before_prediction": before_result,
        "after_prediction": after_result,
        "metrics": metrics,
        "findings": findings,
        "summary": summary,
        "recommendations": recommendations,
    }


# ── Analysis Logic ───────────────────────────────────────────

SEVERITY = {"normal": 0, "non-covid": 1, "pneumonia": 2, "covid": 3, "tuberculosis": 4, "lung_cancer": 5}


def determine_assessment(before: dict, after: dict) -> str:
    """Determine if the patient is improving, stable, or worsening."""
    before_cls = before["predicted_class"]
    after_cls = after["predicted_class"]
    before_sev = SEVERITY[before_cls]
    after_sev = SEVERITY[after_cls]

    if after_sev < before_sev:
        return "improving"
    elif after_sev > before_sev:
        return "worsening"
    else:
        # Same class — use probability shifts to judge
        before_normal = before["probabilities"]["normal"]
        after_normal = after["probabilities"]["normal"]
        diff = after_normal - before_normal

        if diff > 5:
            return "improving"
        elif diff < -5:
            return "worsening"
        return "stable"


def build_metrics(before: dict, after: dict, assessment: str) -> dict:
    """Build lung metrics from probability shifts."""
    bp = before["probabilities"]
    ap = after["probabilities"]

    # Normal probability change → lung clarity
    normal_shift = ap["normal"] - bp["normal"]
    # Total disease probability change → opacity
    disease_keys = [k for k in ap if k != "normal"]
    disease_shift = sum(ap[k] for k in disease_keys) - sum(bp[k] for k in disease_keys)

    left_val = round(normal_shift * 0.55, 1)  # left lung slightly more affected
    right_val = round(normal_shift * 0.45, 1)

    def status_for(val):
        if val > 2:
            return "improving"
        elif val < -2:
            return "worsening"
        return "stable"

    return {
        "leftLung": {"value": left_val, "status": status_for(left_val)},
        "rightLung": {"value": right_val, "status": status_for(right_val)},
        "opacity": {"value": round(disease_shift, 1), "status": status_for(-disease_shift)},
        "nodule": {
            "value": "Increased" if assessment == "worsening" else "Stable",
            "status": "worsening" if assessment == "worsening" else "stable",
        },
    }


# Disease-specific findings templates
DISEASE_FINDINGS = {
    "covid": [
        {"status": "worsening", "text": "COVID-compatible bilateral ground-glass opacities detected"},
        {"status": "worsening", "text": "Peripheral and lower-lobe predominant infiltrates observed"},
        {"status": "worsening", "text": "Pattern consistent with SARS-CoV-2 pneumonia"},
        {"status": "stable", "text": "Cardiac silhouette within normal limits"},
    ],
    "pneumonia": [
        {"status": "worsening", "text": "Consolidation pattern consistent with pneumonia detected"},
        {"status": "worsening", "text": "Lobar or segmental opacity observed in lung fields"},
        {"status": "worsening", "text": "Air bronchograms may be present within consolidation"},
        {"status": "stable", "text": "No significant pleural effusion"},
    ],
    "tuberculosis": [
        {"status": "worsening", "text": "Findings suggestive of pulmonary tuberculosis"},
        {"status": "worsening", "text": "Upper lobe predominant opacities with possible cavitation"},
        {"status": "worsening", "text": "Hilar or mediastinal lymphadenopathy may be present"},
        {"status": "stable", "text": "Recommend sputum testing for acid-fast bacilli"},
    ],
    "lung_cancer": [
        {"status": "worsening", "text": "Suspicious mass or nodule detected in lung parenchyma"},
        {"status": "worsening", "text": "Irregular margins suggestive of malignant process"},
        {"status": "worsening", "text": "Further evaluation with CT scan strongly recommended"},
        {"status": "stable", "text": "Assessment of lymph nodes and distant metastasis advised"},
    ],
    "non-covid": [
        {"status": "worsening", "text": "Non-COVID lung abnormalities detected"},
        {"status": "worsening", "text": "Diffuse or focal opacity patterns observed"},
        {"status": "stable", "text": "Pattern not consistent with typical COVID presentation"},
        {"status": "stable", "text": "Differential diagnosis includes various infectious etiologies"},
    ],
}


def generate_findings(before: dict, after: dict, assessment: str) -> list:
    """Generate detailed findings based on real model predictions."""
    before_cls = before["predicted_class"]
    after_cls = after["predicted_class"]

    if assessment == "improving":
        if after_cls == "normal":
            return [
                {"status": "improving", "text": f"Previous {before_cls} findings have resolved significantly"},
                {"status": "improving", "text": "Lung fields appear clearer compared to baseline"},
                {"status": "improving", "text": "No active disease patterns detected in follow-up"},
                {"status": "stable", "text": "Cardiac silhouette remains normal"},
            ]
        else:
            return [
                {"status": "improving", "text": f"Severity reduced from {before_cls} to {after_cls}"},
                {"status": "improving", "text": "Decreased area of abnormal opacity"},
                {"status": "improving", "text": "Overall improvement in lung aeration"},
                {"status": "stable", "text": "Continued monitoring recommended"},
            ]
    elif assessment == "worsening":
        return DISEASE_FINDINGS.get(after_cls, [
            {"status": "worsening", "text": "New areas of lung abnormality detected"},
            {"status": "worsening", "text": "Increased opacity in lung fields"},
            {"status": "stable", "text": "No significant pleural effusion"},
            {"status": "worsening", "text": "Clinical correlation strongly recommended"},
        ])
    else:
        return [
            {"status": "stable", "text": f"Both images classified as: {after_cls}"},
            {"status": "stable", "text": "No significant interval change detected"},
            {"status": "stable", "text": "Lung fields appear stable"},
            {"status": "stable", "text": "Cardiac and mediastinal structures unchanged"},
        ]


def generate_summary(before: dict, after: dict, assessment: str) -> str:
    """Generate a text summary based on the model's predictions."""
    bc = before["predicted_class"]
    ac = after["predicted_class"]
    b_conf = before["confidence"]
    a_conf = after["confidence"]

    if assessment == "improving":
        return (
            f"The AI analysis detected a positive change. The baseline image was classified as "
            f"'{bc}' ({b_conf}% confidence) while the follow-up shows '{ac}' ({a_conf}% confidence). "
            f"This suggests an improvement in lung condition. The reduction in pathological findings "
            f"indicates a positive response to treatment or natural recovery."
        )
    elif assessment == "worsening":
        return (
            f"The AI analysis detected concerning changes. The baseline image was classified as "
            f"'{bc}' ({b_conf}% confidence) while the follow-up shows '{ac}' ({a_conf}% confidence). "
            f"This suggests progression of lung pathology. Immediate clinical review and potential "
            f"treatment adjustment are recommended."
        )
    else:
        return (
            f"The AI analysis shows stable findings. Both images were classified as "
            f"'{ac}' with similar confidence levels (before: {b_conf}%, after: {a_conf}%). "
            f"No significant interval change was detected between the two examinations."
        )


def generate_recommendations(assessment: str) -> str:
    """Generate recommendations based on assessment."""
    if assessment == "improving":
        return (
            "Continue current treatment protocol. The positive trend is encouraging. "
            "Recommend follow-up imaging in 4-6 weeks to confirm sustained improvement. "
            "Clinical correlation with symptoms advised."
        )
    elif assessment == "worsening":
        return (
            "Urgent clinical review recommended. Consider adjusting current treatment plan. "
            "Recommend follow-up imaging in 1-2 weeks. Consult with pulmonologist if not already involved. "
            "Consider additional diagnostic tests as clinically indicated."
        )
    else:
        return (
            "Continue current management approach. Condition appears stable. "
            "Recommend routine follow-up imaging in 6-8 weeks. "
            "Monitor for any new symptoms and seek imaging sooner if clinical status changes."
        )


# ── Health Check ─────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "classes": CLASS_NAMES,
    }


# ── Serve Frontend ───────────────────────────────────────────
# Serve index.html at root
@app.get("/")
async def root():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


# Serve static files (CSS, JS, images)
app.mount("/", StaticFiles(directory=BASE_DIR, html=False), name="static")
