# FastAPI inference service for plant health model
# Uses the saved Keras model (plant_health_model.keras) and exposes a /predict endpoint.

import io
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf

MODEL_PATH = Path(__file__).parent / "plant_health_model.keras"
PLANT_MODEL_PATH = Path(__file__).parent / "plant_detector_model.keras"
IMG_SIZE = 224

app = FastAPI(title="Plant Health Detector API", version="1.0.0")

# Allow browser apps from any origin (tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded model container
_model: Optional[tf.keras.Model] = None
_plant_model: Optional[tf.keras.Model] = None

def load_model() -> tf.keras.Model:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model file not found at {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model

def load_plant_model() -> tf.keras.Model:
    global _plant_model
    if _plant_model is None:
        if not PLANT_MODEL_PATH.exists():
            raise RuntimeError(f"Plant model file not found at {PLANT_MODEL_PATH}")
        _plant_model = tf.keras.models.load_model(PLANT_MODEL_PATH)
    return _plant_model

def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32")
    # Use same preprocessing as training (MobileNetV2)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, 0)

@app.get("/")
async def root():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # Check if the image is a plant/leaf
    plant_model = load_plant_model()
    plant_batch = preprocess(img)
    plant_prob = float(plant_model.predict(plant_batch, verbose=0)[0][0])
    if plant_prob <= 0.5:
        return {"error": "The uploaded image is not a plant or leaf."}

    # Proceed with health detection
    model = load_model()
    batch = preprocess(img)
    prob = float(model.predict(batch, verbose=0)[0][0])
    label = "unhealthy" if prob > 0.5 else "healthy"
    return {"prob_unhealthy": prob, "label": label}

# Optional: run with `python api_server.py` for local dev
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
