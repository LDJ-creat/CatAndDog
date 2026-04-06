import io
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import tensorflow as tf


IMG_SIZE = int(os.getenv("IMG_SIZE", "224"))
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "best_finetune.keras")))

app = FastAPI(title="CatDog Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


def load_model_once() -> tf.keras.Model:
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
    return model


def preprocess_image(raw_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc

    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


@app.on_event("startup")
def startup_event() -> None:
    load_model_once()


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "model_path": str(MODEL_PATH)})


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        x = preprocess_image(raw)
        m = load_model_once()
        prob = float(m.predict(x, verbose=0)[0][0])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    label = "Dog" if prob >= 0.5 else "Cat"
    return JSONResponse(
        {
            "label": label,
            "dog_probability": round(prob, 6),
            "cat_probability": round(1.0 - prob, 6),
        }
    )
