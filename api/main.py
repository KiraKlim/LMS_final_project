"""REST API для классификации дронов (FastAPI)."""
import time
import uuid
import shutil
import numpy as np
import joblib
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import logging

from src.config import PROJECT_ROOT
from src.data.features import load_audio, chunk_audio, extract_all_tabular

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Drone Audio Classifier API", version="1.0")

# Загрузка модели при старте
MODEL_PATH = PROJECT_ROOT / "best_model.joblib"
if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


class PredictionResponse(BaseModel):
    is_drone: bool
    probability: float
    latency_ms: float


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict_audio(file: UploadFile = File(...)):
    start_time = time.time()

    # Сохраняем загруженный файл во временную папку
    temp_path = Path(f"temp_{uuid.uuid4().hex}.wav")
    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 1. Загрузка и нарезка
        y = load_audio(temp_path)
        chunks = chunk_audio(y)
        if not chunks:
            raise HTTPException(status_code=400, detail="Audio too short")

        # Берем первый чанк (0.5 сек) для предсказания
        chunk = chunks[0]

        # 2. Извлечение фичей и предсказание
        features = extract_all_tabular(chunk).reshape(1, -1)
        prob = float(model.predict_proba(features)[0, 1])
        is_drone = bool(prob > 0.5)

        latency = (time.time() - start_time) * 1000

        return PredictionResponse(
            is_drone=is_drone,
            probability=prob,
            latency_ms=round(latency, 2)
        )
    finally:
        if temp_path.exists():
            temp_path.unlink()  # Удаляем временный файл