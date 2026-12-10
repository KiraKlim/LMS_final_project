import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def create_dummy_wav():
    """Создает фейковый WAV файл в памяти для теста."""
    sr = 16000
    y = np.random.uniform(-1, 1, int(sr * 0.5)).astype(np.float32)  # 0.5 сек
    buffer = io.BytesIO()
    sf.write(buffer, y, sr, format='WAV')
    buffer.seek(0)
    return buffer


def test_health_check():
    """Проверяет эндпоинт проверки работоспособности."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint():
    """Проверяет эндпоинт предсказания с загруженным файлом."""
    audio_file = create_dummy_wav()
    files = {"file": ("test.wav", audio_file, "audio/wav")}

    response = client.post("/predict", files=files)

    assert response.status_code == 200
    json_data = response.json()
    assert "is_drone" in json_data
    assert "probability" in json_data
    assert "latency_ms" in json_data
    assert isinstance(json_data["is_drone"], bool)