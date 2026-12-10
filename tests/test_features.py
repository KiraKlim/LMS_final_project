import numpy as np
import pytest
from src.data.features import extract_all_tabular, chunk_audio


def test_extract_features_shape():
    """Проверяет, что из аудио-сигнала извлекается правильное количество признаков."""
    # Генерируем фейковый звук (1 секунда, 16 кГц)
    sr = 16000
    y = np.random.uniform(-1, 1, sr).astype(np.float32)

    features = extract_all_tabular(y, sr=sr)

    # 20 MFCC mean + 20 MFCC std + 4 спектральных = 44
    assert features.shape == (44,), "Размер вектора признаков должен быть 44"
    assert not np.isnan(features).any(), "Признаки не должны содержать NaN"


def test_chunk_audio():
    """Проверяет нарезку аудио на чанки по 0.5 сек."""
    sr = 16000
    y = np.zeros(sr * 2)  # 2 секунды тишины
    chunks = chunk_audio(y, sr=sr, chunk_sec=0.5)

    assert len(chunks) == 4, "2 секунды должны нарезаться на 4 чанка по 0.5 сек"
    assert len(chunks[0]) == 8000, "Размер одного чанка должен быть 8000 сэмплов"