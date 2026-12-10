"""Kafka Consumer: обработка аудио-чанков в реальном времени."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from kafka import KafkaConsumer
from sqlalchemy import create_engine
import logging

from src.data.features import extract_all_tabular

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

DB_URL = "postgresql+psycopg2://drone_user:drone_password@localhost:5433/drone_db"
engine = create_engine(DB_URL, connect_args={'client_encoding': 'utf8'})

from src.config import PROJECT_ROOT

# Загружаем финальную модель по абсолютному пути
model_path = PROJECT_ROOT / "best_model.joblib"
if not model_path.exists():
    raise FileNotFoundError(f"Модель не найдена по пути: {model_path}. Убедитесь, что вы запустили 01_train_experiments.py")

logger.info(f"Загрузка модели из {model_path}...")
model = joblib.load(model_path)


def main():
    consumer = KafkaConsumer(
        'audio_chunks',
        bootstrap_servers=['localhost:9092'],
        group_id='drone-detection-group',
        auto_offset_reset='earliest',
        enable_auto_commit=False,  # Отключаем авто-коммит для атомарности!
        value_deserializer=lambda x: json.loads(x.decode('utf-8'))
    )

    logger.info("Consumer запущен. Ожидание сообщений...")

    for message in consumer:
        start_time = time.time()
        data = message.value
        chunk_id = data['chunk_id']
        audio_data = np.array(data['audio'], dtype=np.float32)

        try:
            # 1. Извлечение фичей
            features = extract_all_tabular(audio_data).reshape(1, -1)

            # 2. Предсказание
            prob = model.predict_proba(features)[0, 1]
            is_drone = bool(prob > 0.5)

            # 3. Сохранение в БД
            latency = (time.time() - start_time) * 1000
            df = pd.DataFrame([{
                "chunk_id": chunk_id,
                "is_drone": is_drone,
                "probability": float(prob),
                "latency_ms": latency
            }])
            df.to_sql("predictions", engine, schema="streaming_layer", if_exists="append", index=False)

            logger.info(f"Чанк {chunk_id}: Дрон={is_drone}, Вероятность={prob:.3f}, Задержка={latency:.1f}мс")

            # 4. Атомарный коммит: фиксируем смещение ТОЛЬКО после успешной записи в БД
            consumer.commit()

        except Exception as e:
            logger.error(f"Ошибка обработки чанка {chunk_id}: {e}")
            # Смещение не коммитим, сообщение будет обработано повторно (at-least-once)


if __name__ == "__main__":
    main()