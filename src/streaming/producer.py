"""Kafka Producer: симуляция потока с микрофона."""
import json
import time
import random
import uuid
import pandas as pd
from kafka import KafkaProducer
from sqlalchemy import create_engine
import logging

from src.data.features import load_audio, chunk_audio

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

DB_URL = "postgresql+psycopg2://drone_user:drone_password@localhost:5433/drone_db"
engine = create_engine(DB_URL, connect_args={'client_encoding': 'utf8'})


def main():
    producer = KafkaProducer(
        bootstrap_servers=['localhost:9092'],
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        retries=5  # Повторы при ошибках сети
    )

    # Берем случайные файлы из базы (смесь дронов и фонов)
    logger.info("Подготовка к симуляции микрофона...")
    df = pd.read_sql("SELECT file_path FROM raw_layer.drone_audio LIMIT 50", engine)
    df_neg = pd.read_sql("SELECT file_path FROM raw_layer.negative_audio LIMIT 50", engine)

    all_files = df['file_path'].tolist() + df_neg['file_path'].tolist()
    random.shuffle(all_files)

    logger.info("Producer запущен. Отправка чанков в Kafka (Ctrl+C для остановки)...")

    try:
        for file_path in all_files:
            try:
                y = load_audio(file_path)
                chunks = chunk_audio(y)
                if not chunks:
                    continue

                # Берем первый чанк (0.5 сек)
                chunk = chunks[0]
                chunk_id = str(uuid.uuid4())[:8]

                message = {
                    "chunk_id": chunk_id,
                    "audio": chunk.tolist(),
                    "source_file": file_path.split("\\")[-1]
                }

                # Асинхронная отправка
                producer.send('audio_chunks', value=message)
                logger.info(f"Отправлен чанк {chunk_id} (источник: {message['source_file']})")

                # Пауза 0.5 сек = реальное время
                time.sleep(0.5)

            except Exception as e:
                logger.error(f"Ошибка чтения файла {file_path}: {e}")

    except KeyboardInterrupt:
        logger.info("Остановка Producer...")
    finally:
        producer.flush()


if __name__ == "__main__":
    main()