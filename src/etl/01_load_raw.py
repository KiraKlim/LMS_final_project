"""ETL Шаг 1: Загрузка метаданных всех аудиофайлов в слой Raw."""
import pandas as pd
from sqlalchemy import create_engine
from pathlib import Path
import logging

from src.config import INSPECTION_DIR, URBANSOUND8K_ROOT, MUSAN_ROOT

# Настраиваем логирование, чтобы видеть прогресс в PyCharm
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# 1. Указываем новый порт 5433
# 2. Добавляем client_encoding='utf8', чтобы psycopg2 не падал на русских сообщениях об ошибках
DB_URL = "postgresql+psycopg2://drone_user:drone_password@localhost:5433/drone_db"
engine = create_engine(DB_URL, connect_args={'client_encoding': 'utf8'})

# Убедитесь, что этот путь совпадает с тем, куда вы скачали hard negatives
FSD50K_DIR = Path("F:/fsd50k_hard_negatives")


def load_drones():
    logger.info("Загрузка дронов...")
    df = pd.read_csv(INSPECTION_DIR / "file_index.csv")
    # Оставляем только mic1 (чтобы не было дублей) и нужные колонки
    df = df[df["mic"] == "mic1"]

    # Очищаем от NaN в важных полях (наши 26 битых файлов)
    df = df.dropna(subset=["snr", "background"])

    df_out = df[["path", "filename", "class_name", "split", "mic", "snr", "background"]].copy()
    df_out.rename(columns={"path": "file_path"}, inplace=True)

    df_out.to_sql("drone_audio", engine, schema="raw_layer",
                  if_exists="append", index=False, method="multi")
    logger.info(f"Загружено {len(df_out)} дронов.")


def load_negatives():
    logger.info("Загрузка негативов (US8K, MUSAN, FSD50K)... Это может занять пару минут.")
    records = []

    # 1. UrbanSound8K
    us8k_meta = pd.read_csv(URBANSOUND8K_ROOT / "UrbanSound8K.csv")
    for _, r in us8k_meta.iterrows():
        records.append({
            "file_path": str(URBANSOUND8K_ROOT / f"fold{r.fold}" / r.slice_file_name),
            "source": "urbansound8k",
            "category": r['class']
        })

    # 2. MUSAN (берем только папку noise для простоты)
    musan_noise = MUSAN_ROOT / "noise"
    if musan_noise.exists():
        for noise_file in musan_noise.rglob("*.wav"):
            records.append({
                "file_path": str(noise_file),
                "source": "musan",
                "category": "noise"
            })

    # 3. FSD50K Hard Negatives
    if FSD50K_DIR.exists():
        for wav_file in FSD50K_DIR.rglob("*.wav"):
            records.append({
                "file_path": str(wav_file),
                "source": "fsd50k",
                "category": "hard_negative"
            })

    df_out = pd.DataFrame(records).drop_duplicates(subset=["file_path"])

    # Записываем батчами, чтобы не перегружать память
    df_out.to_sql("negative_audio", engine, schema="raw_layer",
                  if_exists="append", index=False, method="multi", chunksize=5000)
    logger.info(f"Загружено {len(df_out)} негативов.")


if __name__ == "__main__":
    logger.info("Старт ETL (Raw Layer)...")
    load_drones()
    load_negatives()
    logger.info("Готово! Слой Raw заполнен.")