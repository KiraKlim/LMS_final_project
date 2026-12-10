"""Project-wide configuration.

Edit DATASET_ROOT to point to the folder containing drone_A / drone_B / drone_C.
On Windows use a raw string: r"D:\\datasets\\drone_dataset".
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"

# =====================================================================
# ▼▼▼ EDIT THIS: path to the folder with drone_A / drone_B / drone_C ▼▼▼
# =====================================================================
DATASET_ROOT = Path(
    os.environ.get(
        "DRONE_DATASET_ROOT",
        r"G:\blender\data",       # <-- поменяйте на ваш путь
    )
)
# =====================================================================
# Negatives
# =====================================================================
URBANSOUND8K_ROOT = Path(
    os.environ.get("URBANSOUND8K_ROOT", r"F:\archive")
)
MUSAN_ROOT = Path(
    os.environ.get("MUSAN_ROOT", r"F:\musan")
)

# =====================================================================
# Chunking — критично для negatives! Drone-файлы уже нарезаны по 0.5 с,
# значит negatives надо нарезать так же, иначе модель выучит длительность.
# =====================================================================
CHUNK_SEC = 0.5
CHUNK_HOP_SEC = 0.5            # без перекрытия
CHUNK_MIN_SEC = 0.45           # отбрасываем хвосты короче 0.45 с

# =====================================================================
# UrbanSound8K canonical split: folds 1-8 → train, 9 → valid, 10 → test
# =====================================================================
US8K_TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7, 8)
US8K_VALID_FOLDS = (9,)
US8K_TEST_FOLDS  = (10,)


# Dataset layout
SPLITS = ("train", "valid", "test")
MICS = ("mic1", "mic2")
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

# Reproducibility
RANDOM_SEED = 42

# Task
CLASS_NAMES = ("A", "B", "C")
TARGET_COLUMN = "class_name"

# Audio / feature extraction
TARGET_SR = 16_000
N_MFCC = 20
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
FMIN = 20
FMAX = 8_000

# Where inspection output goes
INSPECTION_DIR = RAW_DIR / "inspection"