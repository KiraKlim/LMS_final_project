-- ==========================================
-- Слой 1: RAW (Сырые данные)
-- ==========================================
CREATE SCHEMA IF NOT EXISTS raw_layer;

CREATE TABLE IF NOT EXISTS raw_layer.drone_audio (
    id SERIAL PRIMARY KEY,
    file_path TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    class_name VARCHAR(10),
    split VARCHAR(10),
    mic VARCHAR(10),
    snr FLOAT,
    background VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS raw_layer.negative_audio (
    id SERIAL PRIMARY KEY,
    file_path TEXT UNIQUE NOT NULL,
    source VARCHAR(50), -- 'urbansound8k', 'musan', 'fsd50k'
    category VARCHAR(50) -- 'noise', 'engine', 'helicopter'
);

-- ==========================================
-- Слой 2: CLEANED (Очищенные данные)
-- ==========================================
CREATE SCHEMA IF NOT EXISTS cleaned_layer;

CREATE TABLE IF NOT EXISTS cleaned_layer.audio_metadata (
    id SERIAL PRIMARY KEY,
    raw_id INT,
    source_type VARCHAR(20),
    is_valid BOOLEAN,
    duration FLOAT,
    sample_rate INT
);

-- ==========================================
-- Слой 3: FEATURES (Признаки для ML)
-- ==========================================
CREATE SCHEMA IF NOT EXISTS features_layer;

CREATE TABLE IF NOT EXISTS features_layer.mfcc_features (
    id SERIAL PRIMARY KEY,
    cleaned_id INT REFERENCES cleaned_layer.audio_metadata(id),
    mfcc_mean FLOAT[],
    mfcc_std FLOAT[],
    spectral_centroid FLOAT,
    spectral_rolloff FLOAT,
    zcr FLOAT,
    rms FLOAT,
    is_drone BOOLEAN
);

-- ==========================================
-- Слой 4: ENRICHED (Обогащенные данные для ML)
-- ==========================================
CREATE SCHEMA IF NOT EXISTS enriched_layer;

CREATE TABLE IF NOT EXISTS enriched_layer.training_data AS
SELECT
    f.id,
    f.is_drone,
    f.mfcc_mean,
    f.mfcc_std,
    f.spectral_centroid,
    f.spectral_rolloff,
    f.zcr,
    f.rms
FROM features_layer.mfcc_features f;