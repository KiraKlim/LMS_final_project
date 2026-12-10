"""Inspect the raw drone-audio dataset.

Expected layout:
    <DATASET_ROOT>/drone_A/A/{train,valid,test}/{mic1,mic2}/*.wav
    <DATASET_ROOT>/drone_B/B/...
    <DATASET_ROOT>/drone_C/C/...

Filename convention (Zenodo record description):
    {model_type}_{maneuvering_direction}_{fault}_{drone_file_index}
    _{background}_{background_file_index}_{SNR}.wav

Usage (PyCharm terminal, Alt+F12):
    python -m src.data.inspect
"""
from __future__ import annotations

import argparse
import logging
import random
import re
from pathlib import Path

import pandas as pd
import soundfile as sf

from src.config import (
    AUDIO_EXTENSIONS,
    DATASET_ROOT,
    INSPECTION_DIR,
    MICS,
    SPLITS,
)

LOG = logging.getLogger(__name__)

FILENAME_RE = re.compile(
    r"^(?P<model_type>[A-Za-z]+)"
    r"_(?P<maneuvering_direction>[A-Za-z]+)"
    r"_(?P<fault>[A-Za-z0-9]+)"
    r"_(?:(?P<mic_in_name>mic[12])_)?"
    r"(?P<drone_file_index>\d+)"
    r"_(?P<background>[A-Za-z]+)"
    r"_(?P<background_file_index>\d+)"
    r"(?:_snr=(?P<snr>[\d.\-]+))?"
    r"\.[A-Za-z0-9]+$"
)


def _num(v):
    return pd.to_numeric(v, errors="coerce") if v is not None else None


def walk_dataset(root: Path) -> pd.DataFrame:
    rows = []
    for ext in AUDIO_EXTENSIONS:
        for path in root.rglob(f"*{ext}"):
            parts = path.relative_to(root).parts
            split_idx = next((i for i, p in enumerate(parts) if p in SPLITS), None)
            mic_idx = next((i for i, p in enumerate(parts) if p in MICS), None)
            if split_idx is None or mic_idx is None or split_idx == 0:
                LOG.debug("Skipping unexpected path: %s", path)
                continue

            class_name = parts[split_idx - 1]
            split = parts[split_idx]
            mic = parts[mic_idx]

            m = FILENAME_RE.match(path.name)
            meta = m.groupdict() if m else {}

            rows.append({
                "path": str(path),
                "filename": path.name,
                "drone_folder": parts[0],
                "class_name": class_name,
                "model_type": meta.get("model_type"),
                "split": split,
                "mic": mic,
                "mic_in_name": meta.get("mic_in_name"),
                "maneuvering_direction": meta.get("maneuvering_direction"),
                "fault": meta.get("fault"),
                "drone_file_index": _num(meta.get("drone_file_index")),
                "background": meta.get("background"),
                "background_file_index": _num(meta.get("background_file_index")),
                "snr": _num(meta.get("snr")),
                "size_bytes": path.stat().st_size,
            })
    return pd.DataFrame(rows)


def audio_props(df: pd.DataFrame, n_per_group: int = 2) -> pd.DataFrame:
    random.seed(42)
    rows = []
    for (cls, split, mic), grp in df.groupby(["class_name", "split", "mic"]):
        sample = grp.sample(min(n_per_group, len(grp)), random_state=42)
        for p in sample["path"]:
            try:
                info = sf.info(p)
                rows.append({
                    "class_name": cls, "split": split, "mic": mic,
                    "file": Path(p).name,
                    "samplerate": info.samplerate,
                    "channels": info.channels,
                    "duration_sec": round(info.duration, 4),
                    "subtype": info.subtype,
                })
            except Exception as e:
                rows.append({"class_name": cls, "split": split, "mic": mic,
                             "file": Path(p).name, "error": str(e)})
    return pd.DataFrame(rows)


def _section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--out", type=Path, default=INSPECTION_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if not args.root.exists():
        raise SystemExit(
            f"Dataset root not found: {args.root}\n"
            f"Edit DATASET_ROOT in src/config.py or pass --root."
        )

    LOG.info("Walking %s ...", args.root)
    df = walk_dataset(args.root)
    if df.empty:
        raise SystemExit("No audio files matched the expected layout.")

    _section("OVERVIEW")
    print(f"Total audio files: {len(df):,}")
    print(f"Total size:        {df['size_bytes'].sum() / 1e9:.2f} GB")

    _section("FILES PER CLASS")
    print(df["class_name"].value_counts().to_string())

    _section("CLASS x SPLIT x MIC")
    print(pd.crosstab([df["class_name"], df["split"]], df["mic"]).to_string())

    _section("FILENAME PARSE COVERAGE")
    parsed = df["model_type"].notna()
    print(f"parsed   : {parsed.sum():,} / {len(df):,}")
    print(f"unparsed : {(~parsed).sum():,}")
    if (~parsed).any():
        print("examples of unparsed filenames:")
        for n in df.loc[~parsed, "filename"].head(5):
            print(f"  {n}")

    _section("model_type (from filename) vs class_name (from folder)")
    pdf = df.dropna(subset=["model_type"])
    mism = pdf[pdf["model_type"] != pdf["class_name"]]
    print(f"mismatches: {len(mism):,}")
    if len(mism):
        print(mism[["filename", "class_name", "model_type"]].head(10).to_string(index=False))

    _section("UNIQUE METADATA")
    for col in ("maneuvering_direction", "fault", "background"):
        vals = df[col].dropna().unique()
        preview = sorted(vals)[:15]
        suffix = "..." if len(vals) > 15 else ""
        print(f"  {col:24s} ({len(vals):2d}): {preview}{suffix}")

    _section("SNR STATS")
    if df["snr"].notna().any():
        print(df["snr"].describe().round(3).to_string())
    else:
        print("SNR not parsed.")

    _section("PAIRED MICS SANITY CHECK")
    df["_key_filename"] = df["filename"].str.replace(r"_mic[12]_", "_", regex=True)
    df["_key"] = df["class_name"] + "|" + df["split"] + "|" + df["filename"]
    pair = df.groupby(["_key", "mic"]).size().unstack(fill_value=0)
    both = ((pair.get("mic1", 0) > 0) & (pair.get("mic2", 0) > 0)).sum()
    only1 = ((pair.get("mic1", 0) > 0) & (pair.get("mic2", 0) == 0)).sum()
    only2 = ((pair.get("mic1", 0) == 0) & (pair.get("mic2", 0) > 0)).sum()
    print(f"both mics : {both:,}")
    print(f"only mic1 : {only1:,}")
    print(f"only mic2 : {only2:,}")

    _section("AUDIO PROPERTIES (SAMPLE)")
    props = audio_props(df)
    print(props.to_string(index=False))

    args.out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["_key", "_key_filename"]).to_csv(args.out / "file_index.csv", index=False)
    props.to_csv(args.out / "audio_props.csv", index=False)
    _section("SAVED")
    print(f"→ {args.out / 'file_index.csv'}")
    print(f"→ {args.out / 'audio_props.csv'}")


if __name__ == "__main__":
    main()