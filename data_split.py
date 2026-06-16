"""
Divides .npy files from a source directory into training and validation sets,
and copies them into separate folders.
python data_split.py
download_objaverse.py → list.py → normalize_mesh.py → convert_ply.py → data_split.py
"""

import os
import random
import shutil
from pathlib import Path

SOURCE_DIR = Path(r"objaverse_npy")
TARGET_DIR = Path(r"npy_dataset")
TRAIN_RATIO = 0.8

def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source directory {SOURCE_DIR} does not exist.")
    
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    train_dir = TARGET_DIR / "train"
    val_dir = TARGET_DIR / "val"

    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)

    files = [p for p in SOURCE_DIR.glob("*.npy")]
    if len(files) == 0:
        raise RuntimeError("SOURCE_DIR does not exist .npy files.")
    
    print(f"All .npy files found: {len(files)}")

    random.shuffle(files)

    split_point = int(len(files) * TRAIN_RATIO)
    train_files = files[:split_point]
    val_files = files[split_point:]

    print(f"Train : {len(train_files)} files | Val : {len(val_files)} files")

    for f in train_files:
        shutil.copy2(f, train_dir / f.name)

    for f in val_files:
        shutil.copy2(f, val_dir / f.name)

    print("\n Dataset preparation completed.")
    print(f"Train folders : {train_dir}")
    print(f"Validation folders : {val_dir}")


if __name__ == "__main__":
    main()