"""
Data Preprocessing – load raw images and save as NumPy arrays
=============================================================
Reads images from  data/raw/<LABEL>/
Saves arrays to    data/processed/X_train.npy, y_train.npy, etc.

KKR Gen AI Innovations | https://kkrgenaiinnovations.com/

Usage
-----
    python src/preprocess.py
    python src/preprocess.py --split 0.2   # 20 % validation split
"""

import os
import sys
import argparse
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from model import SIGN_LABELS, IMG_SIZE


DATA_RAW  = "data/raw"
DATA_PROC = "data/processed"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess raw images – KKR Gen AI Innovations"
    )
    parser.add_argument("--split",    type=float, default=0.2,
                        help="Validation split ratio (default: 0.2)")
    parser.add_argument("--augment",  action="store_true",
                        help="Apply basic augmentation (flip, rotate)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────
#  Image loading
# ─────────────────────────────────────────────────────────

def load_images(data_dir):
    """Return (images, labels) arrays from directory structure."""
    images, labels = [], []

    for idx, label in enumerate(SIGN_LABELS):
        folder = os.path.join(data_dir, label)
        if not os.path.isdir(folder):
            print(f"[WARN] Folder not found: {folder} – skipping.")
            continue

        files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        for fname in files:
            path = os.path.join(folder, fname)
            img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(idx)

        print(f"  [{label:7s}] {len(files):5d} images loaded")

    return np.array(images, dtype='float32'), np.array(labels, dtype='int32')


# ─────────────────────────────────────────────────────────
#  Augmentation
# ─────────────────────────────────────────────────────────

def augment(images, labels):
    """Flip + small rotation augmentation."""
    aug_images, aug_labels = [], []
    for img, lbl in zip(images, labels):
        # horizontal flip
        aug_images.append(cv2.flip(img, 1))
        aug_labels.append(lbl)
        # 10° clockwise rotation
        M = cv2.getRotationMatrix2D((IMG_SIZE // 2, IMG_SIZE // 2), 10, 1.0)
        aug_images.append(cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE)))
        aug_labels.append(lbl)

    return (
        np.concatenate([images, np.array(aug_images, dtype='float32')]),
        np.concatenate([labels, np.array(aug_labels, dtype='int32')])
    )


# ─────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(DATA_PROC, exist_ok=True)

    print("=" * 60)
    print("  KKR Gen AI Innovations – Data Preprocessor")
    print("=" * 60)

    print(f"\n[INFO] Loading images from {DATA_RAW}/ ...")
    X, y = load_images(DATA_RAW)

    if len(X) == 0:
        print("[ERROR] No images found. Run  python src/collect_data.py  first.")
        sys.exit(1)

    print(f"\n[INFO] Total images: {len(X)}")

    if args.augment:
        print("[INFO] Applying augmentation ...")
        X, y = augment(X, y)
        print(f"[INFO] After augmentation: {len(X)} images")

    # Normalise
    X = X / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

    # Train / validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.split, stratify=y, random_state=42
    )

    # Save
    np.save(os.path.join(DATA_PROC, "X_train.npy"), X_train)
    np.save(os.path.join(DATA_PROC, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_PROC, "X_val.npy"),   X_val)
    np.save(os.path.join(DATA_PROC, "y_val.npy"),   y_val)

    print("\n[DONE] Saved to data/processed/")
    print(f"  Train : {len(X_train)} samples")
    print(f"  Val   : {len(X_val)} samples")
    print("\n[NEXT STEP] Run:  python src/train.py")


if __name__ == "__main__":
    main()
