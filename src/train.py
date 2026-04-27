"""
Model Training Script
=====================
Loads preprocessed data from data/processed/ and trains the CNN.
Saves the best model to  models/best_model.keras

KKR Gen AI Innovations | https://kkrgenaiinnovations.com/

Usage
-----
    python src/train.py
    python src/train.py --epochs 50 --batch-size 64
    python src/train.py --lr 0.0005
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')         # non-interactive backend – safe on all platforms
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model import (
    build_cnn_model, compile_model, get_callbacks,
    NUM_CLASSES, IMG_SIZE, SIGN_LABELS
)


DATA_PROC     = "data/processed"
MODELS_DIR    = "models"
PLOT_DIR      = "models"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Sign Language CNN – KKR Gen AI Innovations"
    )
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch-size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--dropout",    type=float, default=0.4)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────

def save_training_plots(history, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['accuracy'],     label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history['loss'],     label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.suptitle('KKR Gen AI Innovations – Sign Language CNN Training',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"[INFO] Training curves saved to {path}")


# ─────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print("  KKR Gen AI Innovations – Model Training")
    print("=" * 60)
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Learning   : {args.lr}")
    print(f"  Dropout    : {args.dropout}")
    print("=" * 60)

    # ── Load data ────────────────────────────────────────
    required = ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy"]
    for f in required:
        if not os.path.exists(os.path.join(DATA_PROC, f)):
            print(f"[ERROR] {f} not found. Run  python src/preprocess.py  first.")
            sys.exit(1)

    X_train = np.load(os.path.join(DATA_PROC, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_PROC, "y_train.npy"))
    X_val   = np.load(os.path.join(DATA_PROC, "X_val.npy"))
    y_val   = np.load(os.path.join(DATA_PROC, "y_val.npy"))

    print(f"\n[INFO] Train samples : {len(X_train)}")
    print(f"[INFO] Val samples   : {len(X_val)}")
    print(f"[INFO] Classes       : {NUM_CLASSES} ({', '.join(SIGN_LABELS)})\n")

    # ── Build & compile ──────────────────────────────────
    model = build_cnn_model(dropout_rate=args.dropout)
    model = compile_model(model, learning_rate=args.lr)
    model.summary()

    # ── Train ────────────────────────────────────────────
    checkpoint_path = os.path.join(MODELS_DIR, "best_model.keras")
    callbacks       = get_callbacks(checkpoint_path)

    history = model.fit(
        X_train, y_train,
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        validation_data = (X_val, y_val),
        callbacks       = callbacks,
        verbose         = 1
    )

    # ── Evaluate ─────────────────────────────────────────
    print("\n[INFO] Evaluating on validation set ...")
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"  Validation Accuracy : {val_acc * 100:.2f}%")
    print(f"  Validation Loss     : {val_loss:.4f}")

    # ── Save plots ───────────────────────────────────────
    save_training_plots(history, PLOT_DIR)

    print("\n[DONE] Training complete!")
    print(f"  Best model saved to : {checkpoint_path}")
    print("\n[NEXT STEP] Run:  python src/app.py")


if __name__ == "__main__":
    main()
