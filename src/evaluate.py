"""
Model Evaluation Script
========================
Prints per-class accuracy, confusion matrix, and classification report.

KKR Gen AI Innovations | https://kkrgenaiinnovations.com/

Usage
-----
    python src/evaluate.py
    python src/evaluate.py --model models/best_model.keras
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from model import SIGN_LABELS

DATA_PROC = "data/processed"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Sign Language Model – KKR Gen AI Innovations"
    )
    parser.add_argument("--model", type=str,
                        default="models/best_model.keras")
    return parser.parse_args()


def plot_confusion_matrix(cm, labels, save_path):
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix – KKR Gen AI Sign Language Model", fontsize=14)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"[INFO] Confusion matrix saved to {save_path}")


def main():
    args = parse_args()

    print("=" * 60)
    print("  KKR Gen AI Innovations – Model Evaluation")
    print("=" * 60)

    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        sys.exit(1)

    model  = tf.keras.models.load_model(args.model)
    X_val  = np.load(os.path.join(DATA_PROC, "X_val.npy"))
    y_val  = np.load(os.path.join(DATA_PROC, "y_val.npy"))

    print(f"[INFO] Loaded model : {args.model}")
    print(f"[INFO] Val samples  : {len(X_val)}\n")

    y_pred      = np.argmax(model.predict(X_val, verbose=0), axis=1)
    val_labels  = [SIGN_LABELS[i] for i in range(len(SIGN_LABELS))]

    print(classification_report(y_val, y_pred, target_names=val_labels))

    cm = confusion_matrix(y_val, y_pred)
    plot_confusion_matrix(cm, val_labels, "models/confusion_matrix.png")

    overall_acc = np.sum(y_pred == y_val) / len(y_val) * 100
    print(f"\n  Overall Accuracy : {overall_acc:.2f}%")
    print("\n[DONE] Evaluation complete.")


if __name__ == "__main__":
    main()
