"""
Quick Demo – test model on a static image
==========================================
Use this to verify your model works without needing a webcam.

KKR Gen AI Innovations | https://kkrgenaiinnovations.com/

Usage
-----
    python examples/demo.py --image path/to/hand_sign.jpg
    python examples/demo.py --image path/to/hand_sign.jpg --show
"""

import os
import sys
import argparse
import numpy as np
import cv2
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from model import SIGN_LABELS, IMG_SIZE
from utils import preprocess_frame


def parse_args():
    parser = argparse.ArgumentParser(
        description="Static image demo – KKR Gen AI Sign Language Translator"
    )
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input hand-sign image")
    parser.add_argument("--model", type=str,
                        default="models/best_model.keras")
    parser.add_argument("--show",  action="store_true",
                        help="Display the processed image window")
    return parser.parse_args()


def predict_from_image(model, image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot load image: {image_path}")
        sys.exit(1)

    processed, thresh = preprocess_frame(img)
    preds      = model.predict(processed, verbose=0)[0]
    top3_idx   = np.argsort(preds)[::-1][:3]

    return preds, top3_idx, thresh


def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("  Train first: python src/train.py")
        sys.exit(1)

    print("=" * 50)
    print("  KKR Gen AI Innovations – Static Image Demo")
    print("=" * 50)

    model = tf.keras.models.load_model(args.model)
    preds, top3, thresh = predict_from_image(model, args.image)

    print(f"\n  Image : {args.image}")
    print("\n  Top-3 Predictions:")
    print("  " + "─" * 35)
    for rank, idx in enumerate(top3, 1):
        bar  = "█" * int(preds[idx] * 30)
        print(f"  {rank}. {SIGN_LABELS[idx]:8s} {preds[idx]*100:6.2f}%  {bar}")
    print("  " + "─" * 35)
    print(f"\n  Predicted Sign : {SIGN_LABELS[top3[0]]}")
    print(f"  Confidence     : {preds[top3[0]]*100:.2f}%\n")

    if args.show:
        cv2.imshow(f"Prediction: {SIGN_LABELS[top3[0]]}", thresh)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
