"""
Real-Time AI Sign Language Translator
======================================
Main application – opens webcam, detects ASL hand signs,
and builds a sentence word by word.

KKR Gen AI Innovations
Website  : https://kkrgenaiinnovations.com/
LinkedIn : https://www.linkedin.com/company/kkr-genai-innovations/about/
Instagram: https://www.instagram.com/kkrgenaiinnovations/
Facebook : https://www.facebook.com/kkrgenaiinnovations
Twitter  : https://x.com/kkr_genai_
WhatsApp : +1 470-861-6312

Usage
-----
    python src/app.py                         # use default webcam (index 0)
    python src/app.py --camera 1              # use second camera
    python src/app.py --model models/my.keras # load custom model
"""

import os
import sys
import argparse
import time
import cv2
import numpy as np
import tensorflow as tf

# allow running from project root OR from src/
sys.path.insert(0, os.path.dirname(__file__))
from model import build_cnn_model, compile_model, NUM_CLASSES, IMG_SIZE
from utils import (
    extract_roi, preprocess_frame, predict_sign,
    draw_roi_box, draw_prediction, draw_sentence,
    draw_watermark, draw_controls
)


# ─────────────────────────────────────────────────────────
#  Argument parser
# ─────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time AI Sign Language Translator by KKR Gen AI Innovations"
    )
    parser.add_argument("--camera",  type=int, default=0,
                        help="Webcam index (default: 0)")
    parser.add_argument("--model",   type=str,
                        default="models/best_model.keras",
                        help="Path to trained Keras model")
    parser.add_argument("--show-thresh", action="store_true",
                        help="Also show the thresholded hand image")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────
#  Load / create model
# ─────────────────────────────────────────────────────────

def load_model(model_path):
    if os.path.exists(model_path):
        print(f"[INFO] Loading model from {model_path} ...")
        return tf.keras.models.load_model(model_path)

    print("[WARN] No trained model found. Creating an untrained model.")
    print("[WARN] Run  python src/train.py  first to train the model.")
    model = build_cnn_model()
    compile_model(model)
    return model


# ─────────────────────────────────────────────────────────
#  Main translator loop
# ─────────────────────────────────────────────────────────

def run_translator(args):
    model = load_model(args.model)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  KKR Gen AI Innovations – Sign Language Translator")
    print("  Camera opened. Show hand signs inside the GREEN BOX.")
    print("=" * 60)
    print("  Keys: SPACE=add space | BKSP=delete | C=clear | S=save | Q=quit")
    print("=" * 60 + "\n")

    sentence         = ""
    last_letter      = ""
    letter_count     = 0
    REPEAT_THRESHOLD = 20    # frames to hold a sign before appending

    # FPS counter
    fps_start = time.time()
    frame_num = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        frame     = cv2.flip(frame, 1)   # mirror effect
        roi       = extract_roi(frame)
        processed, thresh = preprocess_frame(roi)

        # ── Prediction ──────────────────────────────────────
        label, confidence = predict_sign(model, processed)

        # ── Letter accumulation ─────────────────────────────
        if label and label not in ("NOTHING", "SPACE"):
            if label == last_letter:
                letter_count += 1
                if letter_count == REPEAT_THRESHOLD:
                    sentence   += label
                    letter_count = 0
                    print(f"[LETTER] Added: {label}  | Sentence: {sentence}")
            else:
                last_letter  = label
                letter_count = 0

        # ── Draw overlays ────────────────────────────────────
        draw_roi_box(frame)
        draw_prediction(frame, label, confidence)
        draw_sentence(frame, sentence)
        draw_watermark(frame)
        draw_controls(frame)

        # FPS
        frame_num += 1
        if frame_num % 30 == 0:
            fps = 30 / (time.time() - fps_start)
            fps_start = time.time()
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("KKR Gen AI – Sign Language Translator", frame)

        if args.show_thresh:
            cv2.imshow("Thresholded Hand", thresh)

        # ── Key events ──────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("[INFO] Quitting …")
            break

        elif key == ord(' '):
            sentence    += " "
            last_letter  = ""
            letter_count = 0
            print(f"[SPACE] Sentence: {sentence}")

        elif key == 8:   # BACKSPACE
            sentence    = sentence[:-1]
            last_letter  = ""
            print(f"[BKSP]  Sentence: {sentence}")

        elif key == ord('c'):
            sentence    = ""
            last_letter  = ""
            letter_count = 0
            print("[CLEAR] Sentence cleared.")

        elif key == ord('s'):
            filename = f"sentence_{int(time.time())}.txt"
            with open(filename, "w") as f:
                f.write(sentence)
            print(f"[SAVE]  Sentence saved to {filename}")

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print(f"  Final sentence: {sentence}")
    print("=" * 60)
    print("  Thank you for using KKR Gen AI Sign Language Translator!")
    print("  Visit: https://kkrgenaiinnovations.com/")
    print("=" * 60)


# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run_translator(args)
