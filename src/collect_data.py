"""
Data Collection Script – capture hand sign images from webcam
=============================================================
Run this script to build your own dataset.
It saves images into  data/raw/<SIGN_LABEL>/  folders.

KKR Gen AI Innovations | https://kkrgenaiinnovations.com/

Usage
-----
    python src/collect_data.py
    python src/collect_data.py --samples 300    # capture 300 images per sign
    python src/collect_data.py --sign A         # only capture sign A
"""

import os
import sys
import argparse
import time
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from model import SIGN_LABELS
from utils import extract_roi, preprocess_frame, draw_roi_box


# ─────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────
DATA_DIR        = "data/raw"
SAMPLES_DEFAULT = 200
DELAY_SECONDS   = 2     # countdown before capture starts


def parse_args():
    parser = argparse.ArgumentParser(
        description="Data collection for Sign Language Translator – KKR Gen AI Innovations"
    )
    parser.add_argument("--samples", type=int, default=SAMPLES_DEFAULT,
                        help=f"Images to capture per sign (default: {SAMPLES_DEFAULT})")
    parser.add_argument("--sign",    type=str, default=None,
                        help="Capture only this sign (e.g. --sign A)")
    parser.add_argument("--camera",  type=int, default=0)
    return parser.parse_args()


def countdown(frame, seconds, label):
    """Display countdown on frame before capture begins."""
    for t in range(seconds, 0, -1):
        display = frame.copy()
        cv2.putText(display, f"Get ready for: {label}",
                    (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.putText(display, f"Starting in {t}...",
                    (120, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imshow("Data Collector – KKR Gen AI", display)
        cv2.waitKey(1000)


def collect_sign(cap, label, num_samples, save_dir):
    """Capture num_samples frames for a single sign label."""
    os.makedirs(save_dir, exist_ok=True)
    existing = len(os.listdir(save_dir))
    count    = 0

    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    countdown(frame, DELAY_SECONDS, label)

    print(f"\n[INFO] Capturing {num_samples} images for sign '{label}' ...")

    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        roi   = extract_roi(frame)
        _, thresh = preprocess_frame(roi)

        img_path = os.path.join(save_dir, f"{label}_{existing + count:04d}.png")
        cv2.imwrite(img_path, thresh)
        count += 1

        # visual feedback
        draw_roi_box(frame)
        progress = int((count / num_samples) * 300)
        cv2.rectangle(frame, (10, 430), (10 + progress, 450), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, 430), (310, 450), (255, 255, 255), 1)
        cv2.putText(frame, f"Capturing {label}: {count}/{num_samples}",
                    (10, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.imshow("Data Collector – KKR Gen AI", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Collection interrupted by user.")
            break

    print(f"[DONE] Saved {count} images to {save_dir}")


def main():
    args   = parse_args()
    labels = [args.sign.upper()] if args.sign else SIGN_LABELS

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        sys.exit(1)

    print("=" * 60)
    print("  KKR Gen AI Innovations – Data Collection Tool")
    print(f"  Signs to collect : {labels}")
    print(f"  Samples per sign : {args.samples}")
    print(f"  Save directory   : {DATA_DIR}/")
    print("=" * 60)
    print("  Press  Q  to stop early at any sign.")
    print("=" * 60)

    for label in labels:
        save_dir = os.path.join(DATA_DIR, label)
        collect_sign(cap, label, args.samples, save_dir)

    cap.release()
    cv2.destroyAllWindows()

    total = sum(
        len(os.listdir(os.path.join(DATA_DIR, l)))
        for l in labels
        if os.path.isdir(os.path.join(DATA_DIR, l))
    )
    print(f"\n[SUMMARY] Total images collected: {total}")
    print("[NEXT STEP] Run:  python src/preprocess.py")


if __name__ == "__main__":
    main()
