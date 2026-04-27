"""
Utility helpers – image processing, ROI extraction, overlay drawing
KKR Gen AI Innovations | https://kkrgenaiinnovations.com/
"""

import cv2
import numpy as np
from model import SIGN_LABELS, IMG_SIZE


# ─────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────
ROI_TOP    = 100   # Region-Of-Interest bounding box (pixels)
ROI_BOTTOM = 400
ROI_LEFT   = 100
ROI_RIGHT  = 400

CONFIDENCE_THRESHOLD = 0.70   # only display prediction above this


# ─────────────────────────────────────────────────────────
#  Image helpers
# ─────────────────────────────────────────────────────────

def extract_roi(frame):
    """Crop and return the hand region from a camera frame."""
    return frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]


def preprocess_frame(roi):
    """
    Convert ROI to model-ready tensor.

    Steps:
    1. Grayscale
    2. Gaussian blur (removes noise)
    3. Adaptive threshold (binary hand mask)
    4. Resize to IMG_SIZE × IMG_SIZE
    5. Normalise to [0, 1]
    6. Add batch + channel dims  →  (1, IMG_SIZE, IMG_SIZE, 1)
    """
    gray      = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred   = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh    = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    resized   = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE))
    normalised = resized.astype('float32') / 255.0
    return normalised.reshape(1, IMG_SIZE, IMG_SIZE, 1), thresh


def predict_sign(model, processed_frame):
    """
    Run inference and return (label, confidence).
    Returns (None, 0.0) when confidence is below threshold.
    """
    predictions = model.predict(processed_frame, verbose=0)[0]
    idx         = int(np.argmax(predictions))
    confidence  = float(predictions[idx])

    if confidence < CONFIDENCE_THRESHOLD:
        return None, confidence

    return SIGN_LABELS[idx], confidence


# ─────────────────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────────────────

def draw_roi_box(frame):
    """Draw the green Region-Of-Interest rectangle on the frame."""
    cv2.rectangle(frame,
                  (ROI_LEFT, ROI_TOP),
                  (ROI_RIGHT, ROI_BOTTOM),
                  (0, 255, 0), 2)
    cv2.putText(frame, "Place hand here",
                (ROI_LEFT, ROI_TOP - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def draw_prediction(frame, label, confidence):
    """Render the predicted letter and confidence bar on the frame."""
    if label is None:
        text  = "No sign detected"
        color = (0, 0, 255)
    else:
        text  = f"Sign: {label}  ({confidence * 100:.1f}%)"
        color = (0, 255, 0)

    # background rectangle for readability
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.rectangle(frame, (10, 10), (20 + w, 50), (0, 0, 0), -1)
    cv2.putText(frame, text, (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    # confidence bar
    bar_width = int(confidence * 300)
    cv2.rectangle(frame, (10, 60), (10 + bar_width, 80), color, -1)
    cv2.rectangle(frame, (10, 60), (310, 80), (255, 255, 255), 1)


def draw_sentence(frame, sentence, max_chars=40):
    """Render the accumulated sentence at the bottom of the frame."""
    h = frame.shape[0]
    display = sentence[-max_chars:] if len(sentence) > max_chars else sentence
    cv2.rectangle(frame, (0, h - 60), (frame.shape[1], h), (0, 0, 0), -1)
    cv2.putText(frame, f"Sentence: {display}",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def draw_watermark(frame):
    """Add KKR Gen AI branding watermark."""
    h, w = frame.shape[:2]
    text = "KKR Gen AI Innovations | kkrgenaiinnovations.com"
    cv2.putText(frame, text,
                (10, h - 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


def draw_controls(frame):
    """Show keyboard controls in the top-right corner."""
    controls = [
        "Controls:",
        " SPACE - Add space",
        " BKSP  - Delete last",
        " C     - Clear sentence",
        " S     - Save sentence",
        " Q     - Quit",
    ]
    x = frame.shape[1] - 240
    y_start = 20
    cv2.rectangle(frame, (x - 5, y_start - 15),
                  (frame.shape[1] - 5, y_start + len(controls) * 22),
                  (0, 0, 0), -1)
    for i, line in enumerate(controls):
        cv2.putText(frame, line, (x, y_start + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
