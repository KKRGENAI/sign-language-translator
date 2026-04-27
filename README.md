# Real-Time AI Sign Language Translator
### Using Computer Vision and Deep Learning

> **Developed by [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/) — Empowering Tomorrow**

---

## Table of Contents

1. [What This Project Does](#what-this-project-does)
2. [How It Works (Plain English)](#how-it-works-plain-english)
3. [Project Structure](#project-structure)
4. [Prerequisites](#prerequisites)
5. [Step-by-Step Setup](#step-by-step-setup)
6. [Step-by-Step Usage](#step-by-step-usage)
7. [Output Examples](#output-examples)
8. [Keyboard Controls](#keyboard-controls)
9. [Model Architecture](#model-architecture)
10. [ASL Signs Supported](#asl-signs-supported)
11. [Troubleshooting](#troubleshooting)
12. [About KKR Gen AI Innovations](#about-kkr-gen-ai-innovations)

---

## What This Project Does

This project lets your computer **understand hand signs in real time** using your webcam.

- You show a hand sign (American Sign Language letter) in front of your camera
- The AI recognises the sign and displays the letter on screen
- Letters build up into words and sentences automatically
- You can save the sentence to a text file

**Example:** You sign  H → E → L → L → O  and the app shows `HELLO` on screen.

---

## How It Works (Plain English)

Think of it like this:

```
Your Hand Sign
     │
     ▼
 Webcam captures image
     │
     ▼
 We crop just your hand (Region of Interest)
     │
     ▼
 Convert to black-and-white (grayscale)
     │
     ▼
 Apply threshold filter → hand becomes white, background black
     │
     ▼
 Resize to 64×64 pixels
     │
     ▼
 CNN (neural network) reads the pattern of white/black pixels
     │
     ▼
 CNN says "This looks 96% like the letter H!"
     │
     ▼
 App adds "H" to the sentence on screen
```

**CNN (Convolutional Neural Network)** is the brain of this project. It has been trained on thousands of hand sign images to recognise patterns — just like how you learned to recognise letters as a child by seeing them many times.

---

## Project Structure

```
sign-language-translator/
│
├── src/                        ← All Python source code
│   ├── app.py                  ← Main app (run this to start the translator)
│   ├── model.py                ← CNN architecture definition
│   ├── train.py                ← Training script
│   ├── collect_data.py         ← Webcam data collection tool
│   ├── preprocess.py           ← Converts raw images to training arrays
│   ├── evaluate.py             ← Accuracy report & confusion matrix
│   └── utils.py                ← Helper functions (image processing, drawing)
│
├── config/
│   └── config.yaml             ← All settings in one place
│
├── data/
│   ├── raw/                    ← Your captured hand sign images go here
│   │   ├── A/  B/  C/ ...      ← One folder per sign
│   └── processed/              ← NumPy arrays ready for training
│       ├── X_train.npy
│       ├── y_train.npy
│       ├── X_val.npy
│       └── y_val.npy
│
├── models/
│   └── best_model.keras        ← Trained model saved here
│
├── examples/
│   ├── demo.py                 ← Test model on a static image
│   └── demo_output.txt         ← Example console outputs to study
│
├── requirements.txt            ← All Python packages needed
├── setup.py                    ← Package installer
└── README.md                   ← This file
```

---

## Prerequisites

Before you start, make sure you have:

| Requirement | Version | Check command |
|-------------|---------|---------------|
| Python | 3.8 or higher | `python --version` |
| pip | latest | `pip --version` |
| Webcam | Any USB or built-in | — |
| Git | any | `git --version` |

> **Students on Windows:** Download Python from [python.org](https://www.python.org/downloads/).
> Make sure to check **"Add Python to PATH"** during installation!

---

## Step-by-Step Setup

Follow these steps **in order**. Do not skip any step.

---

### STEP 1 — Clone the repository

Open your terminal (Command Prompt / PowerShell / Terminal) and run:

```bash
git clone https://github.com/KKRGENAI/sign-language-translator.git
```

Then move into the project folder:

```bash
cd sign-language-translator
```

---

### STEP 2 — Create a virtual environment

A virtual environment keeps this project's packages separate from your system Python.

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` appear at the start of your terminal prompt. That means the virtual environment is active.

---

### STEP 3 — Install required packages

```bash
pip install -r requirements.txt
```

This will install TensorFlow, OpenCV, NumPy, and all other needed packages.

> This step may take **3–10 minutes** depending on your internet speed. That's normal!

---

### STEP 4 — Collect your hand sign data

Now you will record your own hand sign images. The program will ask you to show each sign in front of your webcam.

```bash
python src/collect_data.py
```

**What to do:**
1. A window opens showing your webcam feed
2. A **green rectangle** appears — put your hand inside it
3. The program shows a countdown, then starts recording
4. Hold each sign **steady** for the camera
5. It captures **200 images per sign** automatically
6. Repeat for all 28 signs (A–Z, SPACE, NOTHING)

**To capture only specific signs:**
```bash
python src/collect_data.py --sign A
python src/collect_data.py --sign B --samples 300
```

> **Tip:** Vary your hand position slightly (rotate a little, move up/down) while holding the sign. This makes the model more robust.

---

### STEP 5 — Preprocess the data

This converts your raw images into NumPy arrays that TensorFlow can use for training:

```bash
python src/preprocess.py
```

**With data augmentation** (recommended — creates extra training images by flipping/rotating):
```bash
python src/preprocess.py --augment
```

**Expected output:**
```
[INFO] Loading images from data/raw/ ...
  [A      ]   200 images loaded
  [B      ]   200 images loaded
  ...
  [NOTHING]   200 images loaded

[INFO] Total images: 5600
[INFO] After augmentation: 16800 images
[DONE] Saved to data/processed/
  Train : 13440 samples
  Val   :  3360 samples

[NEXT STEP] Run:  python src/train.py
```

---

### STEP 6 — Train the model

This is where the AI actually learns to recognise your hand signs:

```bash
python src/train.py
```

**With custom settings:**
```bash
python src/train.py --epochs 50 --batch-size 64 --lr 0.0005
```

**Expected output:**
```
Epoch 1/30 - loss: 2.84 - accuracy: 0.18 - val_accuracy: 0.32
Epoch 5/30 - loss: 0.89 - accuracy: 0.73 - val_accuracy: 0.72
Epoch 10/30 - loss: 0.38 - accuracy: 0.89 - val_accuracy: 0.87
Epoch 20/30 - loss: 0.12 - accuracy: 0.96 - val_accuracy: 0.93
Epoch 30/30 - loss: 0.07 - accuracy: 0.98 - val_accuracy: 0.95

[DONE] Training complete!
  Best model saved to: models/best_model.keras
  Validation Accuracy: 95.41%
```

Training takes **15–45 minutes** depending on your hardware. A training curve chart is saved to `models/training_curves.png`.

---

### STEP 7 — Evaluate the model (optional but recommended)

See how accurately the model recognises each sign:

```bash
python src/evaluate.py
```

This prints a full report and saves a confusion matrix image to `models/confusion_matrix.png`.

---

### STEP 8 — Run the real-time translator!

```bash
python src/app.py
```

A window opens with your webcam feed. Place your hand inside the **green box** and start signing!

**Other options:**
```bash
python src/app.py --camera 1          # use second webcam
python src/app.py --show-thresh       # also show the processed black/white image
python src/app.py --model models/best_model.keras   # specify model path
```

---

## Output Examples

### Example 1 — Spelling "HELLO"

```
[LETTER] Added: H  | Sentence: H
[LETTER] Added: E  | Sentence: HE
[LETTER] Added: L  | Sentence: HEL
[LETTER] Added: L  | Sentence: HELL
[LETTER] Added: O  | Sentence: HELLO
```

On-screen display:
```
┌──────────────────────────────────────────────┐
│  Sign: H  (96.4%)  ████████████████████      │
│  Sentence: HELLO                             │
└──────────────────────────────────────────────┘
```

---

### Example 2 — Training Progress

```
Epoch  1/30  loss: 2.8431  accuracy: 18.2%   val_accuracy: 32.1%
Epoch  5/30  loss: 0.8923  accuracy: 73.4%   val_accuracy: 71.9%
Epoch 10/30  loss: 0.3812  accuracy: 88.9%   val_accuracy: 87.3%
Epoch 20/30  loss: 0.1203  accuracy: 96.0%   val_accuracy: 93.1%
Epoch 30/30  loss: 0.0723  accuracy: 97.8%   val_accuracy: 95.4%

Validation Accuracy: 95.41%
Best model saved to: models/best_model.keras
```

---

### Example 3 — Evaluation Report (per sign)

```
         precision  recall  f1-score  support
A           0.97    0.96      0.97       72
B           0.95    0.98      0.96       68
C           0.98    0.97      0.97       74
...
SPACE       0.99    1.00      0.99       80
NOTHING     1.00    1.00      1.00       82

accuracy                       0.964    2000
```

---

### Example 4 — Static image test

```bash
python examples/demo.py --image path/to/sign_A.jpg --show
```

```
  Top-3 Predictions:
  ─────────────────────────────────────
  1. A        97.23%  █████████████████████████████
  2. S         1.82%  █
  3. E         0.71%
  ─────────────────────────────────────

  Predicted Sign : A
  Confidence     : 97.23%
```

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `SPACE` | Add a space between words |
| `BACKSPACE` | Delete the last character |
| `C` | Clear the entire sentence |
| `S` | Save the sentence to a text file |
| `Q` | Quit the application |

---

## Model Architecture

The CNN has **4 convolutional blocks** followed by a classifier head:

```
Input: 64×64×1 (grayscale image)
│
├── Block 1: Conv2D(32) → Conv2D(32) → MaxPool → BatchNorm
├── Block 2: Conv2D(64) → Conv2D(64) → MaxPool → BatchNorm
├── Block 3: Conv2D(128) → Conv2D(128) → MaxPool → BatchNorm
├── Block 4: Conv2D(256) → MaxPool → BatchNorm
│
├── GlobalAveragePooling2D
├── Dense(512, ReLU)
├── Dropout(0.4)
└── Dense(28, Softmax) ← 28 output classes
```

**Why these design choices?**
- `BatchNormalization` — speeds up training and makes learning stable
- `GlobalAveragePooling2D` — reduces overfitting vs Flatten
- `Dropout(0.4)` — prevents memorisation; forces generalisation
- `L2 regularisation` on first Conv2D — penalises very large weights

**Total parameters:** ~1.8 million (small enough to run in real time)

---

## ASL Signs Supported

The model recognises all **26 English letters (A–Z)** plus two special classes:

| Class | Description |
|-------|-------------|
| A–Z | American Sign Language hand shapes |
| SPACE | Open hand / flat palm — inserts a space |
| NOTHING | No hand visible — no action taken |

**ASL Quick Reference:**

```
A = closed fist, thumb on side
B = four fingers up, thumb folded
C = curved hand like letter C
D = index finger up, others curved
...
```

> Full ASL alphabet charts are freely available at [lifeprint.com](https://www.lifeprint.com/asl101/pages-signs/alphabets/asl-alphabet.htm)

---

## Troubleshooting

### Camera not opening
```
[ERROR] Cannot open camera index 0.
```
**Fix:** Try a different camera index: `python src/app.py --camera 1`

---

### Module not found error
```
ModuleNotFoundError: No module named 'cv2'
```
**Fix:** Make sure your virtual environment is active, then reinstall:
```bash
pip install -r requirements.txt
```

---

### Model not found warning
```
[WARN] No trained model found. Creating an untrained model.
```
**Fix:** You need to train first: `python src/train.py`

---

### Low accuracy / wrong predictions
- Make sure lighting is good (avoid back-lighting)
- Hold your hand steady inside the green box
- Collect more training images: `python src/collect_data.py --samples 400`
- Train with augmentation: `python src/preprocess.py --augment`

---

### TensorFlow installation fails on older hardware
Try the CPU-only version:
```bash
pip install tensorflow-cpu
```

---

## About KKR Gen AI Innovations

**KKR Gen AI Innovations** is a global IT solutions provider combining design expertise with innovative technology, dedicated to helping businesses harness the power of AI to transform and thrive.

**Our Services:**
- AI Solutions & Machine Learning
- Data Analytics
- Software & App Development
- Cloud Management
- Corporate Training & Kids AI Learning Programs

### Connect With Us

| Platform | Link |
|----------|------|
| Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/) |
| LinkedIn | [KKR Gen AI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| Facebook | [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations) |
| Twitter / X | [@kkr_genai_](https://x.com/kkr_genai_) |
| WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| Email | info@kkrgenaiinnovations.com |

---

## License

MIT License — free to use, modify, and distribute with attribution.

---

> *"Turn ambitious visions into tangible, impactful results."*
> **— KKR Gen AI Innovations, Empowering Tomorrow**
