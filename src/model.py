"""
CNN Model Architecture for Sign Language Recognition
KKR Gen AI Innovations | https://kkrgenaiinnovations.com/
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


# ─────────────────────────────────────────────────────────
#  Signs the model recognises (ASL A-Z + SPACE + NOTHING)
# ─────────────────────────────────────────────────────────
SIGN_LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z', 'SPACE', 'NOTHING'
]
NUM_CLASSES = len(SIGN_LABELS)
IMG_SIZE    = 64   # pixels (height × width)


def build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 1),
                    num_classes=NUM_CLASSES,
                    dropout_rate=0.4):
    """
    Lightweight CNN tuned for real-time sign language recognition.

    Architecture overview
    ─────────────────────
    Block 1: 32 filters  → MaxPool → BatchNorm
    Block 2: 64 filters  → MaxPool → BatchNorm
    Block 3: 128 filters → MaxPool → BatchNorm
    Block 4: 256 filters → MaxPool → BatchNorm
    Flatten → Dense 512 → Dropout → Dense NUM_CLASSES (softmax)
    """
    model = models.Sequential(name="SignLanguageCNN")

    # ── Block 1 ───────────────────────────────────────────
    model.add(layers.Conv2D(32, (3, 3), activation='relu',
                            padding='same',
                            input_shape=input_shape,
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.BatchNormalization())

    # ── Block 2 ───────────────────────────────────────────
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.BatchNormalization())

    # ── Block 3 ───────────────────────────────────────────
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.BatchNormalization())

    # ── Block 4 ───────────────────────────────────────────
    model.add(layers.Conv2D(256, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.BatchNormalization())

    # ── Classifier head ───────────────────────────────────
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(num_classes, activation='softmax'))

    return model


def compile_model(model, learning_rate=1e-3):
    """Compile with Adam + sparse-categorical-crossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def get_callbacks(checkpoint_path="models/best_model.keras"):
    """Standard training callbacks: checkpoint + early-stopping + LR-reduce."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir='logs/', histogram_freq=1)
    ]


if __name__ == "__main__":
    model = build_cnn_model()
    compile_model(model)
    model.summary()
