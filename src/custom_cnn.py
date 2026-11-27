"""Custom CNN built from scratch for eye-state classification.

Run:  python -m src.custom_cnn
Input : 64x64x1 grayscale float image in [0, 1]
Output: P(eye is OPEN) from a sigmoid unit  (closed if < 0.5)
"""
import argparse
import json
import time

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from config import settings
from src.evaluation import plot_history


def build_augmentation() -> keras.Sequential:
    """Random changes applied ONLY while training (switched off automatically at inference)."""
    return keras.Sequential([
        layers.RandomRotation(0.05),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
        layers.RandomContrast(0.2),
    ], name="augmentation")


def build_custom_cnn(img_size: int = settings.IMG_SIZE) -> keras.Model:
    inputs = keras.Input(shape=(img_size, img_size, 1), name="eye_image")
    x = build_augmentation()(inputs)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)    # edges, simple lines
    x = layers.MaxPooling2D()(x)                                      # 64 -> 32
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)    # eyelid / iris shapes
    x = layers.MaxPooling2D()(x)                                      # 32 -> 16
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)   # higher-level eye parts
    x = layers.MaxPooling2D()(x)                                      # 16 -> 8
    x = layers.GlobalAveragePooling2D()(x)                            # 8x8x128 -> 128
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)                                        # fights overfitting
    outputs = layers.Dense(1, activation="sigmoid", name="p_open")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def fit_model(model, name, save_path, data, epochs, batch_size, lr=1e-3, patience=4):
    """Shared training routine (also used by the MobileNetV2 module)."""
    keras.utils.set_random_seed(settings.RANDOM_SEED)
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    t0 = time.perf_counter()
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                     batch_size=batch_size, callbacks=callbacks, verbose=2)
    train_time = time.perf_counter() - t0
    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    return hist.history, train_time


def save_history(name, history, train_time, extra=None):
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    info = {"history": {k: [float(v) for v in vals] for k, vals in history.items()},
            "train_time_s": float(train_time), "epochs_run": len(history["loss"])}
    if extra:
        info.update(extra)
    slug = name.lower().replace(" ", "_")
    (settings.REPORTS_DIR / f"{slug}_history.json").write_text(json.dumps(info, indent=2))
    plot_history(name, info["history"])


def train_custom_cnn(epochs=settings.EPOCHS_CUSTOM, batch_size=settings.BATCH_SIZE, data=None):
    from src.preprocessing import load_eye_arrays
    data = data or load_eye_arrays()
    model = build_custom_cnn()
    model.summary()
    history, secs = fit_model(model, "Custom CNN", settings.CUSTOM_CNN_PATH, data, epochs, batch_size)
    save_history("Custom CNN", history, secs)
    print(f"Saved {settings.CUSTOM_CNN_PATH}  (training time {secs:.1f}s)")
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=settings.EPOCHS_CUSTOM)
    ap.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    a = ap.parse_args()
    train_custom_cnn(a.epochs, a.batch_size)
