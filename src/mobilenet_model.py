"""MobileNetV2 transfer-learning model for eye-state classification.

Run:  python -m src.mobilenet_model [--fine-tune]
The model accepts the SAME 64x64x1 input as the custom CNN. Inside the model the
image is repeated to 3 channels, resized to 96x96 and rescaled to [-1, 1], which is
what MobileNetV2 expects. Pretrained ImageNet weights are downloaded on first use
(internet connection required).
"""
import argparse

from tensorflow import keras
from tensorflow.keras import layers

from config import settings
from src.custom_cnn import build_augmentation, fit_model, save_history


def build_mobilenet(img_size=settings.IMG_SIZE, target=settings.MOBILENET_IMG_SIZE,
                    weights="imagenet", freeze_base=True) -> keras.Model:
    inputs = keras.Input(shape=(img_size, img_size, 1), name="eye_image")
    x = build_augmentation()(inputs)
    x = layers.Concatenate()([x, x, x])                    # gray -> 3 channels
    x = layers.Resizing(target, target)(x)                 # 64 -> 96
    x = layers.Rescaling(2.0, offset=-1.0)(x)              # [0,1] -> [-1,1]
    base = keras.applications.MobileNetV2(input_shape=(target, target, 3),
                                          include_top=False, weights=weights)
    base.trainable = not freeze_base
    x = base(x, training=False)                            # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_open")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_eye")


def unfreeze_top(model: keras.Model, n_layers: int = 30) -> None:
    base = next(l for l in model.layers if isinstance(l, keras.Model) and "mobilenet" in l.name.lower())
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False


def train_mobilenet(epochs=settings.EPOCHS_MOBILENET, batch_size=settings.BATCH_SIZE,
                    fine_tune=False, weights="imagenet", data=None):
    from src.preprocessing import load_eye_arrays
    data = data or load_eye_arrays()
    model = build_mobilenet(weights=weights)
    model.summary()
    history, secs = fit_model(model, "MobileNetV2", settings.MOBILENET_PATH, data, epochs, batch_size)
    if fine_tune:
        print("Fine-tuning the top 30 MobileNetV2 layers with a small learning rate...")
        unfreeze_top(model, 30)
        h2, secs2 = fit_model(model, "MobileNetV2", settings.MOBILENET_PATH, data,
                              max(3, epochs // 2), batch_size, lr=1e-5)
        for k in history:
            history[k] = list(history[k]) + list(h2[k])
        secs += secs2
    save_history("MobileNetV2", history, secs, {"fine_tuned": bool(fine_tune)})
    print(f"Saved {settings.MOBILENET_PATH}  (training time {secs:.1f}s)")
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=settings.EPOCHS_MOBILENET)
    ap.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    ap.add_argument("--fine-tune", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="debug only: random weights instead of ImageNet")
    a = ap.parse_args()
    train_mobilenet(a.epochs, a.batch_size, a.fine_tune, None if a.no_pretrained else "imagenet")
