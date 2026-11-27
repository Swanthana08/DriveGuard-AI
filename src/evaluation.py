"""Model evaluation, plots and comparison.

Run:  python -m src.evaluation      (after both models are trained)

IMPORTANT: every number comes from running the models on the held-out test split.
Precision / recall / F1 are reported for the CLOSED-eye class, because missing
a closed eye is the safety-relevant error.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from config import settings

CLASS_NAMES = ["Open", "Closed"]


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def plot_history(name: str, history: dict) -> None:
    """Training/validation accuracy and loss curves."""
    settings.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["accuracy"], label="Training accuracy")
    axes[0].plot(epochs, history["val_accuracy"], label="Validation accuracy")
    axes[0].set_title(f"{name} - accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["loss"], label="Training loss")
    axes[1].plot(epochs, history["val_loss"], label="Validation loss")
    axes[1].set_title(f"{name} - loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(settings.GRAPHS_DIR / f"{_slug(name)}_training_curves.png", dpi=120)
    plt.close(fig)


def evaluate_model(name: str, model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate on the test split; saves confusion matrix + classification report."""
    settings.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model.predict(X_test[:8], verbose=0)                      # warm-up
    t0 = time.perf_counter()
    p_open = model.predict(X_test, batch_size=64, verbose=0).ravel()
    batch_ms = (time.perf_counter() - t0) * 1000 / len(X_test)

    n_single = min(100, len(X_test))                           # real-time-like latency
    model(X_test[:1], training=False)
    t0 = time.perf_counter()
    for i in range(n_single):
        model(X_test[i:i + 1], training=False).numpy()
    single_ms = (time.perf_counter() - t0) * 1000 / n_single

    y_closed = (y_test == settings.CLOSED).astype(int)         # positive class = Closed
    pred_closed = (p_open < 0.5).astype(int)
    cm = confusion_matrix(y_closed, pred_closed, labels=[0, 1])  # rows: true Open, Closed

    result = {
        "accuracy": float(accuracy_score(y_closed, pred_closed)),
        "precision_closed": float(precision_score(y_closed, pred_closed, zero_division=0)),
        "recall_closed": float(recall_score(y_closed, pred_closed, zero_division=0)),
        "f1_closed": float(f1_score(y_closed, pred_closed, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "pred_ms_per_image_batch": float(batch_ms),
        "pred_ms_single_image": float(single_ms),
        "n_test": int(len(y_test)),
    }

    report = classification_report(y_closed, pred_closed, target_names=CLASS_NAMES,
                                   digits=4, zero_division=0)
    (settings.REPORTS_DIR / f"{_slug(name)}_classification_report.txt").write_text(
        f"{name} - test set ({len(y_test)} images)\n\n{report}")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name} - confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(settings.GRAPHS_DIR / f"{_slug(name)}_confusion_matrix.png", dpi=120)
    plt.close(fig)
    return result


def compare_models(results: dict) -> None:
    """Comparison table (CSV) and bar charts for all evaluated models."""
    rows = []
    for name, r in results.items():
        rows.append({"Model": name, "Accuracy": r["accuracy"], "Precision (closed)": r["precision_closed"],
                     "Recall (closed)": r["recall_closed"], "F1 (closed)": r["f1_closed"],
                     "Training time (s)": r.get("train_time_s"),
                     "Predict ms/img (batch)": r["pred_ms_per_image_batch"],
                     "Predict ms/img (single)": r["pred_ms_single_image"]})
    df = pd.DataFrame(rows)
    df.to_csv(settings.REPORTS_DIR / "model_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    metrics = ["Accuracy", "Precision (closed)", "Recall (closed)", "F1 (closed)"]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(df), 1)
    for i, row in df.iterrows():
        axes[0].bar(x + i * width, [row[m] for m in metrics], width, label=row["Model"])
    axes[0].set_xticks(x + width * (len(df) - 1) / 2, metrics, rotation=15)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Classification metrics (test set)")
    axes[0].legend()

    t = df["Training time (s)"].fillna(0)
    axes[1].bar(df["Model"], t, color="#7f9cf5")
    axes[1].set_ylabel("Training time (s)")
    axes[1].set_title("Training time")
    ax2 = axes[1].twinx()
    ax2.plot(df["Model"], df["Predict ms/img (single)"], "o-", color="#e8590c")
    ax2.set_ylabel("Single-image prediction (ms)", color="#e8590c")
    fig.tight_layout()
    fig.savefig(settings.GRAPHS_DIR / "model_comparison.png", dpi=120)
    plt.close(fig)


def load_train_info(name: str) -> dict:
    path = settings.REPORTS_DIR / f"{_slug(name)}_history.json"
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    from tensorflow import keras
    from src.preprocessing import load_eye_arrays

    data = load_eye_arrays()
    X_test, y_test = data["test"]
    results = {}
    for name, path in settings.MODEL_PATHS.items():
        if not path.exists():
            print(f"[skip] {name}: {path.name} not found (train it first)")
            continue
        model = keras.models.load_model(path, compile=False)
        res = evaluate_model(name, model, X_test, y_test)
        info = load_train_info(name)
        res["train_time_s"] = info.get("train_time_s")
        res["epochs_run"] = info.get("epochs_run")
        results[name] = res
        print(f"{name}: accuracy={res['accuracy']:.4f} F1(closed)={res['f1_closed']:.4f}")
    if not results:
        raise SystemExit("No trained models found in models/. Run:  python train_models.py")
    settings.METRICS_PATH.write_text(json.dumps(results, indent=2))
    compare_models(results)
    print(f"Saved {settings.METRICS_PATH} and graphs in {settings.GRAPHS_DIR}")


if __name__ == "__main__":
    main()
