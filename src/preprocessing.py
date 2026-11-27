"""Image preprocessing and dataset preparation for eye-state classification.

Run:  python -m src.preprocessing
Expects the MRL Eye Dataset (or any open/closed eye images) under data/eye_dataset/.

MRL file names look like  s0001_00001_0_0_1_0_0_01.png :
  subject, image id, gender, glasses, EYE STATE (0 closed, 1 open),
  reflections, lighting, sensor.
We split by SUBJECT so the same person never appears in train and test
(otherwise the model could "memorise faces" and the test score would be inflated).
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import settings

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
MRL_PATTERN = re.compile(r"^(s\d+)_\d+_\d+_\d+_([01])_\d+_\d+_\d+", re.IGNORECASE)

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# --------------------------------------------------------------------------
# Core preprocessing function (used in training AND in the live webcam app)
# --------------------------------------------------------------------------
def to_gray_resized(img, size: int = settings.IMG_SIZE) -> np.ndarray:
    """BGR or gray image -> grayscale uint8 (size x size)."""
    if img is None or getattr(img, "size", 0) == 0:
        raise ValueError("Empty image passed to preprocessing.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def normalize_gray(gray: np.ndarray, use_clahe: bool = settings.USE_CLAHE,
                   blur: bool = False) -> np.ndarray:
    """Grayscale uint8 (size x size) -> float32 (size, size, 1) in [0, 1]."""
    if blur:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if use_clahe:
        gray = _clahe.apply(gray)
    return (gray.astype(np.float32) / 255.0)[..., np.newaxis]


def preprocess_eye(img, size: int = settings.IMG_SIZE, use_clahe: bool = settings.USE_CLAHE,
                   blur: bool = False) -> np.ndarray:
    """Full pipeline for ONE eye image: gray -> resize -> (blur) -> CLAHE -> normalise."""
    return normalize_gray(to_gray_resized(img, size), use_clahe, blur)


def preprocess_batch(gray_images: np.ndarray) -> np.ndarray:
    """Stored uint8 array (N, 64, 64) -> float32 array (N, 64, 64, 1)."""
    return np.stack([normalize_gray(g) for g in gray_images]).astype(np.float32)


# --------------------------------------------------------------------------
# Dataset discovery
# --------------------------------------------------------------------------
def find_images(root: Path):
    return [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()]


def parse_sample(path: Path):
    """Return (label, subject) or None. label: 0 closed, 1 open. subject may be None."""
    match = MRL_PATTERN.match(path.name)
    if match:
        return int(match.group(2)), match.group(1).lower()
    parts = [p.lower() for p in path.parts[-4:-1]]
    for part in reversed(parts):          # check "closed" before "open"
        if "close" in part:
            return settings.CLOSED, None
        if "open" in part:
            return settings.OPEN, None
    return None


def _sample(items, n, rng):
    items = list(items)
    rng.shuffle(items)
    return items[:n]


def _read_gray(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, (settings.IMG_SIZE, settings.IMG_SIZE), interpolation=cv2.INTER_AREA)


def build_dataset(max_train_per_class=settings.MAX_TRAIN_PER_CLASS,
                  max_eval_per_class=settings.MAX_EVAL_PER_CLASS,
                  seed=settings.RANDOM_SEED, root: Path = settings.EYE_DATASET_DIR,
                  out_path: Path = settings.EYE_NPZ_PATH) -> dict:
    """Scan images, split by subject, sample a balanced subset, save a compressed .npz."""
    rng = random.Random(seed)
    files = find_images(root)
    samples = []
    for p in files:
        parsed = parse_sample(p)
        if parsed is not None:
            samples.append((p, parsed[0], parsed[1]))
    if not samples:
        raise FileNotFoundError(
            f"No labelled eye images found under {root}.\n"
            "Download the MRL Eye Dataset and extract it inside data/eye_dataset/ "
            "(see README.md, section 'Dataset').")

    subjects = sorted({s for _, _, s in samples if s})
    warnings = []
    split_of = {}
    if len(subjects) >= 6:
        rng.shuffle(subjects)
        n_test = max(1, round(len(subjects) * settings.SPLIT_FRACTIONS[2]))
        n_val = max(1, round(len(subjects) * settings.SPLIT_FRACTIONS[1]))
        for i, s in enumerate(subjects):
            split_of[s] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        method = "subject-wise split (no person appears in two splits)"
        by_split = defaultdict(lambda: defaultdict(list))
        for p, label, subj in samples:
            by_split[split_of[subj]][label].append(p)
    else:
        method = "random stratified split"
        warnings.append("Subject IDs were not found in the file names, so images of the same "
                        "person may appear in several splits (possible data leakage). "
                        "Test scores may be optimistic.")
        by_split = defaultdict(lambda: defaultdict(list))
        per_label = defaultdict(list)
        for p, label, _ in samples:
            per_label[label].append(p)
        for label, items in per_label.items():
            rng.shuffle(items)
            n = len(items)
            a = int(n * settings.SPLIT_FRACTIONS[0])
            b = a + int(n * settings.SPLIT_FRACTIONS[1])
            by_split["train"][label] = items[:a]
            by_split["val"][label] = items[a:b]
            by_split["test"][label] = items[b:]

    arrays, counts = {}, {}
    for split, cap in (("train", max_train_per_class), ("val", max_eval_per_class),
                       ("test", max_eval_per_class)):
        # balance classes: use the same number of images per class
        n = min(cap, *(len(by_split[split][c]) for c in (0, 1)))
        X, y = [], []
        for label in (settings.CLOSED, settings.OPEN):
            for p in _sample(by_split[split][label], n, rng):
                img = _read_gray(p)
                if img is not None:
                    X.append(img)
                    y.append(label)
        order = list(range(len(X)))
        rng.shuffle(order)
        arrays[f"X_{split}"] = np.array([X[i] for i in order], dtype=np.uint8)
        arrays[f"y_{split}"] = np.array([y[i] for i in order], dtype=np.uint8)
        counts[split] = {"closed": int((arrays[f"y_{split}"] == 0).sum()),
                         "open": int((arrays[f"y_{split}"] == 1).sum())}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    summary = {"images_found": len(samples), "subjects_found": len(subjects),
               "split_method": method, "counts": counts, "warnings": warnings,
               "image_size": settings.IMG_SIZE}
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (settings.REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_eye_arrays(path: Path = settings.EYE_NPZ_PATH):
    """Return dict split -> (X float32 (N,64,64,1), y float32 (N,)). """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run:  python -m src.preprocessing")
    data = np.load(path)
    out = {}
    for split in ("train", "val", "test"):
        out[split] = (preprocess_batch(data[f"X_{split}"]), data[f"y_{split}"].astype(np.float32))
    return out


# --------------------------------------------------------------------------
# Exploration plots
# --------------------------------------------------------------------------
def save_exploration_plots(path: Path = settings.EYE_NPZ_PATH) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(path)
    settings.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    X, y = data["X_train"], data["y_train"]
    for row, label, name in ((0, 1, "Open"), (1, 0, "Closed")):
        idx = np.where(y == label)[0][:8]
        for col, i in enumerate(idx):
            axes[row, col].imshow(X[i], cmap="gray")
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_title(name, loc="left")
    fig.suptitle("Sample eye images (training split)")
    fig.tight_layout()
    fig.savefig(settings.GRAPHS_DIR / "sample_eyes.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    splits = ["train", "val", "test"]
    closed = [int((data[f"y_{s}"] == 0).sum()) for s in splits]
    opened = [int((data[f"y_{s}"] == 1).sum()) for s in splits]
    xs = np.arange(3)
    ax.bar(xs - 0.2, closed, 0.4, label="Closed")
    ax.bar(xs + 0.2, opened, 0.4, label="Open")
    ax.set_xticks(xs, splits)
    ax.set_ylabel("Images")
    ax.set_title("Class distribution per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(settings.GRAPHS_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Prepare the eye dataset")
    ap.add_argument("--max-train-per-class", type=int, default=settings.MAX_TRAIN_PER_CLASS)
    ap.add_argument("--max-eval-per-class", type=int, default=settings.MAX_EVAL_PER_CLASS)
    args = ap.parse_args()
    summary = build_dataset(args.max_train_per_class, args.max_eval_per_class)
    save_exploration_plots()
    print(json.dumps(summary, indent=2))
    print(f"\nSaved {settings.EYE_NPZ_PATH}\nSaved sample plots to {settings.GRAPHS_DIR}")


if __name__ == "__main__":
    main()
