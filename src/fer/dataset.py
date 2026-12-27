"""Dataset loading for FER-2013 directories and deterministic synthetic smoke-test data."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .labels import EMOTIONS, LABEL_TO_INDEX
from .preprocess import DEFAULT_IMG_SIZE, preprocess_face

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_fer_directory(
    split_dir: str | Path,
    img_size: int = DEFAULT_IMG_SIZE,
    max_per_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load images from `<split_dir>/<emotion>/*.png|jpg` (standard FER-2013 layout)."""
    root = Path(split_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {root}")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for emotion in EMOTIONS:
        cls_dir = root / emotion
        if not cls_dir.is_dir():
            continue
        files = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if max_per_class is not None:
            files = files[:max_per_class]
        for fp in files:
            img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            xs.append(preprocess_face(img, img_size=img_size))
            ys.append(LABEL_TO_INDEX[emotion])

    if not xs:
        raise ValueError(f"No valid emotion images found under {root}")
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int32)


def draw_synthetic_expression(
    emotion: str,
    rng: np.random.Generator,
    img_size: int = 96,
) -> np.ndarray:
    """Render a stylized face sketch expressing one of the 7 FER emotions.

    Used strictly for smoke-testing, unit tests, and visual demos when the
    external FER-2013 dataset has not been downloaded yet.
    """
    bg = int(rng.integers(25, 50))
    canvas = np.full((img_size, img_size), bg, dtype=np.uint8)
    s = img_size / 96.0

    # Mild pose & lighting jitter.
    dx = int(rng.integers(-3, 4) * s)
    dy = int(rng.integers(-3, 4) * s)
    cx, cy = int(48 * s) + dx, int(48 * s) + dy
    face_val = int(rng.integers(195, 232))
    ink = int(rng.integers(18, 45))

    # Face oval.
    cv2.ellipse(canvas, (cx, cy), (int(31 * s), int(38 * s)), 0, 0, 360, face_val, -1)
    cv2.ellipse(canvas, (cx, cy), (int(31 * s), int(38 * s)), 0, 0, 360, max(0, ink + 25), max(1, int(2 * s)))

    eye_y = cy - int(10 * s)
    lx, rx = cx - int(12 * s), cx + int(12 * s)
    brow_y = eye_y - int(8 * s)
    mouth_y = cy + int(16 * s)
    thick = max(2, int(2.6 * s))

    # Eyes
    if emotion == "surprise":
        r = max(3, int(5.5 * s))
        cv2.circle(canvas, (lx, eye_y), r, ink, 2)
        cv2.circle(canvas, (rx, eye_y), r, ink, 2)
    elif emotion == "fear":
        cv2.circle(canvas, (lx, eye_y), max(2, int(4.5 * s)), ink, 2)
        cv2.circle(canvas, (rx, eye_y), max(2, int(4.5 * s)), ink, 2)
        cv2.circle(canvas, (lx, eye_y), max(1, int(1.6 * s)), ink, -1)
        cv2.circle(canvas, (rx, eye_y), max(1, int(1.6 * s)), ink, -1)
    elif emotion == "disgust":
        cv2.line(canvas, (lx - int(5 * s), eye_y), (lx + int(5 * s), eye_y + int(1 * s)), ink, thick)
        cv2.line(canvas, (rx - int(5 * s), eye_y + int(1 * s)), (rx + int(5 * s), eye_y), ink, thick)
    else:
        cv2.circle(canvas, (lx, eye_y), max(2, int(3.2 * s)), ink, -1)
        cv2.circle(canvas, (rx, eye_y), max(2, int(3.2 * s)), ink, -1)

    # Eyebrows
    if emotion == "angry":
        cv2.line(canvas, (lx - int(7 * s), brow_y - int(3 * s)), (lx + int(6 * s), brow_y + int(4 * s)), ink, thick)
        cv2.line(canvas, (rx - int(6 * s), brow_y + int(4 * s)), (rx + int(7 * s), brow_y - int(3 * s)), ink, thick)
    elif emotion in {"sad", "fear"}:
        lift = int(4 * s) if emotion == "fear" else int(3 * s)
        cv2.line(canvas, (lx - int(7 * s), brow_y + lift), (lx + int(6 * s), brow_y - lift), ink, thick)
        cv2.line(canvas, (rx - int(6 * s), brow_y - lift), (rx + int(7 * s), brow_y + lift), ink, thick)
    elif emotion == "surprise":
        cv2.ellipse(canvas, (lx, brow_y - int(2 * s)), (int(7 * s), int(3 * s)), 0, 180, 360, ink, thick)
        cv2.ellipse(canvas, (rx, brow_y - int(2 * s)), (int(7 * s), int(3 * s)), 0, 180, 360, ink, thick)
    elif emotion == "disgust":
        cv2.line(canvas, (lx - int(7 * s), brow_y + int(2 * s)), (lx + int(6 * s), brow_y - int(1 * s)), ink, thick)
        cv2.line(canvas, (rx - int(6 * s), brow_y + int(3 * s)), (rx + int(7 * s), brow_y), ink, thick)
    else:
        cv2.line(canvas, (lx - int(6 * s), brow_y), (lx + int(6 * s), brow_y), ink, max(1, int(2 * s)))
        cv2.line(canvas, (rx - int(6 * s), brow_y), (rx + int(6 * s), brow_y), ink, max(1, int(2 * s)))

    # Nose cue
    cv2.line(canvas, (cx, eye_y + int(5 * s)), (cx, cy + int(5 * s)), max(0, ink + 45), max(1, int(1.6 * s)))

    # Mouth
    if emotion == "happy":
        cv2.ellipse(canvas, (cx, mouth_y - int(4 * s)), (int(14 * s), int(10 * s)), 0, 10, 170, ink, thick)
    elif emotion == "sad":
        cv2.ellipse(canvas, (cx, mouth_y + int(9 * s)), (int(12 * s), int(8 * s)), 0, 195, 345, ink, thick)
    elif emotion == "surprise":
        cv2.ellipse(canvas, (cx, mouth_y + int(1 * s)), (int(7 * s), int(9 * s)), 0, 0, 360, ink, thick)
    elif emotion == "angry":
        cv2.rectangle(canvas, (cx - int(12 * s), mouth_y - int(3 * s)), (cx + int(12 * s), mouth_y + int(4 * s)), ink, thick)
        cv2.line(canvas, (cx - int(11 * s), mouth_y), (cx + int(11 * s), mouth_y), ink, max(1, int(1.4 * s)))
    elif emotion == "fear":
        cv2.ellipse(canvas, (cx, mouth_y + int(2 * s)), (int(11 * s), int(6 * s)), 0, 0, 360, ink, thick)
    elif emotion == "disgust":
        pts = np.array(
            [
                [cx - int(12 * s), mouth_y + int(3 * s)],
                [cx - int(4 * s), mouth_y - int(2 * s)],
                [cx + int(4 * s), mouth_y + int(3 * s)],
                [cx + int(12 * s), mouth_y - int(2 * s)],
            ],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], False, ink, thick)
    else:  # neutral
        cv2.line(canvas, (cx - int(11 * s), mouth_y), (cx + int(11 * s), mouth_y), ink, thick)

    # Subtle Gaussian noise so samples aren't identical.
    noise = rng.normal(0, 6.0, canvas.shape)
    noisy = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def generate_synthetic_dataset(
    samples_per_class: int = 80,
    img_size: int = DEFAULT_IMG_SIZE,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(X, y)` balanced synthetic expression tensors for smoke-testing."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for idx, emotion in enumerate(EMOTIONS):
        for _ in range(samples_per_class):
            raw = draw_synthetic_expression(emotion, rng=rng, img_size=96)
            xs.append(preprocess_face(raw, img_size=img_size))
            ys.append(idx)

    order = rng.permutation(len(xs))
    return np.stack(xs, axis=0)[order], np.asarray(ys, dtype=np.int32)[order]
