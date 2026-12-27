"""Face ROI preprocessing: grayscale, CLAHE contrast enhancement, resize, and normalization."""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_IMG_SIZE = 48


def preprocess_face(
    face_roi: np.ndarray,
    img_size: int = DEFAULT_IMG_SIZE,
    use_clahe: bool = True,
) -> np.ndarray:
    """Convert a face crop to normalized float32 tensor of shape `(img_size, img_size, 1)`."""
    if face_roi.ndim == 3:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_roi.copy()

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        resized = clahe.apply(resized)

    normalized = resized.astype(np.float32) / 255.0
    return normalized[..., np.newaxis]


def load_image_bgr(path: str) -> np.ndarray:
    """Read an image file in BGR format using OpenCV."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img
