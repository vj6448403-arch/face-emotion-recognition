"""Classical CV feature extraction for fast baseline emotion classification."""

from __future__ import annotations

import cv2
import numpy as np


def extract_gradient_features(face_tensor: np.ndarray, grid: tuple[int, int] = (4, 4), bins: int = 8) -> np.ndarray:
    """Compute a compact spatial gradient orientation histogram + intensity stats.

    Accepts a single `(H, W)` or `(H, W, 1)` normalized float32 face crop.
    """
    img = face_tensor.squeeze()
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {face_tensor.shape}")

    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.float32)
    gx = cv2.Sobel(img_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_u8, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)

    h, w = img_u8.shape
    rows, cols = grid
    ch, cw = h // rows, w // cols

    feats: list[np.ndarray] = []
    for r in range(rows):
        for c in range(cols):
            patch_mag = mag[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            patch_ang = ang[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            patch_int = img[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            hist, _ = np.histogram(patch_ang, bins=bins, range=(0.0, 180.0), weights=patch_mag)
            norm = float(np.linalg.norm(hist)) + 1e-6
            feats.append((hist / norm).astype(np.float32))
            feats.append(np.array([float(patch_int.mean()), float(patch_int.std())], dtype=np.float32))

    # Add upper-vs-lower vertical symmetry difference (useful for brow vs mouth cues).
    half = h // 2
    sym_diff = np.array(
        [
            float(img[:half, :].mean() - img[half:, :].mean()),
            float(np.abs(img[:, : w // 2] - img[:, w // 2 :][:, ::-1]).mean()),
        ],
        dtype=np.float32,
    )
    feats.append(sym_diff)
    return np.concatenate(feats, axis=0)


def extract_batch_features(images: np.ndarray) -> np.ndarray:
    """Convert `(N, H, W, 1)` image batch to `(N, D)` feature matrix."""
    return np.vstack([extract_gradient_features(img) for img in images])
