"""OpenCV face detector with automatic Haar cascade discovery and safe fallback."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _find_haar_cascade(custom_path: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if custom_path:
        candidates.append(Path(custom_path))
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        base = Path(cv2.data.haarcascades)
        candidates.append(base / "haarcascade_frontalface_default.xml")
        candidates.append(base / "haarcascade_frontalface_alt2.xml")
    for path in candidates:
        if path.is_file():
            return path
    return None


class FaceDetector:
    """Detects face bounding boxes `(x, y, w, h)` using OpenCV Haar cascades.

    If no cascade XML is available in the local OpenCV build (e.g., stripped
    wheels), or when ``fallback_full_frame=True`` on pre-cropped face images,
    it gracefully returns the full image ROI so inference continues to work.
    """

    def __init__(self, cascade_path: str | Path | None = None, fallback_full_frame: bool = True) -> None:
        self.fallback_full_frame = fallback_full_frame
        self.cascade_path = _find_haar_cascade(cascade_path)
        self.classifier = None
        if self.cascade_path is not None and hasattr(cv2, "CascadeClassifier"):
            clf = cv2.CascadeClassifier(str(self.cascade_path))
            if not clf.empty():
                self.classifier = clf

    @property
    def backend(self) -> str:
        return "haar_cascade" if self.classifier is not None else "full_frame_fallback"

    def detect(
        self,
        image: np.ndarray,
        scale_factor: float = 1.15,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (32, 32),
    ) -> list[tuple[int, int, int, int]]:
        """Return list of `(x, y, w, h)` boxes for detected faces."""
        h, w = image.shape[:2]
        if self.classifier is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            boxes = self.classifier.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size,
            )
            if len(boxes) > 0:
                return [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in boxes]

        if self.fallback_full_frame:
            return [(0, 0, int(w), int(h))]
        return []
