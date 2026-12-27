"""Unified image annotation and real-time OpenCV webcam inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np

from .detector import FaceDetector
from .features import extract_gradient_features
from .labels import EMOTIONS, EMOTION_COLORS_BGR
from .preprocess import DEFAULT_IMG_SIZE, preprocess_face


class EmotionPredictor:
    """Predict facial emotions using either a Keras CNN (`.keras`/`.h5`) or sklearn baseline (`.joblib`)."""

    def __init__(
        self,
        backend: str,
        model: Any,
        detector: FaceDetector | None = None,
        img_size: int = DEFAULT_IMG_SIZE,
    ) -> None:
        if backend not in {"cnn", "baseline"}:
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.backend = backend
        self.model = model
        self.detector = detector or FaceDetector()
        self.img_size = img_size

    @classmethod
    def from_file(cls, model_path: str | Path, detector: FaceDetector | None = None) -> "EmotionPredictor":
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        if path.suffix.lower() in {".keras", ".h5"}:
            from tensorflow import keras

            return cls("cnn", keras.models.load_model(str(path)), detector=detector)
        if path.suffix.lower() == ".joblib":
            return cls("baseline", joblib.load(str(path)), detector=detector)
        raise ValueError(f"Unsupported model extension: {path.suffix}")

    def predict_face_tensor(self, face_tensor: np.ndarray) -> dict[str, Any]:
        if self.backend == "cnn":
            probs = np.asarray(self.model.predict(face_tensor[np.newaxis, ...], verbose=0)[0], dtype=np.float32)
        else:
            feats = extract_gradient_features(face_tensor)[np.newaxis, :]
            probs = np.asarray(self.model.predict_proba(feats)[0], dtype=np.float32)

        idx = int(np.argmax(probs))
        return {
            "emotion": EMOTIONS[idx],
            "confidence": round(float(probs[idx]), 4),
            "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(EMOTIONS, probs)},
        }

    def analyze_image(self, image: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Detect faces, predict emotions, and draw labeled boxes on a copy of the image."""
        annotated = image.copy()
        if annotated.ndim == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

        boxes = self.detector.detect(annotated)
        detections: list[dict[str, Any]] = []
        for (x, y, w, h) in boxes:
            crop = annotated[y : y + h, x : x + w]
            if crop.size == 0:
                continue
            tensor = preprocess_face(crop, img_size=self.img_size)
            pred = self.predict_face_tensor(tensor)
            color = EMOTION_COLORS_BGR.get(pred["emotion"], (255, 255, 255))
            label_text = f"{pred['emotion'].upper()} {pred['confidence'] * 100:.0f}%"

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            text_y = max(18, y - 8)
            cv2.putText(annotated, label_text, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            detections.append({"bbox": [x, y, w, h], **pred})

        return detections, annotated

    def run_webcam(self, camera_index: int = 0) -> None:
        """Run real-time emotion recognition from a webcam until 'q' is pressed."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_index}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                _, annotated = self.analyze_image(frame)
                cv2.imshow("Face Emotion Recognition (press q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
