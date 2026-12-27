"""Unit tests for the Face Emotion Recognition package."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fer.dataset import draw_synthetic_expression, generate_synthetic_dataset
from fer.detector import FaceDetector
from fer.features import extract_batch_features, extract_gradient_features
from fer.inference import EmotionPredictor
from fer.labels import EMOTIONS
from fer.preprocess import preprocess_face


class TestFERPipeline(unittest.TestCase):
    def test_labels_match_fer2013(self) -> None:
        self.assertEqual(len(EMOTIONS), 7)
        self.assertIn("happy", EMOTIONS)
        self.assertIn("surprise", EMOTIONS)

    def test_preprocess_shape_and_range(self) -> None:
        rng = np.random.default_rng(1)
        raw = draw_synthetic_expression("happy", rng=rng, img_size=96)
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        tensor = preprocess_face(bgr, img_size=48)
        self.assertEqual(tensor.shape, (48, 48, 1))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_detector_fallback_returns_valid_box(self) -> None:
        detector = FaceDetector(fallback_full_frame=True)
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        boxes = detector.detect(img)
        self.assertGreaterEqual(len(boxes), 1)
        x, y, w, h = boxes[0]
        self.assertEqual((x, y, w, h), (0, 0, 120, 100))

    def test_gradient_features_consistent_dim(self) -> None:
        rng = np.random.default_rng(2)
        t1 = preprocess_face(draw_synthetic_expression("angry", rng), img_size=48)
        t2 = preprocess_face(draw_synthetic_expression("sad", rng), img_size=48)
        f1 = extract_gradient_features(t1)
        f2 = extract_gradient_features(t2)
        self.assertEqual(f1.shape, f2.shape)
        self.assertFalse(np.isnan(f1).any())

    def test_baseline_train_save_and_predict(self) -> None:
        x, y = generate_synthetic_dataset(samples_per_class=25, seed=9)
        x_tr, x_val, y_tr, y_val = train_test_split(x, y, test_size=0.25, stratify=y, random_state=9)
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(max_iter=500, random_state=9)),
            ]
        )
        clf.fit(extract_batch_features(x_tr), y_tr)
        acc = float(clf.score(extract_batch_features(x_val), y_val))
        self.assertGreaterEqual(acc, 0.85)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "fer_baseline.joblib"
            joblib.dump(clf, model_path)
            predictor = EmotionPredictor.from_file(model_path)
            sample = draw_synthetic_expression("happy", np.random.default_rng(99), img_size=96)
            detections, annotated = predictor.analyze_image(sample)
            self.assertEqual(len(detections), 1)
            self.assertIn(detections[0]["emotion"], EMOTIONS)
            self.assertEqual(annotated.shape[:2], sample.shape[:2])


if __name__ == "__main__":
    unittest.main()
