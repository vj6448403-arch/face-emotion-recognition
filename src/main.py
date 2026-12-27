"""CLI for training, evaluating, and running Face Emotion Recognition (FER-2013 compatible)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fer.dataset import draw_synthetic_expression, generate_synthetic_dataset, load_fer_directory
from fer.features import extract_batch_features
from fer.inference import EmotionPredictor
from fer.labels import EMOTIONS
from fer.model_cnn import train_cnn
from fer.preprocess import load_image_bgr


def _save_sample_grid(out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, len(EMOTIONS), figsize=(14, 2.4))
    fig.patch.set_facecolor("#0f172a")
    for ax, emotion in zip(axes, EMOTIONS):
        img = draw_synthetic_expression(emotion, rng=rng, img_size=128)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(emotion.capitalize(), color="#f8fafc", fontsize=11, pad=6)
        ax.axis("off")
    fig.suptitle("7-Class FER-2013 Emotion Categories (Synthetic Smoke-Test Previews)", color="#cbd5e1", fontsize=12, y=1.04)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_training_curve(history: dict[str, list[float]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#475569")

    ax1.plot(epochs, history["accuracy"], marker="o", color="#38bdf8", label="Train Acc")
    ax1.plot(epochs, history["val_accuracy"], marker="s", color="#34d399", label="Val Acc")
    ax1.set_title("CNN Accuracy", color="#f8fafc")
    ax1.set_xlabel("Epoch", color="#cbd5e1")
    ax1.set_ylabel("Accuracy", color="#cbd5e1")
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    ax2.plot(epochs, history["loss"], marker="o", color="#f472b6", label="Train Loss")
    ax2.plot(epochs, history["val_loss"], marker="s", color="#fbbf24", label="Val Loss")
    ax2.set_title("CNN Loss", color="#f8fafc")
    ax2.set_xlabel("Epoch", color="#cbd5e1")
    ax2.set_ylabel("Loss", color="#cbd5e1")
    ax2.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def _load_data(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    if args.data:
        data_root = Path(args.data)
        train_dir = data_root / "train"
        val_dir = data_root / "test" if (data_root / "test").is_dir() else data_root / "val"
        if train_dir.is_dir() and val_dir.is_dir():
            x_train, y_train = load_fer_directory(train_dir, max_per_class=args.max_per_class)
            x_val, y_val = load_fer_directory(val_dir, max_per_class=args.max_per_class)
            return x_train, y_train, x_val, y_val, "fer_directory"
        x_all, y_all = load_fer_directory(data_root, max_per_class=args.max_per_class)
        x_train, x_val, y_train, y_val = train_test_split(x_all, y_all, test_size=0.2, stratify=y_all, random_state=42)
        return x_train, y_train, x_val, y_val, "fer_directory"

    x_all, y_all = generate_synthetic_dataset(samples_per_class=args.samples_per_class, seed=42)
    x_train, x_val, y_train, y_val = train_test_split(x_all, y_all, test_size=0.25, stratify=y_all, random_state=42)
    return x_train, y_train, x_val, y_val, "synthetic_smoke_test"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Face Emotion Recognition CLI (baseline + Keras CNN).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_grid = sub.add_parser("assets", help="Generate sample expression preview grid.")
    p_grid.add_argument("--out", default="assets/sample_expressions_grid.png")

    p_base = sub.add_parser("train-baseline", help="Train fast gradient-histogram + LogisticRegression baseline.")
    p_base.add_argument("--data", help="Path to FER-2013 dataset directory (optional; defaults to synthetic).")
    p_base.add_argument("--samples-per-class", type=int, default=80)
    p_base.add_argument("--max-per-class", type=int)
    p_base.add_argument("--model-out", default="models/fer_baseline.joblib")

    p_cnn = sub.add_parser("train-cnn", help="Train Keras mini-CNN emotion classifier.")
    p_cnn.add_argument("--data", help="Path to FER-2013 dataset directory (optional; defaults to synthetic).")
    p_cnn.add_argument("--samples-per-class", type=int, default=80)
    p_cnn.add_argument("--max-per-class", type=int)
    p_cnn.add_argument("--epochs", type=int, default=10)
    p_cnn.add_argument("--batch-size", type=int, default=32)
    p_cnn.add_argument("--model-out", default="models/fer_cnn.keras")
    p_cnn.add_argument("--curve-out", default="assets/training_curve.png")

    p_pred = sub.add_parser("predict", help="Predict emotions on an image file.")
    p_pred.add_argument("--model", required=True, help="Path to .keras/.h5 or .joblib model.")
    p_pred.add_argument("--image", required=True, help="Input image path.")
    p_pred.add_argument("--out", help="Optional path to save annotated image.")

    p_cam = sub.add_parser("webcam", help="Run real-time webcam emotion recognition.")
    p_cam.add_argument("--model", required=True, help="Path to .keras/.h5 or .joblib model.")
    p_cam.add_argument("--camera", type=int, default=0)

    args = parser.parse_args(argv)

    if args.command == "assets":
        _save_sample_grid(Path(args.out))
        print(f"Saved preview grid to {args.out}")
        return 0

    if args.command == "train-baseline":
        x_train, y_train, x_val, y_val, source = _load_data(args)
        f_train = extract_batch_features(x_train)
        f_val = extract_batch_features(x_val)
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(max_iter=1000, C=1.5, random_state=42)),
            ]
        )
        clf.fit(f_train, y_train)
        preds = clf.predict(f_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="macro")

        out_path = Path(args.model_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, out_path)

        print(f"Dataset     : {source} (train={len(x_train)}, val={len(x_val)})")
        print(f"Saved model : {out_path}")
        print(f"Val Acc     : {acc:.1%} | Macro-F1: {f1:.3f}")
        print(classification_report(y_val, preds, target_names=EMOTIONS, zero_division=0))
        return 0

    if args.command == "train-cnn":
        x_train, y_train, x_val, y_val, source = _load_data(args)
        model, history = train_cnn(x_train, y_train, x_val, y_val, epochs=args.epochs, batch_size=args.batch_size)
        probs = model.predict(x_val, verbose=0)
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="macro")

        out_path = Path(args.model_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out_path))
        if args.curve_out:
            _save_training_curve(history, Path(args.curve_out))

        print(f"Dataset     : {source} (train={len(x_train)}, val={len(x_val)})")
        print(f"Saved model : {out_path}")
        print(f"Val Acc     : {acc:.1%} | Macro-F1: {f1:.3f}")
        print(f"Curve saved : {args.curve_out}")
        return 0

    if args.command == "predict":
        predictor = EmotionPredictor.from_file(args.model)
        img = load_image_bgr(args.image)
        detections, annotated = predictor.analyze_image(img)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), annotated)
        print(json.dumps({"backend": predictor.backend, "detector": predictor.detector.backend, "detections": detections}, indent=2))
        return 0

    if args.command == "webcam":
        predictor = EmotionPredictor.from_file(args.model)
        predictor.run_webcam(camera_index=args.camera)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
