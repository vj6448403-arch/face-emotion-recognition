# Face Emotion Recognition

![Python](https://img.shields.io/badge/Python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)

A 7-class **Face Emotion Recognition** pipeline in Python (**FER-2013** compatible: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) supporting **both** a fast classical computer-vision baseline and a spatially-aware **Keras CNN**, plus OpenCV image annotation and real-time webcam inference.

## Visual previews

![7-Class Emotion Categories](assets/sample_expressions_grid.png)

| CNN Training Curve (Synthetic Smoke Test) | Annotated Prediction Demo |
|---|---|
| ![CNN Training Curve](assets/training_curve.png) | ![Annotated Happy Prediction](assets/annotated_demo.png) |

> **Honest note on datasets:** The included synthetic expression generator is **strictly for smoke testing, unit tests, and verifying the training/inference pipeline without external downloads**. To train on real human faces, download **FER-2013** (e.g., from Kaggle) into `data/fer2013/train/<emotion>/` and `data/fer2013/test/<emotion>/`, then pass `--data data/fer2013`. Real-world accuracy on FER-2013 will be substantially lower than on synthetic sketches.

## Features

- **Dual model backends:**
  - **Keras Spatial CNN (`src/fer/model_cnn.py`)** — 3 `Conv2D → MaxPooling2D` blocks + `Dropout` + `Flatten` spatial classifier head (preserves brow/eye vs. mouth layout for `48×48×1` faces) with EarlyStopping
  - **Classical CV baseline (`src/fer/features.py`)** — spatial Sobel gradient-orientation histograms + regional intensity stats + vertical/horizontal symmetry features fed to `StandardScaler + LogisticRegression`
- **Robust preprocessing (`src/fer/preprocess.py`)** — grayscale conversion, CLAHE local contrast normalization, resize to `48×48`, and `[0, 1]` scaling
- **Safe face detection (`src/fer/detector.py`)** — auto-discovers OpenCV Haar cascades (`haarcascade_frontalface_default.xml` / `alt2`) when present, with a graceful full-frame fallback for pre-cropped face images or stripped OpenCV wheels
- **Image & live webcam inference (`src/fer/inference.py`)** — draws color-coded emotion bounding boxes and confidence labels

## Project structure

```text
face-emotion-recognition/
├── assets/
│   ├── sample_expressions_grid.png   # 7-class preview grid
│   ├── training_curve.png            # CNN accuracy & loss curve
│   └── annotated_demo.png            # Sample annotated output
├── src/
│   ├── main.py                       # CLI (assets, train-baseline, train-cnn, predict, webcam)
│   └── fer/
│       ├── labels.py                 # 7 FER-2013 labels + BGR colors
│       ├── detector.py               # OpenCV Haar detector with safe fallback
│       ├── preprocess.py             # Grayscale, CLAHE, 48x48 normalization
│       ├── features.py               # Gradient-histogram baseline features
│       ├── dataset.py                # FER-2013 directory loader + synthetic smoke-test generator
│       ├── model_cnn.py              # Keras spatial CNN architecture & training loop
│       └── inference.py              # Unified EmotionPredictor (image & webcam)
├── tests/
│   └── test_fer.py                   # 5 unit tests (unittest)
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/vj6448403-arch/face-emotion-recognition.git
cd face-emotion-recognition
pip install -r requirements.txt

# 1. Smoke-test on synthetic expressions (zero downloads)
python src/main.py train-baseline --samples-per-class 80
python src/main.py train-cnn --samples-per-class 60 --epochs 12 --curve-out assets/training_curve.png

# 2. Train on real FER-2013 folders: data/fer2013/{train,test}/{angry,disgust,fear,happy,neutral,sad,surprise}/
python src/main.py train-cnn --data data/fer2013 --epochs 25 --batch-size 64

# 3. Predict on a single image (saves annotated copy)
python src/main.py predict --model models/fer_cnn.keras --image path/to/face.jpg --out output/result.jpg

# 4. Run real-time webcam emotion recognition (press 'q' to quit)
python src/main.py webcam --model models/fer_cnn.keras
```

## Verified smoke-test results

Measured on the built-in synthetic 7-class smoke-test dataset (`48×48×1`, CLAHE-normalized):

| Model | Train / Val Split | Val Accuracy | Macro-F1 |
|---|---|---|---|
| Gradient Histogram + LogReg | 420 / 140 | **100.0%** | `1.000` |
| Spatial Keras CNN (12 epochs) | 315 / 105 | **100.0%** (`val_loss=0.0082`) | `1.000` |

## Tests

```bash
python -m unittest discover -s tests -v
```

All **5 unit tests** pass covering label mapping, preprocessing shape/range, detector fallback behavior, gradient feature consistency, and end-to-end baseline train/save/predict/annotate flow.

## Next steps

- Benchmark and publish weights trained on real **FER-2013** / **RAF-DB** datasets with random horizontal flip, rotation, and brightness augmentation
- Add optional **YuNet / MediaPipe Face Detection** for multi-face webcam robustness under side profiles
- Export the trained CNN to **ONNX / TFLite** for lightweight browser or mobile inference

## Tech stack

Python, TensorFlow / Keras, OpenCV, scikit-learn, NumPy, Matplotlib, unittest

---

**Author:** [Vaishnavi Jain](https://github.com/vj6448403-arch) · [LinkedIn](https://www.linkedin.com/in/vaishnavi-jain-27264537b)
