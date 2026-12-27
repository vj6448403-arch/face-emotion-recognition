"""Compact Keras CNN architecture for 7-class FER-2013 face emotion recognition."""

from __future__ import annotations

from typing import Any

import numpy as np

from .labels import EMOTIONS
from .preprocess import DEFAULT_IMG_SIZE


def build_emotion_cnn(
    input_shape: tuple[int, int, int] = (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE, 1),
    num_classes: int = len(EMOTIONS),
    learning_rate: float = 1e-3,
) -> Any:
    """Build a spatially-aware CNN suitable for 48x48 grayscale faces.

    Preserves spatial grid structure via MaxPooling + Flatten rather than
    GlobalAveragePooling so upper-face (brows/eyes) and lower-face (mouth)
    cues remain distinguishable.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=input_shape, name="face_image")

    # Block 1: 48x48 -> 24x24
    x = layers.Conv2D(24, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 2: 24x24 -> 12x12
    x = layers.Conv2D(48, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.15)(x)

    # Block 3: 12x12 -> 6x6
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.20)(x)

    # Spatial classifier head
    x = layers.Flatten()(x)
    x = layers.Dense(96, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="fer_spatial_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 12,
    batch_size: int = 32,
) -> tuple[Any, dict[str, list[float]]]:
    """Train the CNN and return `(model, history_dict)`."""
    from tensorflow import keras

    model = build_emotion_cnn(input_shape=x_train.shape[1:])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return model, {k: [float(v) for v in vals] for k, vals in history.history.items()}
