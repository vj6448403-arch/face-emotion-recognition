"""Standard 7-class FER-2013 emotion label definitions and display colors."""

from __future__ import annotations

EMOTIONS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

LABEL_TO_INDEX: dict[str, int] = {label: idx for idx, label in enumerate(EMOTIONS)}

# BGR colors for OpenCV bounding box annotations.
EMOTION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "angry": (48, 59, 239),      # red
    "disgust": (66, 158, 72),    # olive green
    "fear": (219, 88, 138),      # purple
    "happy": (46, 204, 113),     # emerald
    "neutral": (180, 180, 180),  # gray
    "sad": (220, 130, 52),       # steel blue
    "surprise": (24, 196, 243),  # amber/yellow
}
