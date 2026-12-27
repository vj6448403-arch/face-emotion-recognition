"""Face Emotion Recognition package (FER-2013 compatible)."""

from .labels import EMOTIONS, EMOTION_COLORS_BGR
from .inference import EmotionPredictor

__all__ = ["EMOTIONS", "EMOTION_COLORS_BGR", "EmotionPredictor"]
