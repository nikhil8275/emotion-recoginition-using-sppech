"""Speech emotion recognition with MFCC features and a CNN-BiLSTM model."""

from .data import EMOTIONS, emotion_from_path, extract_mfcc

__all__ = ["EMOTIONS", "emotion_from_path", "extract_mfcc"]
