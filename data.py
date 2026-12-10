"""Dataset label parsing and fixed-size MFCC feature extraction."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
EMOTIONS = (
    "angry",
    "bored",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprised",
)

SAMPLE_RATE = 22_050
DURATION_SECONDS = 3
N_MFCC = 40
HOP_LENGTH = 512
FRAME_COUNT = (SAMPLE_RATE * DURATION_SECONDS) // HOP_LENGTH + 1

_RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprised",
}
_EMODB_EMOTIONS = {
    "W": "angry",
    "L": "bored",
    "E": "disgust",
    "A": "fear",
    "F": "happy",
    "T": "sad",
    "N": "neutral",
}
_LABEL_ALIASES = {
    "anger": "angry",
    "boredom": "bored",
    "disgusted": "disgust",
    "fearful": "fear",
    "happiness": "happy",
    "sadness": "sad",
    "calm": "neutral",
    "pleasant_surprise": "surprised",
    "pleasantly_surprised": "surprised",
    "ps": "surprised",
}


def emotion_from_path(path: str | Path) -> str | None:
    """Infer an emotion label from a RAVDESS, TESS, or EMO-DB file path."""
    file_path = Path(path)
    stem = file_path.stem

    ravdess_match = re.fullmatch(
        r"\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}", stem
    )
    if ravdess_match:
        return _RAVDESS_EMOTIONS.get(ravdess_match.group(1))

    emodb_match = re.fullmatch(r"\d{2}[a-z]\d{2}([A-Z])[a-z]", stem)
    if emodb_match:
        return _EMODB_EMOTIONS.get(emodb_match.group(1))

    path_text = "_".join(file_path.parts).lower().replace("-", "_")
    for label in sorted(EMOTIONS, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(label)}(?![a-z])", path_text):
            return label
    for alias, label in _LABEL_ALIASES.items():
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", path_text):
            return label
    return None


def _extract_mfcc_numpy(audio: "np.ndarray") -> "np.ndarray":
    """Small dependency-light MFCC fallback for environments where librosa cannot load."""
    import numpy as np

    n_fft = 2048
    frames = np.lib.stride_tricks.sliding_window_view(audio, n_fft)[::HOP_LENGTH]
    if frames.shape[0] == 0:
        frames = np.zeros((1, n_fft), dtype=np.float32)
    windowed = frames * np.hanning(n_fft).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(windowed, axis=1)) ** 2

    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    def mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    mel_points = np.linspace(hz_to_mel(0), hz_to_mel(SAMPLE_RATE / 2), N_MFCC + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / SAMPLE_RATE).astype(int)
    filterbank = np.zeros((N_MFCC, n_fft // 2 + 1), dtype=np.float32)
    for index in range(N_MFCC):
        left, center, right = bin_points[index:index + 3]
        if center > left:
            filterbank[index, left:center] = (
                np.arange(left, center) - left
            ) / (center - left)
        if right > center:
            filterbank[index, center:right] = (
                right - np.arange(center, right)
            ) / (right - center)
    mel_energies = np.maximum(spectrum @ filterbank.T, 1e-10)
    mel_features = np.log(mel_energies)
    dct = np.cos(
        np.pi / N_MFCC
        * (np.arange(N_MFCC)[:, None] + 0.5)
        * np.arange(N_MFCC)[None, :]
    )
    return dct @ mel_features.T


def extract_mfcc(path: str | Path) -> "np.ndarray":
    """Load an audio file and return a normalized (MFCC, time) feature array."""
    import numpy as np

    target_length = SAMPLE_RATE * DURATION_SECONDS
    audio_path = Path(path)
    if audio_path.suffix.lower() == ".mp3":
        import io
        import subprocess

        import imageio_ffmpeg
        import soundfile as sf

        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "wav",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "pipe:1",
        ]
        decoded = subprocess.run(command, check=True, capture_output=True)
        audio, source_sample_rate = sf.read(
            io.BytesIO(decoded.stdout),
            always_2d=False,
        )
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        features = _extract_mfcc_numpy(audio)
    else:
        try:
            import librosa

            audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            features = librosa.feature.mfcc(
                y=audio,
                sr=SAMPLE_RATE,
                n_mfcc=N_MFCC,
                hop_length=HOP_LENGTH,
            )
        except (ImportError, OSError):
            import soundfile as sf

            audio, source_sample_rate = sf.read(path, always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = np.asarray(audio, dtype=np.float32)
            if source_sample_rate != SAMPLE_RATE:
                duration = audio.size / source_sample_rate
                target_positions = np.arange(
                    0,
                    duration,
                    1 / SAMPLE_RATE,
                    dtype=np.float64,
                )
                source_positions = np.arange(audio.size, dtype=np.float64) / source_sample_rate
                audio = np.interp(target_positions, source_positions, audio).astype(np.float32)
            features = _extract_mfcc_numpy(audio)

    if audio.size < target_length:
        audio = np.pad(audio, (0, target_length - audio.size))
    else:
        audio = audio[:target_length]
    if features.shape[1] < FRAME_COUNT:
        features = np.pad(features, ((0, 0), (0, FRAME_COUNT - features.shape[1])))
    else:
        features = features[:, :FRAME_COUNT]

    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True)
    return ((features - mean) / (std + 1e-6)).astype(np.float32)
