"""Predict emotion probabilities for a single audio recording."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import extract_mfcc
from .model import EmotionCNNBiLSTM


def predict(audio_path: Path, model_path: Path, top_k: int) -> list[tuple[str, float]]:
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    emotions = checkpoint["emotions"]
    model = EmotionCNNBiLSTM(len(emotions)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    features = torch.from_numpy(extract_mfcc(audio_path)).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(features), dim=1)[0]
    count = min(top_k, len(emotions))
    scores, indices = probabilities.topk(count)
    return [
        (emotions[index], score)
        for index, score in zip(indices.cpu().tolist(), scores.cpu().tolist())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Path to a WAV/FLAC/OGG recording")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/emotion_model.pt"),
        help="Path to a trained model checkpoint",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    for emotion, probability in predict(args.audio, args.model, args.top_k):
        print(f"{emotion:10s} {probability:.1%}")


if __name__ == "__main__":
    main()
