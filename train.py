"""Train the speech emotion classifier from a supported dataset directory."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import EMOTIONS, extract_mfcc, emotion_from_path
from .model import EmotionCNNBiLSTM


def load_dataset(root: Path) -> tuple[np.ndarray, np.ndarray]:
    audio_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}
    )
    features: list[np.ndarray] = []
    labels: list[int] = []
    skipped = 0

    for path in audio_paths:
        emotion = emotion_from_path(path)
        if emotion is None:
            skipped += 1
            continue
        features.append(extract_mfcc(path))
        labels.append(EMOTIONS.index(emotion))

    if not features:
        raise ValueError(
            f"No labeled audio files found under {root}. "
            "Use RAVDESS, TESS, or EMO-DB files with recognizable names/folders."
        )
    if skipped:
        print(f"Skipped {skipped} audio file(s) without a recognized emotion label.")
    return np.stack(features), np.asarray(labels, dtype=np.int64)


def split_indices(
    labels: np.ndarray, validation_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        if len(indices) > 1:
            validation_count = max(1, round(len(indices) * validation_fraction))
            validation_count = min(validation_count, len(indices) - 1)
        else:
            validation_count = 0
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices), np.asarray(validation_indices)


def evaluate(
    model: EmotionCNNBiLSTM,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            logits = model(features)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    features, labels = load_dataset(args.dataset)
    train_indices, validation_indices = split_indices(labels, args.validation_fraction, args.seed)
    train_data = TensorDataset(
        torch.from_numpy(features[train_indices]),
        torch.from_numpy(labels[train_indices]),
    )
    validation_data = TensorDataset(
        torch.from_numpy(features[validation_indices]),
        torch.from_numpy(labels[validation_indices]),
    )
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    validation_loader = (
        DataLoader(validation_data, batch_size=args.batch_size)
        if len(validation_data)
        else train_loader
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionCNNBiLSTM(len(EMOTIONS)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_features, batch_labels in train_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, loss_fn, device
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"validation_loss={validation_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.3f}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"emotions": EMOTIONS, "state_dict": model.state_dict()},
                args.output,
            )

    print(f"Best validation accuracy: {best_accuracy:.3f}")
    print(f"Saved model to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset root directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/emotion_model.pt"),
        help="Path for the trained model checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    if not args.dataset.is_dir():
        parser.error(f"Dataset directory does not exist: {args.dataset}")
    train(args)


if __name__ == "__main__":
    main()
