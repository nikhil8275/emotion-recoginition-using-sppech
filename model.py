"""CNN-BiLSTM model for classifying MFCC sequences."""

from __future__ import annotations

import torch
from torch import nn

from .data import N_MFCC


class EmotionCNNBiLSTM(nn.Module):
    """Encode local MFCC patterns with convolutions and sequence context with an LSTM."""

    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(N_MFCC, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.sequence = nn.LSTM(
            input_size=128,
            hidden_size=96,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(192, class_count),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(features)
        sequence, _ = self.sequence(encoded.transpose(1, 2))
        return self.classifier(sequence.mean(dim=1))
