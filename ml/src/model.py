"""Small 1D-CNN sign classifier (PRD 10.2: under 10 MB, runs in the browser via ONNX).

Input  (batch, N_FRAMES, N_SEQ_FEATURES)  ->  output (batch, n_classes) logits.
"""
from __future__ import annotations

import torch
from torch import nn

from .landmark_spec import N_SEQ_FEATURES


def _block(cin: int, cout: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU())


class SignCNN(nn.Module):
    def __init__(self, n_classes: int, n_features: int = N_SEQ_FEATURES, width: int = 128, dropout: float = 0.5):
        super().__init__()
        self.norm = nn.BatchNorm1d(n_features)
        self.body = nn.Sequential(
            _block(n_features, width, 5), _block(width, width, 5), nn.MaxPool1d(2),
            _block(width, 2 * width, 3), nn.MaxPool1d(2), _block(2 * width, 2 * width, 3),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(self.norm(x.transpose(1, 2)))  # (batch, channels, time)
        h = torch.cat([h.mean(dim=-1), torch.amax(h, dim=-1)], dim=1)  # average and strongest response over time
        return self.head(self.drop(h))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
