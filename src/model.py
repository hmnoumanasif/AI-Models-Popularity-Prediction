"""PyTorch multi-head neural network for two classification tasks."""
import torch
from torch import nn

class PopularityClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_1: int = 128, hidden_2: int = 64, dropout: float = 0.25):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2), nn.ReLU(), nn.Dropout(dropout)
        )
        self.current_head = nn.Linear(hidden_2, 3)
        self.potential_head = nn.Linear(hidden_2, 3)

    def forward(self, x):
        shared = self.shared(x)
        return self.current_head(shared), self.potential_head(shared)
