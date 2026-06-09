"""Value-only correction MLP: (10 predicted floats) → (10 corrected floats)."""
import torch
import torch.nn as nn


class ValueCorrectionMLP(nn.Module):
    def __init__(self, n_values: int = 10, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_values, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_values),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 10) predicted values → (batch, 10) corrected values"""
        return self.net(x)
