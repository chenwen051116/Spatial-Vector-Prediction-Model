"""Correction MLP: takes hidden states at 10 numeric token positions → 10 corrected floats.

CorrectionMLPWithConfidence adds a second head that predicts expected vec-L2 error (metres),
giving a calibrated confidence signal without touching the base LLM.
"""
import torch
import torch.nn as nn


class CorrectionMLP(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 4096,
        pos_dim: int = 32,
        proj_dim: int = 256,
        mlp_hidden: int = 512,
        n_values: int = 10,
    ):
        super().__init__()
        self.n_values = n_values
        self.pos_embed = nn.Embedding(n_values, pos_dim)
        self.proj = nn.Linear(hidden_dim + pos_dim, proj_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(n_values * proj_dim),
            nn.Linear(n_values * proj_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.GELU(),
            nn.Linear(mlp_hidden // 2, n_values),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, n_values, hidden_dim)  — mean-pooled per value group
        Returns:
            (batch, n_values)  — corrected floats (normalized space)
        """
        B = hidden_states.shape[0]
        pos_ids = torch.arange(self.n_values, device=hidden_states.device)
        pos_emb = self.pos_embed(pos_ids)                                    # (n_values, pos_dim)
        pos_emb = pos_emb.unsqueeze(0).expand(B, -1, -1)                    # (B, n_values, pos_dim)
        x = torch.cat([hidden_states, pos_emb], dim=-1)                     # (B, n_values, hidden+pos)
        x = self.proj(x)                                                     # (B, n_values, proj_dim)
        x = x.flatten(1)                                                     # (B, n_values * proj_dim)
        return self.mlp(x)                                                   # (B, n_values)


class CorrectionMLPWithConfidence(nn.Module):
    """
    Shared trunk + two heads:
      - correction head : (B, n_values)  — corrected floats (normalized space)
      - confidence head : (B, 1)         — expected vec-L2 error in metres (log scale internally)

    Confidence score for end-users:
        confidence = exp(-expected_error_m / scale)   scale≈0.05 → conf≈0.37 at 5 cm error
    """

    def __init__(
        self,
        hidden_dim: int = 4096,
        pos_dim: int = 32,
        proj_dim: int = 256,
        trunk_hidden: int = 512,
        n_values: int = 10,
    ):
        super().__init__()
        self.n_values = n_values
        flat_dim = n_values * proj_dim

        self.pos_embed = nn.Embedding(n_values, pos_dim)
        self.proj      = nn.Linear(hidden_dim + pos_dim, proj_dim)

        # shared trunk
        self.trunk = nn.Sequential(
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, trunk_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(trunk_hidden, trunk_hidden // 2),
            nn.GELU(),
        )
        trunk_out = trunk_hidden // 2

        # correction head
        self.correction_head = nn.Linear(trunk_out, n_values)

        # confidence head — predicts log(expected_l2 + 1e-4) for numerical stability
        self.confidence_head = nn.Sequential(
            nn.Linear(trunk_out, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _encode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B = hidden_states.shape[0]
        pos_ids = torch.arange(self.n_values, device=hidden_states.device)
        pos_emb = self.pos_embed(pos_ids).unsqueeze(0).expand(B, -1, -1)
        x = self.proj(torch.cat([hidden_states, pos_emb], dim=-1))  # (B, n_values, proj_dim)
        return self.trunk(x.flatten(1))                              # (B, trunk_out)

    def forward(self, hidden_states: torch.Tensor):
        """
        Returns:
            correction  : (B, n_values)  in normalized space
            log_error   : (B, 1)         log of expected L2 error (metres)
        """
        trunk_out  = self._encode(hidden_states)
        correction = self.correction_head(trunk_out)
        log_error  = self.confidence_head(trunk_out)
        return correction, log_error

    @staticmethod
    def confidence_score(expected_error_m: torch.Tensor, scale: float = 0.05) -> torch.Tensor:
        """Convert expected error (metres) → confidence in [0, 1]."""
        return torch.exp(-expected_error_m / scale)


# ── Value order (fixed) ───────────────────────────────────────────────────────
VALUE_KEYS = [
    ("object_1_translation_m", 0),   # 0  obj1_x
    ("object_1_translation_m", 1),   # 1  obj1_y
    ("object_1_translation_m", 2),   # 2  obj1_z
    ("object_2_translation_m", 0),   # 3  obj2_x
    ("object_2_translation_m", 1),   # 4  obj2_y
    ("object_2_translation_m", 2),   # 5  obj2_z
    ("vector_object_1_to_2_m", 0),   # 6  vec_x
    ("vector_object_1_to_2_m", 1),   # 7  vec_y
    ("vector_object_1_to_2_m", 2),   # 8  vec_z
    ("distance_m", None),            # 9  distance
]
