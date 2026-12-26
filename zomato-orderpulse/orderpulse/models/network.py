"""OrderPulseNet: multi-input, two-head network."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from orderpulse.features.pipeline import CATEGORICAL, DENSE

FIXED_DIMS = {"restaurant_id": 24, "zone_id": 12, "rider_id": 16}
ID_COLUMNS = 3  # the first three categoricals are high-cardinality IDs


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture switches."""

    cardinalities: list[int]
    n_dense: int = len(DENSE)
    text_dim: int = 384
    text_out: int = 32
    use_text: bool = True
    entity_mode: str = "embedding"  # or "onehot" for the ablation
    unknown_rate: float = 0.02


def embedding_dim(name: str, cardinality: int) -> int:
    """Spec sizes for IDs, ``min(50, (k + 1) // 2)`` otherwise."""
    return FIXED_DIMS.get(name, min(50, (cardinality + 1) // 2))


class OrderPulseNet(nn.Module):
    """Predicts delay in minutes and the SLA-breach logit."""

    def __init__(self, config: NetworkConfig) -> None:
        """Build the layers described by ``config``."""
        super().__init__()
        self.config = config
        dims = [embedding_dim(n, k) for n, k in zip(CATEGORICAL, config.cardinalities, strict=True)]
        self.embeddings = nn.ModuleList(
            nn.Embedding(k, d) for k, d in zip(config.cardinalities, dims, strict=True)
        )
        for table in self.embeddings:
            assert isinstance(table, nn.Embedding)
            nn.init.normal_(table.weight, std=0.05)
        cat_width = sum(config.cardinalities) if config.entity_mode == "onehot" else sum(dims)
        self.dense_norm = nn.BatchNorm1d(config.n_dense)
        self.text_proj = nn.Linear(config.text_dim, config.text_out)
        width = cat_width + config.n_dense + (config.text_out if config.use_text else 0)
        self.trunk = nn.Sequential(
            nn.Linear(width, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.head_reg = nn.Linear(128, 1)
        self.head_cls = nn.Linear(128, 1)

    def forward(
        self, categorical: torch.Tensor, dense: torch.Tensor, text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(delay_min, breach_logit)``, each of shape ``[batch]``."""
        if self.training and self.config.unknown_rate > 0:
            # Randomly hide IDs so the "unknown" row (index 0) learns a sensible vector.
            hide = torch.rand_like(categorical, dtype=torch.float) < self.config.unknown_rate
            hide[:, ID_COLUMNS:] = False
            categorical = categorical.masked_fill(hide, 0)
        if self.config.entity_mode == "onehot":
            parts = [
                functional.one_hot(categorical[:, i], k).float()
                for i, k in enumerate(self.config.cardinalities)
            ]
        else:
            parts = [table(categorical[:, i]) for i, table in enumerate(self.embeddings)]
        parts.append(self.dense_norm(dense))
        if self.config.use_text:
            parts.append(self.text_proj(text))
        hidden = self.trunk(torch.cat(parts, dim=1))
        return self.head_reg(hidden).squeeze(1), self.head_cls(hidden).squeeze(1)
