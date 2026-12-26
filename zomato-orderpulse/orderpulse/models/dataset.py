"""Torch dataset and collation."""

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from orderpulse.features.pipeline import Encoded

Batch = dict[str, torch.Tensor]


class OrderDataset(Dataset[Batch]):
    """Categorical, dense and text tensors plus both labels for each order."""

    def __init__(
        self,
        encoded: Encoded,
        text: NDArray[np.float32],
        labels: pd.DataFrame | None = None,
    ) -> None:
        """Wrap encoded arrays.

        Args:
            encoded: Output of ``FeaturePipeline.transform``.
            text: Kitchen-note embeddings, one row per order.
            labels: Table with ``delay_min`` and ``sla_breach``.
        """
        n = len(encoded.dense)
        self.categorical = torch.from_numpy(encoded.categorical)
        self.dense = torch.from_numpy(encoded.dense)
        self.text = torch.from_numpy(np.asarray(text, dtype=np.float32))
        delay = np.zeros(n) if labels is None else labels["delay_min"].to_numpy()
        breach = np.zeros(n) if labels is None else labels["sla_breach"].to_numpy()
        self.delay = torch.from_numpy(np.asarray(delay, dtype=np.float32))
        self.breach = torch.from_numpy(np.asarray(breach, dtype=np.float32))

    def __len__(self) -> int:
        """Number of orders."""
        return len(self.dense)

    def __getitem__(self, index: int) -> Batch:
        """One sample."""
        return {
            "categorical": self.categorical[index],
            "dense": self.dense[index],
            "text": self.text[index],
            "delay": self.delay[index],
            "breach": self.breach[index],
        }


def collate_fn(samples: list[Batch]) -> Batch:
    """Stack samples into a batch."""
    return {key: torch.stack([s[key] for s in samples]) for key in samples[0]}


def make_loader(
    dataset: OrderDataset, batch_size: int, shuffle: bool, num_workers: int = 0
) -> DataLoader[Batch]:
    """Build a loader; ``pin_memory`` is enabled only when a GPU exists."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        drop_last=shuffle and len(dataset) % batch_size == 1,
    )
