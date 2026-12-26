"""Training loop with early stopping, checkpointing and TensorBoard logging."""

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from orderpulse.config import SEED
from orderpulse.models.dataset import Batch
from orderpulse.models.network import OrderPulseNet


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters of one run."""

    regression_loss: str = "huber"  # or "mse"
    huber_delta: float = 5.0
    pos_weight: float | None = None  # None -> N_neg / N_pos
    lambda_reg: float = 1.0
    lambda_cls: float = 5.0
    lr: float = 5e-3
    weight_decay: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 5
    grad_clip: float = 5.0
    seed: int = SEED

    def to_dict(self) -> dict[str, object]:
        """Plain dictionary for JSON."""
        return asdict(self)


class EarlyStopping:
    """Signals a stop after ``patience`` epochs without improvement."""

    def __init__(self, patience: int = 5) -> None:
        """Start with no best score."""
        self.patience = patience
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, loss: float) -> bool:
        """Record ``loss`` and return True when training should stop."""
        if loss < self.best - 1e-4:
            self.best, self.bad_epochs = loss, 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


class Checkpointer:
    """Keeps the weights of the best epoch."""

    def __init__(self) -> None:
        """Start empty."""
        self.best = float("inf")
        self.state: dict[str, torch.Tensor] | None = None

    def update(self, model: nn.Module, loss: float) -> None:
        """Store a copy of the weights if ``loss`` is the best so far."""
        if loss < self.best:
            self.best = loss
            self.state = copy.deepcopy(model.state_dict())

    def restore(self, model: nn.Module) -> None:
        """Load the best weights back into ``model``."""
        if self.state is not None:
            model.load_state_dict(self.state)


class Trainer:
    """Fits ``OrderPulseNet`` on the multi-task loss."""

    def __init__(
        self, model: OrderPulseNet, config: TrainConfig, pos_weight: float, log_dir: Path | None
    ) -> None:
        """Set up optimiser, scheduler and losses.

        Args:
            model: Network to train.
            config: Hyper-parameters.
            pos_weight: Positive-class weight for the breach head.
            log_dir: TensorBoard directory, or None to disable logging.
        """
        self.model, self.config = model, config
        self.regression: nn.Module = (
            nn.MSELoss()
            if config.regression_loss == "mse"
            else nn.HuberLoss("mean", config.huber_delta)
        )
        self.classification = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        self.optimiser = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimiser, factor=0.5, patience=2
        )
        self.writer = None
        if log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(log_dir))

    def losses(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Regression and classification losses for one batch."""
        delay, logit = self.model(batch["categorical"], batch["dense"], batch["text"])
        return (
            self.regression(delay, batch["delay"]),
            self.classification(logit, batch["breach"]),
        )

    def _epoch(self, loader: DataLoader[Batch], train: bool) -> tuple[float, float]:
        self.model.train(train)
        totals, count = np.zeros(2), 0
        with torch.set_grad_enabled(train):
            for batch in loader:
                reg, cls = self.losses(batch)
                if train:
                    self.optimiser.zero_grad()
                    loss = self.config.lambda_reg * reg + self.config.lambda_cls * cls
                    loss.backward()  # type: ignore[no-untyped-call]
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                    self.optimiser.step()
                size = len(batch["delay"])
                totals += np.array([float(reg.detach()), float(cls.detach())]) * size
                count += size
        return float(totals[0] / count), float(totals[1] / count)

    def fit(
        self, train_loader: DataLoader[Batch], val_loader: DataLoader[Batch]
    ) -> list[dict[str, float]]:
        """Train until early stopping and restore the best weights."""
        stopper, checkpoint = EarlyStopping(self.config.patience), Checkpointer()
        history: list[dict[str, float]] = []
        for epoch in range(1, self.config.max_epochs + 1):
            train_reg, train_cls = self._epoch(train_loader, train=True)
            val_reg, val_cls = self._epoch(val_loader, train=False)
            val_total = self.config.lambda_reg * val_reg + self.config.lambda_cls * val_cls
            self.scheduler.step(val_total)
            row = {
                "epoch": float(epoch),
                "train_reg": train_reg,
                "train_cls": train_cls,
                "val_reg": val_reg,
                "val_cls": val_cls,
                "val_total": val_total,
            }
            history.append(row)
            if self.writer is not None:
                for key, value in row.items():
                    self.writer.add_scalar(key, value, epoch)
            checkpoint.update(self.model, val_total)
            if stopper.step(val_total):
                break
        checkpoint.restore(self.model)
        if self.writer is not None:
            self.writer.close()
        return history

    @torch.no_grad()
    def predict(self, loader: DataLoader[Batch]) -> tuple[np.ndarray, np.ndarray]:
        """Delay predictions and breach logits for a non-shuffled loader."""
        self.model.eval()
        outputs = [self.model(b["categorical"], b["dense"], b["text"]) for b in loader]
        delay = torch.cat([o[0] for o in outputs]).numpy()
        logit = torch.cat([o[1] for o in outputs]).numpy()
        return delay, logit
