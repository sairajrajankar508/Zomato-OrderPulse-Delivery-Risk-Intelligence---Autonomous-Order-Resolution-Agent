"""Temperature scaling and Expected Calibration Error."""

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray


def sigmoid(z: ArrayLike) -> NDArray[np.float64]:
    """Numerically safe logistic function."""
    result: NDArray[np.float64] = 1 / (1 + np.exp(-np.clip(np.asarray(z, dtype=float), -50, 50)))
    return result


def reliability_bins(
    y_true: ArrayLike, prob: ArrayLike, bins: int = 10
) -> list[tuple[int, float, float]]:
    """``(count, mean confidence, observed rate)`` for each non-empty equal-width bin."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(prob, dtype=float)
    index = np.minimum((p * bins).astype(int), bins - 1)
    return [
        (int((index == b).sum()), float(p[index == b].mean()), float(y[index == b].mean()))
        for b in range(bins)
        if (index == b).any()
    ]


def ece(y_true: ArrayLike, prob: ArrayLike, bins: int = 10) -> float:
    """Expected Calibration Error."""
    rows = reliability_bins(y_true, prob, bins)
    total = sum(n for n, _, _ in rows)
    return float(sum(n / total * abs(rate - conf) for n, conf, rate in rows))


class TemperatureScaler:
    """``sigmoid((z - offset) / T)`` with a single ``T`` fitted on validation data.

    Training with ``pos_weight = w`` shifts every logit up by about ``log(w)``. A temperature
    alone cannot undo a shift, so it is removed first (``offset = log(w)``).
    """

    def __init__(self, temperature: float = 1.0, offset: float = 0.0) -> None:
        """Start from a given temperature and fixed prior offset."""
        self.temperature = temperature
        self.offset = offset

    def fit(self, logits: ArrayLike, y_true: ArrayLike) -> "TemperatureScaler":
        """Minimise negative log-likelihood over ``T > 0``."""
        z = torch.tensor(np.asarray(logits, dtype=np.float64) - self.offset)
        y = torch.tensor(np.asarray(y_true, dtype=np.float64))
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        optimiser = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimiser.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z / log_t.exp(), y)
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        optimiser.step(closure)  # type: ignore[no-untyped-call]
        self.temperature = float(log_t.exp().item())
        return self

    def transform(self, logits: ArrayLike) -> NDArray[np.float64]:
        """Calibrated probabilities."""
        return sigmoid((np.asarray(logits, dtype=float) - self.offset) / self.temperature)
