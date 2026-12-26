"""Offline metrics, business cost curve and figures."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from orderpulse.models.calibration import ece, reliability_bins

C_REACTIVE, C_PROACTIVE, C_FALSE_ALARM = 95.0, 35.0, 12.0
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def regression_metrics(y: NDArray[Any], pred: NDArray[Any]) -> dict[str, float]:
    """MAE and RMSE in minutes."""
    error = np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error**2).mean()))}


def classification_metrics(
    y: NDArray[Any], prob: NDArray[Any], threshold: float
) -> dict[str, float]:
    """PR-AUC, ROC-AUC, F1 at ``threshold`` and ECE."""
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "f1": float(f1_score(y, prob >= threshold, zero_division=0)),
        "ece": ece(y, prob),
    }


def best_f1_threshold(y: NDArray[Any], prob: NDArray[Any]) -> float:
    """Threshold with the highest F1 (chosen on validation data)."""
    scores = [f1_score(y, prob >= t, zero_division=0) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def cost_per_1000(
    y: NDArray[Any], prob: NDArray[Any], threshold: float, c_reactive: float = C_REACTIVE
) -> float:
    """``FN * C_reactive + FP * C_false_alarm + TP * C_proactive`` per 1,000 orders."""
    truth, flagged = np.asarray(y, dtype=bool), np.asarray(prob) >= threshold
    total = (
        (truth & ~flagged).sum() * c_reactive
        + (~truth & flagged).sum() * C_FALSE_ALARM
        + (truth & flagged).sum() * C_PROACTIVE
    )
    return float(total / len(truth) * 1000)


def best_cost_threshold(
    y: NDArray[Any], prob: NDArray[Any], c_reactive: float = C_REACTIVE
) -> float:
    """``argmin`` of the business cost over the threshold grid."""
    costs = [cost_per_1000(y, prob, t, c_reactive) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(costs))])


def savings_analysis(
    y_val: NDArray[Any], p_val: NDArray[Any], y_test: NDArray[Any], p_test: NDArray[Any]
) -> list[dict[str, float]]:
    """Pick the threshold on validation, price it on test, for C_reactive -30/0/+30%."""
    rows = []
    for factor in (0.7, 1.0, 1.3):
        cost = C_REACTIVE * factor
        tau = best_cost_threshold(y_val, p_val, cost)
        baseline = float(np.mean(y_test) * cost * 1000)
        model = cost_per_1000(y_test, p_test, tau, cost)
        rows.append(
            {
                "c_reactive": round(cost, 1),
                "tau": tau,
                "baseline_per_1000": baseline,
                "model_per_1000": model,
                "savings_per_1000": baseline - model,
                "savings_pct": 100 * (baseline - model) / baseline if baseline else 0.0,
            }
        )
    return rows


def _save(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_all(
    folder: Path,
    history: list[dict[str, float]],
    y: NDArray[Any],
    raw: NDArray[Any],
    calibrated: NDArray[Any],
    slices: dict[str, float],
) -> None:
    """Learning curves, PR curve, reliability diagram, cost curve and slice errors."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key, title in zip(axes, ("reg", "cls"), ("Huber loss", "Weighted BCE"), strict=True):
        for split in ("train", "val"):
            axis.plot(
                [h["epoch"] for h in history], [h[f"{split}_{key}"] for h in history], label=split
            )
        axis.set(title=title, xlabel="epoch")
        axis.legend()
    _save(fig, folder / "learning_curves.png")

    precision, recall, _ = precision_recall_curve(y, calibrated)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision)
    axis.axhline(np.mean(y), ls="--", c="grey", label="no skill")
    axis.set(xlabel="recall", ylabel="precision", title="Precision-Recall (test)")
    axis.legend()
    _save(fig, folder / "pr_curve.png")

    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot([0, 1], [0, 1], ls="--", c="grey")
    for prob, label in ((raw, "before scaling"), (calibrated, "after scaling")):
        bins = reliability_bins(y, prob)
        axis.plot([b[1] for b in bins], [b[2] for b in bins], marker="o", label=label)
    axis.set(
        xlabel="predicted probability", ylabel="observed breach rate", title="Reliability (test)"
    )
    axis.legend()
    _save(fig, folder / "reliability.png")

    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(THRESHOLDS, [cost_per_1000(y, calibrated, t) for t in THRESHOLDS])
    axis.axhline(np.mean(y) * C_REACTIVE * 1000, ls="--", c="grey", label="reactive baseline")
    axis.set(xlabel="threshold", ylabel="₹ per 1,000 orders", title="Cost(τ) on test")
    axis.legend()
    _save(fig, folder / "cost_curve.png")

    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(list(slices), list(slices.values()))
    axis.set(ylabel="MAE (min)", title="Test error by slice")
    axis.tick_params(axis="x", rotation=30)
    _save(fig, folder / "error_slices.png")
