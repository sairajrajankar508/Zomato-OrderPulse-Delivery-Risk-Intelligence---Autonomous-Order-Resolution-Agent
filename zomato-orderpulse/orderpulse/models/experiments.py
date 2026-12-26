"""Baselines, experiment sweep, calibration, final evaluation and promotion."""

import json
import time
from dataclasses import dataclass, replace
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder

from orderpulse.config import Settings
from orderpulse.core.logging import get_logger
from orderpulse.evaluation import model_eval as ev
from orderpulse.evaluation.drift import drift_report
from orderpulse.features.pipeline import Encoded, FeaturePipeline
from orderpulse.models.calibration import TemperatureScaler, sigmoid
from orderpulse.models.dataset import OrderDataset, make_loader
from orderpulse.models.network import NetworkConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.trainer import TrainConfig, Trainer, set_seed
from orderpulse.rag.embedder import CachedEncoder, get_embedder

SPLITS = ("train", "val", "test")


@dataclass
class Split:
    """One split ready for training."""

    frame: pd.DataFrame
    encoded: Encoded
    text: np.ndarray

    @property
    def dataset(self) -> OrderDataset:
        """Torch dataset view."""
        return OrderDataset(self.encoded, self.text, self.frame)


def prepare(settings: Settings) -> tuple[pd.DataFrame, FeaturePipeline, dict[str, Split]]:
    """Fit the pipeline on train and encode all splits; note embeddings are computed once."""
    table = pd.read_parquet(settings.processed_dir / "features.parquet")
    pipeline = FeaturePipeline().fit(table[table["split"] == "train"])
    encoder = CachedEncoder(get_embedder(settings.embedder))
    notes = sorted(set(table["kitchen_note"].astype(str)))
    vectors = encoder.encode(notes)
    pd.DataFrame({"kitchen_note": notes, "embedding": list(vectors)}).to_parquet(
        settings.processed_dir / "note_embeddings.parquet"
    )
    splits = {}
    for name in SPLITS:
        frame = table[table["split"] == name].reset_index(drop=True)
        encoded = pipeline.transform(frame)
        splits[name] = Split(frame, encoded, encoder.encode(encoded.notes))
    return table, pipeline, splits


def _score(
    splits: dict[str, Split],
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Metrics from ``{split: (delay, probability)}``; thresholds come from validation."""
    y_val = splits["val"].frame["sla_breach"].to_numpy()
    threshold = ev.best_f1_threshold(y_val, predictions["val"][1])
    out: dict[str, Any] = {"f1_threshold": threshold}
    for name in ("val", "test"):
        frame = splits[name].frame
        delay, prob = predictions[name]
        out[name] = {
            **ev.regression_metrics(frame["delay_min"].to_numpy(), delay),
            **ev.classification_metrics(frame["sla_breach"].to_numpy(), prob, threshold),
        }
    return out


def baselines(splits: dict[str, Split]) -> dict[str, dict[str, Any]]:
    """Linear/logistic regression and LightGBM on the same information."""
    notes = {n: i for i, n in enumerate(sorted(set(splits["train"].encoded.notes)), start=1)}

    def codes(split: Split) -> np.ndarray:
        note = np.array([notes.get(n, 0) for n in split.encoded.notes])
        return np.column_stack([split.encoded.categorical, note])

    onehot = OneHotEncoder(handle_unknown="ignore").fit(codes(splits["train"]))
    linear = {
        n: sp.hstack([onehot.transform(codes(s)), s.encoded.dense]).tocsr()
        for n, s in splits.items()
    }
    tree = {n: np.column_stack([codes(s), s.encoded.dense]) for n, s in splits.items()}
    train, val = splits["train"].frame, splits["val"].frame
    y_reg, y_cls = train["delay_min"].to_numpy(), train["sla_breach"].to_numpy()

    ridge = Ridge(alpha=3.0).fit(linear["train"], y_reg)
    logistic = LogisticRegression(C=0.3, max_iter=2000).fit(linear["train"], y_cls)
    results = {
        "linear+logistic": _score(
            splits,
            {
                n: (ridge.predict(linear[n]), logistic.predict_proba(linear[n])[:, 1])
                for n in ("val", "test")
            },
        )
    }

    categorical = list(range(9))
    params = {
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "lambda_l2": 5.0,
        "verbosity": -1,
        "seed": 42,
    }
    boosters = []
    for objective, target in (("huber", "delay_min"), ("binary", "sla_breach")):
        boosters.append(
            lgb.train(
                {**params, "objective": objective},
                lgb.Dataset(tree["train"], train[target], categorical_feature=categorical),
                num_boost_round=3000,
                valid_sets=[lgb.Dataset(tree["val"], val[target], categorical_feature=categorical)],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
        )
    results["lightgbm"] = _score(
        splits,
        {n: (boosters[0].predict(tree[n]), boosters[1].predict(tree[n])) for n in ("val", "test")},
    )
    return results


def experiment_grid() -> list[tuple[str, TrainConfig, dict[str, Any]]]:
    """Loss sweeps and ablations: ``(name, training config, network overrides)``."""
    base = TrainConfig()
    grid: list[tuple[str, TrainConfig, dict[str, Any]]] = [("huber_d5 (base)", base, {})]
    grid += [(f"huber_d{d}", replace(base, huber_delta=float(d)), {}) for d in (2, 8, 12)]
    grid.append(("mse", replace(base, regression_loss="mse"), {}))
    grid += [
        ("pos_weight_1", replace(base, pos_weight=1.0), {}),
        ("pos_weight_sqrt", replace(base, pos_weight=-1.0), {}),
    ]
    grid += [(f"lambda_cls_{v}", replace(base, lambda_cls=float(v)), {}) for v in (1, 10, 20)]
    grid.append(("no_text_embedding", base, {"use_text": False}))
    grid.append(("onehot_entities", base, {"entity_mode": "onehot"}))
    grid.append(("lr_5e-4", replace(base, lr=5e-4), {}))
    grid.append(("batch_1024", replace(base, batch_size=1024), {}))
    return grid


def run_one(
    name: str,
    config: TrainConfig,
    overrides: dict[str, Any],
    pipeline: FeaturePipeline,
    splits: dict[str, Split],
    settings: Settings,
) -> dict[str, Any]:
    """Train one configuration and score it."""
    set_seed(config.seed)
    y = splits["train"].frame["sla_breach"].to_numpy()
    ratio = float((y == 0).sum() / max((y == 1).sum(), 1))
    weight = ratio if config.pos_weight is None else config.pos_weight
    weight = ratio**0.5 if weight < 0 else weight
    model = OrderPulseNet(NetworkConfig(cardinalities=pipeline.cardinalities, **overrides))
    with torch.no_grad():
        model.head_reg.bias.fill_(float(splits["train"].frame["delay_min"].mean()))
    log_dir = settings.root / "runs" / name.split()[0]
    trainer = Trainer(model, config, weight, log_dir)
    start = time.perf_counter()
    history = trainer.fit(
        make_loader(splits["train"].dataset, config.batch_size, shuffle=True),
        make_loader(splits["val"].dataset, 2048, shuffle=False),
    )
    raw = {
        n: trainer.predict(make_loader(splits[n].dataset, 2048, shuffle=False))
        for n in ("val", "test")
    }
    scaler = TemperatureScaler(offset=float(np.log(weight)))
    scaler.fit(raw["val"][1], splits["val"].frame["sla_breach"])
    metrics = _score(splits, {n: (d, scaler.transform(z)) for n, (d, z) in raw.items()})
    test = splits["test"].frame
    hard = (test["weather"].astype(str) == "Stormy") | test["is_festival"]
    metrics["test_stormy_festival"] = ev.regression_metrics(
        test.loc[hard, "delay_min"].to_numpy(), raw["test"][0][hard.to_numpy()]
    )
    get_logger().info("run", name=name, epochs=len(history), **metrics["val"])
    return {
        "name": name,
        "config": {**config.to_dict(), "pos_weight": weight, **overrides},
        "metrics": metrics,
        "history": history,
        "model": model,
        "raw": raw,
        "temperature": scaler.temperature,
        "scaler": scaler,
        "seconds": time.perf_counter() - start,
    }


def train_all(settings: Settings, quick: bool = False) -> dict[str, Any]:
    """Run baselines and experiments, then save and promote the best model on validation MAE.

    Args:
        settings: Paths and embedder choice.
        quick: Train only the base configuration.
    """
    table, pipeline, splits = prepare(settings)
    base_results = baselines(splits)
    grid = experiment_grid()[:1] if quick else experiment_grid()
    runs = [run_one(n, c, o, pipeline, splits, settings) for n, c, o in grid]
    best = min(runs, key=lambda r: r["metrics"]["val"]["mae"])

    val, test = splits["val"].frame, splits["test"].frame
    y_val, y_test = val["sla_breach"].to_numpy(), test["sla_breach"].to_numpy()
    scaler = best["scaler"]
    temperature = best["temperature"]
    p_val = scaler.transform(best["raw"]["val"][1])
    p_test = scaler.transform(best["raw"]["test"][1])
    p_raw = sigmoid(best["raw"]["test"][1])
    delay_test = best["raw"]["test"][0]
    q90 = float(np.quantile(np.abs(val["delay_min"].to_numpy() - best["raw"]["val"][0]), 0.9))
    savings = ev.savings_analysis(y_val, p_val, y_test, p_test)

    error = np.abs(test["delay_min"].to_numpy() - delay_test)
    masks = {
        "all": np.ones(len(test), bool),
        "Stormy": (test["weather"].astype(str) == "Stormy").to_numpy(),
        "Fog": (test["weather"].astype(str) == "Fog").to_numpy(),
        "Sunny": (test["weather"].astype(str) == "Sunny").to_numpy(),
        "Festival": test["is_festival"].to_numpy(),
        "Non-festival": ~test["is_festival"].to_numpy(),
        "Jam": (test["traffic_density"].astype(str) == "Jam").to_numpy(),
    }
    slices = {k: float(error[m].mean()) for k, m in masks.items() if m.any()}
    best_baseline = min(base_results.values(), key=lambda r: r["val"]["mae"])
    final = {
        "model_run": best["name"],
        "test": best["metrics"]["test"],
        "val": best["metrics"]["val"],
        "f1_threshold": best["metrics"]["f1_threshold"],
        "ece_before": ev.classification_metrics(y_test, p_raw, 0.5)["ece"],
        "ece_after": ev.classification_metrics(y_test, p_test, 0.5)["ece"],
        "temperature": temperature,
        "conformal_q90": q90,
        "conformal_coverage_test": float((error <= q90).mean()),
        "slices_mae": slices,
        "savings": savings,
        "proactive_rate_at_0.6": float((p_test[y_test == 1] >= 0.6).mean()),
        "proactive_rate_at_tau": float((p_test[y_test == 1] >= savings[1]["tau"]).mean()),
        "best_baseline_mae": best_baseline["test"]["mae"],
        "mae_improvement_pct": 100
        * (1 - best["metrics"]["test"]["mae"] / best_baseline["test"]["mae"]),
        "baselines": base_results,
        "breach_rate_test": float(y_test.mean()),
    }

    registry = ModelRegistry(settings.models_dir)
    version = registry.save(
        best["model"],
        pipeline,
        {**best["config"], "embedder": settings.embedder},
        final,
        {
            "temperature": temperature,
            "logit_offset": scaler.offset,
            "conformal_q90": q90,
            "tau": savings[1]["tau"],
        },
    )
    registry.promote(version)
    final["version"] = version

    reports = settings.reports_dir
    ev.plot_all(reports / "figures", best["history"], y_test, p_raw, p_test, slices)
    experiments = pd.DataFrame(
        [
            {
                "run": r["name"],
                "epochs": len(r["history"]),
                "val_mae": r["metrics"]["val"]["mae"],
                **{f"test_{k}": v for k, v in r["metrics"]["test"].items()},
                "stormy_festival_mae": r["metrics"]["test_stormy_festival"]["mae"],
                "stormy_festival_rmse": r["metrics"]["test_stormy_festival"]["rmse"],
                "temperature": r["temperature"],
                "seconds": round(r["seconds"], 1),
            }
            for r in runs
        ]
    ).round(4)
    experiments.to_csv(reports / "experiments.csv", index=False)
    drift_report(table).to_csv(reports / "drift_psi.csv", index=False)
    (reports / "model_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return final
