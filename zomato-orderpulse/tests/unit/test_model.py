import torch

from orderpulse.models.dataset import OrderDataset, collate_fn, make_loader
from orderpulse.models.experiments import experiment_grid, prepare, run_one
from orderpulse.models.network import NetworkConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.trainer import EarlyStopping, TrainConfig, Trainer, set_seed


def small_batch(n=64):
    set_seed(0)
    cards = [20, 8, 30, 4, 4, 7, 5, 3]
    cats = torch.stack([torch.randint(0, c, (n,)) for c in cards], 1)
    return cards, {
        "categorical": cats,
        "dense": torch.randn(n, 32),
        "text": torch.randn(n, 384),
        "delay": torch.randn(n) * 8,
        "breach": (torch.rand(n) > 0.7).float(),
    }


def test_output_shapes_and_variants():
    cards, batch = small_batch()
    for overrides in ({}, {"use_text": False}, {"entity_mode": "onehot"}):
        model = OrderPulseNet(NetworkConfig(cardinalities=cards, **overrides))
        delay, logit = model(batch["categorical"], batch["dense"], batch["text"])
        assert delay.shape == logit.shape == (64,)


def test_one_batch_overfit():
    cards, batch = small_batch()
    model = OrderPulseNet(NetworkConfig(cardinalities=cards, unknown_rate=0))
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    trainer = Trainer(model, TrainConfig(lr=1e-2, weight_decay=0), 2.0, None)
    for _ in range(300):
        reg, cls = trainer.losses(batch)
        trainer.optimiser.zero_grad()
        (reg + 5 * cls).backward()
        trainer.optimiser.step()
    reg, cls = trainer.losses(batch)
    assert float(reg) < 2.0 and float(cls) < 0.05


def test_dataset_and_collate(features):
    import numpy as np

    from orderpulse.features.pipeline import FeaturePipeline

    pipeline = FeaturePipeline().fit(features)
    data = OrderDataset(pipeline.transform(features.head(5)), np.zeros((5, 384)), features.head(5))
    assert collate_fn([data[0], data[1]])["dense"].shape == (2, 32)
    assert len(next(iter(make_loader(data, 5, shuffle=False)))["delay"]) == 5


def test_early_stopping():
    stopper = EarlyStopping(patience=2)
    assert [stopper.step(v) for v in (1.0, 0.9, 0.95, 0.96)] == [False, False, False, True]


def test_experiment_variants_train(settings):
    _, pipeline, splits = prepare(settings)
    grid = {name: (config, o) for name, config, o in experiment_grid()}
    assert len(grid) >= 10
    for name in ("mse", "pos_weight_sqrt"):
        config, overrides = grid[name]
        from dataclasses import replace

        run = run_one(name, replace(config, max_epochs=1), overrides, pipeline, splits, settings)
        assert run["metrics"]["test"]["mae"] > 0


def test_registry_round_trip(settings):
    registry = ModelRegistry(settings.models_dir)
    bundle = registry.load()
    assert bundle.version == "v1"
    assert bundle.calibration["temperature"] > 0
