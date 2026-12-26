"""Versioned model storage with a promoted ("production") pointer."""

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from orderpulse.features.pipeline import FeaturePipeline
from orderpulse.models.network import NetworkConfig, OrderPulseNet


@dataclass
class ModelBundle:
    """Everything needed to serve a model."""

    model: OrderPulseNet
    pipeline: FeaturePipeline
    config: dict[str, Any]
    metrics: dict[str, Any]
    calibration: dict[str, float]
    version: str


class ModelRegistry:
    """Saves, loads and promotes ``v{n}`` directories.

    ``encoders.pkl`` is a pickle: only load registries you created yourself.
    """

    def __init__(self, root: Path) -> None:
        """Use ``root`` as the registry directory."""
        self.root = root

    def versions(self) -> list[int]:
        """Existing version numbers."""
        return sorted(int(p.name[1:]) for p in self.root.glob("v*") if p.name[1:].isdigit())

    def save(
        self,
        model: OrderPulseNet,
        pipeline: FeaturePipeline,
        config: dict[str, Any],
        metrics: dict[str, Any],
        calibration: dict[str, float],
    ) -> str:
        """Write a new version and return its name."""
        version = f"v{max(self.versions(), default=0) + 1}"
        folder = self.root / version
        folder.mkdir(parents=True)
        torch.save(model.state_dict(), folder / "model.pt")
        payload = {**config, "network": asdict(model.config)}
        for name, data in (
            ("config.json", payload),
            ("metrics.json", metrics),
            ("calibration.json", calibration),
        ):
            (folder / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
        with (folder / "encoders.pkl").open("wb") as handle:
            pickle.dump(pipeline.state_dict(), handle)
        return version

    def promote(self, version: str) -> None:
        """Mark ``version`` as the one the service loads."""
        if not (self.root / version / "model.pt").exists():
            raise FileNotFoundError(f"unknown model version {version}")
        (self.root / "PRODUCTION").write_text(version, encoding="utf-8")

    def load(self, version: str | None = None) -> ModelBundle:
        """Load ``version``, or the promoted one."""
        version = version or (self.root / "PRODUCTION").read_text(encoding="utf-8").strip()
        folder = self.root / version

        def read(name: str) -> Any:
            return json.loads((folder / name).read_text(encoding="utf-8"))

        config = read("config.json")
        model = OrderPulseNet(NetworkConfig(**config["network"]))
        model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
        model.eval()
        with (folder / "encoders.pkl").open("rb") as handle:
            pipeline = FeaturePipeline.from_state(pickle.load(handle))
        return ModelBundle(
            model, pipeline, config, read("metrics.json"), read("calibration.json"), version
        )
