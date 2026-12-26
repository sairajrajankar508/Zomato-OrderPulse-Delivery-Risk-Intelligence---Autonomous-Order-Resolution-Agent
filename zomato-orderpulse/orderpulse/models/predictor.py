"""Serving-time predictor: feature lookup, inference, calibration and explanations."""

import asyncio

import numpy as np
import pandas as pd
import torch

from orderpulse.core.types import OrderFeatures, RiskPrediction
from orderpulse.data.enrich import quoted_eta
from orderpulse.features.pipeline import derive_interactions
from orderpulse.features.temporal import temporal_features
from orderpulse.models.calibration import sigmoid
from orderpulse.models.registry import ModelBundle
from orderpulse.rag.embedder import CachedEncoder

RESTAURANT_COLUMNS = [
    "avg_prep_time_min",
    "kitchen_capacity",
    "restaurant_rating",
    "is_cloud_kitchen",
    "city",
    "city_type",
]


class FeatureStore:
    """Looks up historical orders and fills features for new ones."""

    def __init__(self, table: pd.DataFrame) -> None:
        """Index the feature table by order and restaurant."""
        self.table = table.set_index("order_id", drop=False)
        self.restaurants = table.drop_duplicates("restaurant_id").set_index("restaurant_id")[
            RESTAURANT_COLUMNS
        ]
        numeric = table.select_dtypes(["number", "bool"]).astype("float32")
        self.defaults = numeric.median().to_dict()

    def get(self, order_id: str) -> pd.Series | None:
        """The stored row for ``order_id``, if any."""
        if order_id not in self.table.index:
            return None
        row: pd.Series = self.table.loc[[order_id]].iloc[0]
        return row

    def _recent(self, column: str, value: str, now: pd.Timestamp, minutes: int) -> int:
        placed = self.table["order_placed_at"]
        window = (placed >= now - pd.Timedelta(minutes=minutes)) & (placed < now)
        return int((self.table.loc[window, column] == value).sum())

    def row_for(self, order: OrderFeatures) -> pd.DataFrame:
        """One-row feature frame for ``order``; request values override stored ones."""
        stored = self.get(order.order_id)
        now = pd.Timestamp(order.order_placed_at)
        now = now.tz_localize("Asia/Kolkata") if now.tzinfo is None else now
        now = now.tz_convert("Asia/Kolkata")
        if stored is not None:
            row = stored.to_dict()
        else:
            row = dict(self.defaults)
            if order.restaurant_id in self.restaurants.index:
                row.update(self.restaurants.loc[order.restaurant_id].to_dict())
            else:
                row.update(city="unknown", city_type="unknown")
            row.update(
                rider_id="unknown",
                vehicle_type="unknown",
                refund_count_30d=0,
                kitchen_load_30m=self._recent("restaurant_id", order.restaurant_id, now, 30),
                zone_density_60m=self._recent("zone_id", order.zone_id, now, 60),
            )
            row["promised_eta_min"] = quoted_eta(order.distance_km)
        row.update(temporal_features(pd.Series([now])).iloc[0].to_dict())
        row.update(
            restaurant_id=order.restaurant_id,
            zone_id=order.zone_id,
            distance_km=order.distance_km,
            weather=order.weather,
            traffic_density=order.traffic_density,
            is_festival=order.is_festival,
            kitchen_note=order.kitchen_note,
        )
        return derive_interactions(pd.DataFrame([row]))

    def features_from_history(self, order_id: str) -> OrderFeatures | None:
        """Rebuild the request object for a stored order."""
        row = self.get(order_id)
        if row is None:
            return None
        return OrderFeatures(
            order_id=order_id,
            restaurant_id=str(row["restaurant_id"]),
            zone_id=str(row["zone_id"]),
            order_placed_at=row["order_placed_at"].to_pydatetime(),
            distance_km=float(row["distance_km"]),
            weather=str(row["weather"]),
            traffic_density=str(row["traffic_density"]),
            is_festival=bool(row["is_festival"]),
            kitchen_note=str(row["kitchen_note"]),
        )


def risk_band(probability: float) -> str:
    """LOW below 0.3, HIGH from 0.6."""
    return "HIGH" if probability >= 0.6 else "MEDIUM" if probability >= 0.3 else "LOW"


class TorchPredictor:
    """``Predictor`` backed by a registry bundle."""

    def __init__(self, bundle: ModelBundle, store: FeatureStore, encoder: CachedEncoder) -> None:
        """Hold the loaded model, feature store and note encoder."""
        self.bundle, self.store, self.encoder = bundle, store, encoder

    def _variants(self, row: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
        """The order plus one copy per risk factor with that factor neutralised."""
        base = row.iloc[0]
        median = self.store.defaults
        changes: list[tuple[str, str, object]] = [
            (f"weather={base['weather']}", "weather", "Sunny"),
            (f"traffic={base['traffic_density']}", "traffic_density", "Low"),
            ("kitchen_load_30m=high", "kitchen_load_30m", 0),
            ("zone_congestion=high", "zone_density_60m", 0),
            (f"distance_km={float(base['distance_km']):.1f}", "distance_km", median["distance_km"]),
            ("festival=True", "is_festival", False),
            ("multiple_deliveries", "multiple_deliveries", 0),
        ]
        frames, names = [row], []
        for name, column, value in changes:
            variant = row.copy()
            variant[column] = pd.Series([value], index=variant.index)
            frames.append(variant)
            names.append(name)
        return names, derive_interactions(pd.concat(frames, ignore_index=True))

    def predict_sync(self, order: OrderFeatures) -> RiskPrediction:
        """Blocking inference for one order."""
        names, frame = self._variants(self.store.row_for(order))
        encoded = self.bundle.pipeline.transform(frame)
        text = self.encoder.encode(encoded.notes)
        with torch.inference_mode():
            delay, logit = self.bundle.model(
                torch.from_numpy(encoded.categorical),
                torch.from_numpy(encoded.dense),
                torch.from_numpy(text),
            )
        calibration = self.bundle.calibration
        offset = calibration.get("logit_offset", 0.0)
        prob = sigmoid((logit.numpy() - offset) / calibration["temperature"])
        effect = prob[0] - prob[1:]
        drivers = [names[i] for i in np.argsort(-effect)[:3] if effect[i] > 0.01]
        estimate = float(delay[0])
        half = calibration.get("conformal_q90", 0.0)
        return RiskPrediction(
            order_id=order.order_id,
            predicted_delay_min=round(estimate, 1),
            sla_breach_probability=round(float(prob[0]), 4),
            risk_band=risk_band(float(prob[0])),
            top_drivers=drivers,
            model_version=f"orderpulse-net-{self.bundle.version}",
            delay_interval_min=(round(estimate - half, 1), round(estimate + half, 1)),
        )

    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        """Run inference in a worker thread."""
        return await asyncio.to_thread(self.predict_sync, order)
