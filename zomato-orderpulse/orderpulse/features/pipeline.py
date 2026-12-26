"""Feature table construction and the fit/transform encoder."""

from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from orderpulse.data.enrich import DataPackage
from orderpulse.features.rolling import prior_claim_count, rider_rolling_speed, trailing_count
from orderpulse.features.temporal import temporal_features

SLA_BREACH_MIN = 10
TRAFFIC_LEVEL = {"Low": 0, "Medium": 1, "High": 2, "Jam": 3}
BAD_WEATHER = ["Stormy", "Fog", "Sandstorms"]

CATEGORICAL = [
    "restaurant_id",
    "zone_id",
    "rider_id",
    "city",
    "city_type",
    "weather",
    "traffic_density",
    "vehicle_type",
]
DENSE = [
    "distance_km",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_breakfast",
    "is_lunch",
    "is_snack",
    "is_dinner",
    "is_match_window",
    "is_festival",
    "traffic_level",
    "bad_weather",
    "promised_eta_min",
    "rider_age",
    "rider_rating",
    "vehicle_condition",
    "multiple_deliveries",
    "order_value_log",
    "avg_prep_time_min",
    "kitchen_capacity",
    "restaurant_rating",
    "is_cloud_kitchen",
    "kitchen_load_30m",
    "load_ratio",
    "zone_density_60m",
    "rider_speed_roll",
    "refund_count_30d",
    "weather_x_zone",
    "traffic_x_distance",
    "festival_x_traffic",
]
IMPUTED = ["rider_age", "rider_rating", "multiple_deliveries"]


def derive_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute every column that is a function of other columns."""
    out = df.copy()
    traffic = out["traffic_density"].astype(object).map(TRAFFIC_LEVEL).fillna(1.5).astype("float32")
    bad = out["weather"].astype(object).isin(BAD_WEATHER).astype("float32")
    out["traffic_level"] = traffic
    out["bad_weather"] = bad
    out["load_ratio"] = out["kitchen_load_30m"] / out["kitchen_capacity"]
    out["weather_x_zone"] = bad * out["zone_density_60m"]
    out["traffic_x_distance"] = traffic * out["distance_km"]
    out["festival_x_traffic"] = out["is_festival"].astype("float32") * traffic
    return out


def time_split(placed: pd.Series) -> pd.Series:
    """Label the first 70% of dates train, the next 15% val and the rest test."""
    day = placed.dt.tz_localize(None).dt.normalize()
    days = np.sort(day.unique())
    val_start = days[int(len(days) * 0.70)]
    test_start = days[int(len(days) * 0.85)]
    return pd.Series(
        np.select([day < val_start, day < test_start], ["train", "val"], "test"),
        index=placed.index,
    )


def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Use categories for repeated strings and the smallest numeric types."""
    out = df.copy()
    for name in out.columns:
        col = out[name]
        if col.dtype == object or isinstance(col.dtype, pd.StringDtype):
            if col.nunique() < 0.5 * len(col):
                out[name] = col.astype("category")
        elif col.dtype == "float64":
            out[name] = col.astype("float32")
        elif col.dtype.kind == "i":
            out[name] = pd.to_numeric(col, downcast="integer")
    return out


def build_feature_table(package: DataPackage) -> tuple[pd.DataFrame, dict[str, float]]:
    """Join the tables and compute features using only information available at order time.

    Args:
        package: Output of :func:`orderpulse.data.enrich.enrich`.

    Returns:
        The feature table and memory use before and after optimisation (MB).
    """
    orders = package.orders.reset_index(drop=True)
    restaurants = package.restaurants.rename(columns={"rating": "restaurant_rating"})
    df = orders.merge(restaurants, on="restaurant_id", how="left", validate="m:1")
    df = df.merge(
        package.prep_logs[["order_id", "kitchen_note"]], on="order_id", how="left", validate="1:1"
    )
    df = pd.concat([df, temporal_features(df["order_placed_at"])], axis=1)
    df["kitchen_load_30m"] = trailing_count(df, "restaurant_id", "order_placed_at", "30min")
    df["zone_density_60m"] = trailing_count(df, "zone_id", "order_placed_at", "60min")
    df["rider_speed_roll"] = rider_rolling_speed(df, package.rider_pings)
    tickets = package.support_tickets
    claims = tickets[tickets["resolution"].isin(["credit", "refund", "escalated"])]
    df["refund_count_30d"] = prior_claim_count(df, claims)
    df["order_value_log"] = np.log(df["order_value_inr"])
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["sla_breach"] = (df["delay_min"] > SLA_BREACH_MIN).astype("int8")
    df["refund_claimed"] = df["order_id"].isin(claims["order_id"]).astype("int8")
    df["split"] = time_split(df["order_placed_at"])
    df = derive_interactions(df)
    before = df.memory_usage(deep=True).sum()
    as_default = df.astype(
        {
            c: ("object" if df[c].dtype.kind == "O" else "float64")
            for c in df.columns
            if df[c].dtype.kind in "Of"
        }
    )
    naive = as_default.memory_usage(deep=True).sum()
    small = optimize_memory(df)
    after = small.memory_usage(deep=True).sum()
    memory = {
        "naive_mb": float(naive / 1e6),
        "loaded_mb": float(before / 1e6),
        "optimised_mb": float(after / 1e6),
        "reduction_pct": float(100 * (1 - after / naive)),
    }
    return small, memory


@dataclass
class Encoded:
    """Model-ready arrays."""

    categorical: NDArray[np.int64]
    dense: NDArray[np.float32]
    notes: list[str]


class FeaturePipeline:
    """Imputation, category encoding and scaling, fitted on the training split only."""

    def __init__(self) -> None:
        """Create an unfitted pipeline."""
        self.vocab: dict[str, dict[str, int]] = {}
        self.medians: dict[str, float] = {}
        self.group_medians: dict[str, dict[tuple[str, str], float]] = {}
        self.mean: NDArray[np.float32] = np.zeros(len(DENSE), dtype=np.float32)
        self.std: NDArray[np.float32] = np.ones(len(DENSE), dtype=np.float32)

    def fit(self, train: pd.DataFrame) -> Self:
        """Learn medians, vocabularies and scaling statistics from ``train``."""
        for col in CATEGORICAL:
            values = sorted(train[col].dropna().astype(str).unique())
            self.vocab[col] = {v: i for i, v in enumerate(values, start=1)}  # 0 = unknown
        keys = [train["city"].astype(str), train["weather"].astype(str)]
        for col in DENSE:
            if col in train:
                self.medians[col] = float(np.nan_to_num(train[col].astype("float32").median()))
        for col in IMPUTED:
            grouped = train[col].groupby(keys).median().dropna()
            pairs: dict[Any, Any] = grouped.to_dict()
            self.group_medians[col] = {(str(c), str(w)): float(v) for (c, w), v in pairs.items()}
        matrix = self._impute(train)
        self.mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        # A column that never varies in training (e.g. no match nights yet) carries no learned
        # signal. It is zeroed at transform time; otherwise BatchNorm would blow it up later.
        self.std = np.where(std < 1e-6, np.inf, std).astype(np.float32)
        return self

    def _impute(self, df: pd.DataFrame) -> NDArray[np.float32]:
        filled = df[DENSE].astype("float32").copy()
        pairs = pd.Series(
            list(zip(df["city"].astype(str), df["weather"].astype(str), strict=True)),
            index=df.index,
        )
        for col in IMPUTED:
            missing = filled[col].isna()
            if missing.any():
                filled.loc[missing, col] = pairs[missing].map(self.group_medians[col])
        return np.asarray(filled.fillna(self.medians).to_numpy(dtype=np.float32))

    def transform(self, df: pd.DataFrame) -> Encoded:
        """Encode ``df``; unseen categories map to index 0."""
        categorical = np.stack(
            [
                df[c].astype(str).map(self.vocab[c]).fillna(0).to_numpy(dtype=np.int64)
                for c in CATEGORICAL
            ],
            axis=1,
        )
        dense = (self._impute(df) - self.mean) / self.std
        notes = df["kitchen_note"].astype(object).fillna("").astype(str).tolist()
        return Encoded(categorical.astype(np.int64), dense.astype(np.float32), notes)

    @property
    def cardinalities(self) -> list[int]:
        """Vocabulary size per categorical column, including the unknown slot."""
        return [len(self.vocab[c]) + 1 for c in CATEGORICAL]

    def state_dict(self) -> dict[str, Any]:
        """Serialisable state."""
        return dict(self.__dict__)

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        """Rebuild a fitted pipeline."""
        pipeline = cls()
        pipeline.__dict__.update(state)
        return pipeline
