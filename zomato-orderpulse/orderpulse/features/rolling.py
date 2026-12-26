"""Leak-free rolling and history features.

Every window is closed on the left: an order never sees itself or anything later.
"""

import numpy as np
import pandas as pd


def trailing_count(df: pd.DataFrame, key: str, time_col: str, window: str) -> pd.Series:
    """Count earlier rows with the same ``key`` in ``[t - window, t)``.

    Args:
        df: Table with ``key`` and ``time_col`` columns.
        key: Grouping column.
        time_col: Timestamp column.
        window: Pandas offset such as ``"30min"``.

    Returns:
        Counts aligned to ``df.index``.
    """
    ordered = df[[key, time_col]].sort_values([key, time_col], kind="stable")
    ordered["_one"] = 1.0
    counts = (
        ordered.set_index(time_col)
        .groupby(key, observed=True, sort=True)["_one"]
        .rolling(window, closed="left")
        .sum()
    )
    return pd.Series(counts.to_numpy(), index=ordered.index).fillna(0).reindex(df.index)


def rider_rolling_speed(orders: pd.DataFrame, pings: pd.DataFrame, window: int = 10) -> pd.Series:
    """Mean speed over the rider's last pings strictly before each order.

    Args:
        orders: Needs ``rider_id`` and ``order_placed_at``.
        pings: Needs ``rider_id``, ``ping_ts`` and ``speed_kmph``.
        window: Number of pings in the rolling mean.

    Returns:
        Speed aligned to ``orders.index``; NaN for riders with no history.
    """
    p = pings[["rider_id", "ping_ts", "speed_kmph"]].sort_values(["rider_id", "ping_ts"])
    p["roll"] = (
        p.groupby("rider_id", observed=True)["speed_kmph"]
        .rolling(window, min_periods=1)
        .mean()
        .to_numpy()
    )
    p["rider_id"] = p["rider_id"].astype(str)
    left = orders[["rider_id", "order_placed_at"]].copy()
    left["rider_id"] = left["rider_id"].astype(str)
    left["order_placed_at"] = left["order_placed_at"].dt.as_unit("ns")
    p["ping_ts"] = p["ping_ts"].dt.as_unit("ns")
    left["_pos"] = np.arange(len(left))
    merged = pd.merge_asof(
        left.sort_values("order_placed_at"),
        p.sort_values("ping_ts"),
        left_on="order_placed_at",
        right_on="ping_ts",
        by="rider_id",
        allow_exact_matches=False,
    ).sort_values("_pos")
    return pd.Series(merged["roll"].to_numpy(dtype="float32"), index=orders.index)


def prior_claim_count(orders: pd.DataFrame, claims: pd.DataFrame, days: int = 30) -> pd.Series:
    """Refund claims the customer raised in the ``days`` before each order.

    Args:
        orders: Needs ``customer_id`` and ``order_placed_at``.
        claims: Needs ``customer_id`` and ``created_at``; one row per claim.
        days: Look-back length.

    Returns:
        Counts aligned to ``orders.index``.
    """
    events = pd.concat(
        [
            pd.DataFrame(
                {"c": claims["customer_id"].astype(str), "t": claims["created_at"], "w": 1.0}
            ),
            pd.DataFrame(
                {"c": orders["customer_id"].astype(str), "t": orders["order_placed_at"], "w": 0.0}
            ),
        ],
        ignore_index=True,
    ).sort_values(["c", "t"], kind="stable")
    rolled = (
        events.set_index("t").groupby("c", sort=True)["w"].rolling(f"{days}D", closed="left").sum()
    )
    result = pd.Series(rolled.to_numpy(), index=events.index).fillna(0).sort_index()
    values = result.iloc[len(claims) :].to_numpy(dtype=np.int16)
    return pd.Series(values, index=orders.index)
