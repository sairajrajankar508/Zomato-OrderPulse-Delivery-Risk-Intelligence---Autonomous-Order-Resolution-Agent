"""Order timeline lookup."""

from typing import Any

import pandas as pd

from orderpulse.agent.state import OrderTimeline

CONGESTED_DENSITY = 3


class TimelineStore:
    """Joins the feature table, prep logs and the last rider ping of each order."""

    def __init__(
        self, orders: pd.DataFrame, prep_logs: pd.DataFrame, last_pings: pd.DataFrame
    ) -> None:
        """Index the three tables by ``order_id``."""
        self.orders = orders.set_index("order_id", drop=False)
        self.prep = prep_logs.set_index("order_id")
        self.pings = last_pings.set_index("order_id")

    @staticmethod
    def _row(table: pd.DataFrame, order_id: str) -> dict[Any, Any] | None:
        if order_id not in table.index:
            return None
        return dict(table.loc[[order_id]].to_dict("records")[0])

    def get(self, order_id: str, as_of: str | None = None) -> OrderTimeline | None:
        """Timeline as it looked at ``as_of`` (default: after delivery)."""
        if order_id not in self.orders.index:
            return None
        row: dict[Any, Any] = self.orders.loc[[order_id]].to_dict("records")[0]
        placed = row["order_placed_at"]
        delivered = placed + pd.Timedelta(minutes=float(row["actual_delivery_min"]))
        now = None if as_of is None else pd.Timestamp(as_of)
        if now is not None and now.tzinfo is None:
            now = now.tz_localize("Asia/Kolkata")

        def seen(value: pd.Timestamp | None) -> str | None:
            if value is None or pd.isna(value) or (now is not None and value > now):
                return None
            return str(value.isoformat())

        prep = self._row(self.prep, order_id)
        ping = self._row(self.pings, order_id)
        last_ping = None
        if ping is not None and seen(ping["ping_ts"]) is not None:
            last_ping = {
                "ts": ping["ping_ts"].isoformat(),
                "lat": float(ping["lat"]),
                "lon": float(ping["lon"]),
            }
        done = seen(delivered) is not None
        eta = delivered if done else placed + pd.Timedelta(minutes=int(row["promised_eta_min"]))
        return OrderTimeline(
            order_id=order_id,
            customer_id=str(row["customer_id"]),
            placed_at=placed.isoformat(),
            accepted_at=None if prep is None else seen(prep["accepted_at"]),
            food_ready_at=None if prep is None else seen(prep["food_ready_at"]),
            picked_up_at=seen(row["picked_up_at"]),
            delivered_at=seen(delivered),
            last_ping=last_ping,
            current_eta_at=eta.isoformat(),
            promised_eta_min=int(row["promised_eta_min"]),
            delay_min=float(row["delay_min"]) if done else None,
            order_value_inr=float(row["order_value_inr"]),
            refund_count_30d=int(row["refund_count_30d"]),
            zone_congested=bool(row["zone_density_60m"] >= CONGESTED_DENSITY),
        )
