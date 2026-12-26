"""Pandera contracts for the cleaned tables."""

import pandas as pd
import pandera.pandas as pa

ORDER_SCHEMA = pa.DataFrameSchema(
    {
        "order_id": pa.Column(str, pa.Check.str_matches(r"^ZMT-[A-Z]+-\d{8}-\d{6}$"), unique=True),
        "customer_id": pa.Column(str, pa.Check.str_matches(r"^CUS-\d{8}$")),
        "restaurant_lat": pa.Column(float, pa.Check.in_range(6, 38)),
        "restaurant_lon": pa.Column(float, pa.Check.in_range(68, 98)),
        "drop_lat": pa.Column(float, pa.Check.in_range(6, 38)),
        "drop_lon": pa.Column(float, pa.Check.in_range(68, 98)),
        "promised_eta_min": pa.Column("int16", pa.Check.in_range(20, 55)),
        "actual_delivery_min": pa.Column(float, pa.Check.in_range(1, 180), coerce=True),
        "order_value_inr": pa.Column("float32", pa.Check.gt(0)),
    },
    checks=pa.Check(lambda d: d["picked_up_at"] >= d["order_placed_at"], name="pickup_after_order"),
)


def validate_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Validate the orders table, raising on the first contract violation."""
    validated: pd.DataFrame = ORDER_SCHEMA.validate(orders)
    return validated
