"""End-to-end data stage: raw CSV -> processed Parquet tables."""

import json
import time

from orderpulse.config import Settings
from orderpulse.core.logging import get_logger
from orderpulse.data.cleaning import clean_orders
from orderpulse.data.enrich import enrich
from orderpulse.data.loaders import load_orders_base
from orderpulse.data.validation import validate_orders
from orderpulse.features.pipeline import build_feature_table, time_split


def build_data(settings: Settings) -> dict[str, object]:
    """Clean, enrich, featurise and save every table.

    Returns:
        Data-quality, memory and timing statistics (also written to ``data_stats.json``).
    """
    start = time.perf_counter()
    clean, stats = clean_orders(load_orders_base(settings.raw_dir / "orders_base.csv"))
    split = time_split(clean["order_placed_at"])
    history_end = clean.loc[split == "val", "order_placed_at"].min().normalize()
    package = enrich(clean, history_end)
    validate_orders(package.orders)
    features, memory = build_feature_table(package)

    out = settings.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out / "features.parquet", index=False)
    package.orders.to_parquet(out / "orders.parquet", index=False)
    package.restaurants.to_parquet(out / "restaurants.parquet", index=False)
    package.prep_logs.to_parquet(out / "prep_logs.parquet", index=False)
    package.rider_pings.to_parquet(out / "rider_pings.parquet", index=False, row_group_size=200_000)
    package.support_tickets.to_parquet(out / "tickets.parquet", index=False)

    days = features.groupby("split", observed=True)["order_placed_at"].agg(["min", "max", "size"])
    summary: dict[str, object] = {
        "cleaning": stats,
        "memory": memory,
        "pipeline_seconds": round(time.perf_counter() - start, 1),
        "rows": {
            "orders": len(package.orders),
            "restaurants": len(package.restaurants),
            "customers": int(package.orders["customer_id"].nunique()),
            "zones": int(package.orders["zone_id"].nunique()),
            "rider_pings": len(package.rider_pings),
            "tickets": len(package.support_tickets),
        },
        "breach_rate": float(features["sla_breach"].mean()),
        "delay_min": {k: float(v) for k, v in features["delay_min"].describe().items()},
        "splits": {
            str(k): {
                "from": str(r["min"].date()),
                "to": str(r["max"].date()),
                "rows": int(r["size"]),
            }
            for k, r in days.to_dict("index").items()
        },
    }
    (out / "data_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    get_logger().info("data_built", seconds=summary["pipeline_seconds"])
    return summary


def read_stats(settings: Settings) -> dict[str, object]:
    """Statistics written by the last :func:`build_data` run."""
    data: dict[str, object] = json.loads(
        (settings.processed_dir / "data_stats.json").read_text(encoding="utf-8")
    )
    return data
