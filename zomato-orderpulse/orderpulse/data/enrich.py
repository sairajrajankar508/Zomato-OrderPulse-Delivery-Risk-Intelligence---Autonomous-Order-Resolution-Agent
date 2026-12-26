"""Builds the supporting tables (spec section 4.4). Vectorised and seeded."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from orderpulse.config import SEED
from orderpulse.data.text_library import (
    CUISINES,
    DELAY_NOTES,
    DISHES,
    NORMAL_NOTES,
    ticket_templates,
)
from orderpulse.features.geo import haversine_km

CITY_BASE = {"Metropolitan": 10, "Urban": 12, "Semi-Urban": 16}
# The spec quotes 2.6 min/km. On this dataset that gives a mean delay of -15 min and only 1.3%
# SLA breaches, against the "~18%" the spec expects. 0.6 min/km reproduces ~18%.
ETA_MIN_PER_KM = 0.6
N_CUSTOMERS = 9000
N_SERIAL_COMPLAINERS = 60
TARGET_TICKETS = 6000


@dataclass
class DataPackage:
    """The generated tables."""

    orders: pd.DataFrame
    restaurants: pd.DataFrame
    prep_logs: pd.DataFrame
    rider_pings: pd.DataFrame
    support_tickets: pd.DataFrame


def assign_ids_and_zones(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``restaurant_id``, ``zone_id`` (lat/lon grid cell) and ``order_id``."""
    out = df.copy()
    key = (
        out["restaurant_lat"].round(4).astype(str)
        + ","
        + out["restaurant_lon"].round(4).astype(str)
    )
    number = pd.Series(pd.factorize(key, sort=True)[0] + 1, index=out.index)
    out["restaurant_id"] = "RST-" + out["city_code"] + "-" + number.astype(str).str.zfill(5)

    cells = {}
    for col in ("restaurant_lat", "restaurant_lon"):
        low = out.groupby("city")[col].transform("min")
        offset = out[col] - low
        edges = np.arange(0, offset.max() + 0.06, 0.03)
        cells[col] = pd.cut(offset, edges.tolist(), labels=False, include_lowest=True).astype(int)
    out["zone_id"] = (
        out["city_code"]
        + "-GRID"
        + cells["restaurant_lat"].astype(str).str.zfill(2)
        + "-"
        + cells["restaurant_lon"].astype(str).str.zfill(2)
    )
    day = out["order_placed_at"].dt.strftime("%Y%m%d")
    seq = pd.Series(np.arange(1, len(out) + 1), index=out.index).astype(str).str.zfill(6)
    out["order_id"] = "ZMT-" + out["city_code"] + "-" + day + "-" + seq
    return out


def quoted_eta(distance_km: float, city_base: int = CITY_BASE["Metropolitan"]) -> int:
    """ETA for a single order, in minutes."""
    return int(min(max(round(8 + ETA_MIN_PER_KM * distance_km + city_base), 20), 55))


def add_promised_eta(df: pd.DataFrame) -> pd.DataFrame:
    """``round(8 + ETA_MIN_PER_KM * distance_km + city_base)`` clipped to 20-55 minutes."""
    out = df.copy()
    out["distance_km"] = haversine_km(
        out["restaurant_lat"], out["restaurant_lon"], out["drop_lat"], out["drop_lon"]
    )
    base = out["city_type"].map(CITY_BASE).fillna(CITY_BASE["Metropolitan"]).astype(float)
    eta = np.round(8 + ETA_MIN_PER_KM * out["distance_km"] + base)
    out["promised_eta_min"] = eta.clip(20, 55).astype("int16")
    return out


def build_restaurants(
    orders: pd.DataFrame, rng: np.random.Generator, history_end: pd.Timestamp
) -> pd.DataFrame:
    """One row per restaurant.

    ``avg_prep_time_min`` uses only orders before ``history_end`` (the training period).
    """
    ids = np.sort(orders["restaurant_id"].unique())
    n = len(ids)
    prep = (orders["picked_up_at"] - orders["order_placed_at"]).dt.total_seconds() / 60 - 5.25
    past = orders["order_placed_at"] < history_end
    mean_prep = prep[past].groupby(orders.loc[past, "restaurant_id"]).mean()
    return pd.DataFrame(
        {
            "restaurant_id": ids,
            "cuisine_primary": rng.choice(CUISINES, n),
            "avg_prep_time_min": mean_prep.reindex(ids)
            .fillna(prep[past].mean())
            .to_numpy(dtype="float32"),
            "kitchen_capacity": rng.integers(3, 16, n).astype("int16"),
            "rating": np.clip(rng.normal(4.0, 0.4, n), 1, 5).round(1).astype("float32"),
            "is_cloud_kitchen": rng.random(n) < 0.2,
        }
    )


def add_customers_and_value(
    orders: pd.DataFrame, restaurants: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Assign customers and a log-normal basket value per cuisine."""
    out = orders.copy()
    n = len(out)
    weight = rng.gamma(2.0, 1.0, N_CUSTOMERS)
    weight[:N_SERIAL_COMPLAINERS] = weight.mean() * 8
    number = rng.choice(N_CUSTOMERS, n, p=weight / weight.sum())
    out["customer_id"] = "CUS-" + pd.Series(number + 10_000_000, index=out.index).astype(str)
    cuisine = out["restaurant_id"].map(restaurants.set_index("restaurant_id")["cuisine_primary"])
    median = cuisine.map({c: 300 + 20 * i for i, c in enumerate(CUISINES)}).to_numpy(dtype=float)
    value = median * rng.lognormal(0.0, 0.45, n)
    party = rng.random(n) < 0.01
    value = np.where(party, value * rng.uniform(3, 6, n), value)
    out["order_value_inr"] = np.clip(value, 90, 4500).round(0).astype("float32")
    return out


def build_prep_logs(orders: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Acceptance time, ready time (about 3% missing) and a kitchen note."""
    n = len(orders)
    accepted = orders["order_placed_at"] + pd.to_timedelta(rng.uniform(0.5, 3, n), unit="min")
    ready = orders["picked_up_at"] - pd.to_timedelta(rng.uniform(1, 6, n), unit="min")
    ready = ready.where(ready > accepted, accepted)
    lag = (orders["picked_up_at"] - orders["order_placed_at"]).dt.total_seconds() / 60
    p_delay = np.clip(0.06 + 0.025 * (lag.to_numpy() - 5), 0.05, 0.45)
    draw = rng.random(n)
    note = np.where(draw < p_delay, rng.choice(DELAY_NOTES, n), rng.choice(NORMAL_NOTES, n)).astype(
        object
    )
    note[rng.random(n) < 0.3] = ""
    return pd.DataFrame(
        {
            "order_id": orders["order_id"].to_numpy(),
            "accepted_at": accepted.to_numpy(),
            "food_ready_at": ready.mask(rng.random(n) < 0.03).to_numpy(),
            "kitchen_note": note,
        }
    )


def build_rider_pings(orders: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Straight-line GPS traces with noise, gaps and 1% jump outliers."""
    delivered = orders["order_placed_at"] + pd.to_timedelta(orders["actual_delivery_min"], unit="m")
    travel = (delivered - orders["picked_up_at"]).dt.total_seconds().to_numpy().clip(min=180)
    counts = (travel // 45).astype(int) + 1
    idx = np.repeat(np.arange(len(orders)), counts)
    step = np.arange(len(idx)) - np.repeat(np.cumsum(counts) - counts, counts)
    frac = step / np.repeat(counts - 1, counts)
    seconds = np.clip(frac * travel[idx] + rng.uniform(-7, 7, len(idx)), 0, None)

    def path(start: str, end: str) -> np.ndarray:
        a = orders[start].to_numpy()[idx]
        b = orders[end].to_numpy()[idx]
        noisy = a + (b - a) * frac + rng.normal(0, 15 / 111_000, len(idx))
        return np.asarray(noisy)

    lat, lon = path("restaurant_lat", "drop_lat"), path("restaurant_lon", "drop_lon")
    jump = rng.random(len(idx)) < 0.01
    lat = np.where(jump, lat + rng.choice([-0.025, 0.025], len(idx)), lat)

    gap_order = rng.random(len(orders)) < 0.08
    gap_start = rng.uniform(0.1, 0.6, len(orders)) * travel
    gap_end = gap_start + rng.uniform(180, 480, len(orders))
    in_gap = gap_order[idx] & (seconds > gap_start[idx]) & (seconds < gap_end[idx])
    keep = ~in_gap & (rng.random(len(idx)) > 0.05)

    idx, seconds, lat, lon = idx[keep], seconds[keep], lat[keep], lon[keep]
    km = haversine_km(np.roll(lat, 1), np.roll(lon, 1), lat, lon)
    dt = seconds - np.roll(seconds, 1)
    same = idx == np.roll(idx, 1)
    speed = np.where(same & (dt > 0), km / np.maximum(dt, 1) * 3600, np.nan)
    ts = orders["picked_up_at"].iloc[idx].reset_index(drop=True) + pd.to_timedelta(
        seconds, unit="s"
    )
    return pd.DataFrame(
        {
            "order_id": pd.Categorical(orders["order_id"].to_numpy()[idx]),
            "rider_id": pd.Categorical(orders["rider_id"].to_numpy()[idx]),
            "ping_ts": ts,
            "lat": lat.astype("float32"),
            "lon": lon.astype("float32"),
            "speed_kmph": np.minimum(speed, 80).astype("float32"),
        }
    )


def _ticket_probability(orders: pd.DataFrame) -> np.ndarray:
    delay = (orders["actual_delivery_min"] - orders["promised_eta_min"]).to_numpy(dtype=float)
    weight = 0.05 + 1 / (1 + np.exp(-(delay - 12) / 3))
    weight = weight * np.where(orders["weather"].eq("Stormy"), 1.6, 1.0)
    serial = (
        orders["customer_id"].str[4:].astype(int).to_numpy() < 10_000_000 + N_SERIAL_COMPLAINERS
    )
    weight = np.where(serial, np.maximum(weight * 5, 0.45), weight)
    low, high = 0.0, 50.0
    for _ in range(40):  # bisection for the scale that yields TARGET_TICKETS
        mid = (low + high) / 2
        low, high = (
            (mid, high) if np.minimum(weight * mid, 0.95).sum() < TARGET_TICKETS else (low, mid)
        )
    return np.asarray(np.minimum(weight * low, 0.95))


def build_support_tickets(orders: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Customer tickets with intent, the human agent's resolution and CSAT."""
    raised = rng.random(len(orders)) < _ticket_probability(orders)
    t = orders[raised].reset_index(drop=True)
    n = len(t)
    delay = (t["actual_delivery_min"] - t["promised_eta_min"]).to_numpy(dtype=float)
    value = t["order_value_inr"].to_numpy(dtype=float)
    serial = t["customer_id"].str[4:].astype(int).to_numpy() < 10_000_000 + N_SERIAL_COMPLAINERS
    intents = ["late_delivery", "cold_food", "missing_item", "spillage", "wrong_order"]
    intent = np.where(
        delay > 10,
        rng.choice(intents, n, p=[0.66, 0.24, 0.03, 0.05, 0.02]),
        rng.choice(intents, n, p=[0.14, 0.28, 0.22, 0.20, 0.16]),
    ).astype(object)
    intent[serial & (rng.random(n) < 0.5)] = "refund_abuse"

    late_pay = np.minimum(0.2 * value, 150)
    item_pay = np.minimum(0.3 * value, 200)
    resolution = np.select(
        [
            intent == "refund_abuse",
            (intent == "late_delivery") & (delay > 15),
            intent == "late_delivery",
            np.isin(intent, ["missing_item", "wrong_order"]),
        ],
        ["escalated", "credit", "apology", "refund"],
        default="credit",
    ).astype(object)
    goodwill = rng.random(n) < 0.12
    resolution[goodwill & (resolution == "apology")] = "credit"
    credit = np.select(
        [resolution == "refund", (resolution == "credit") & (intent == "late_delivery")],
        [item_pay, np.where(delay > 15, late_pay, 50)],
        default=np.where(resolution == "credit", np.minimum(0.25 * value, 120), 0),
    )

    templates = ticket_templates()
    pick = rng.integers(0, 25, n)
    dish = rng.choice(DISHES, n)
    minutes = np.maximum(t["actual_delivery_min"].to_numpy(dtype=int), 5)
    messages = [
        templates[i][p].format(mins=m, dish=d)
        for i, p, m, d in zip(intent, pick, minutes, dish, strict=True)
    ]
    for pos in np.flatnonzero(rng.random(n) < 0.25):  # typo injection: swap two letters
        text = messages[pos]
        cut = int(rng.integers(1, max(2, len(text) - 2)))
        messages[pos] = text[:cut] + text[cut + 1] + text[cut] + text[cut + 2 :]

    created = t["order_placed_at"] + pd.to_timedelta(
        t["actual_delivery_min"].to_numpy(dtype=float) + rng.uniform(1, 30, n), unit="min"
    )
    csat = pd.array(np.clip(np.round(rng.normal(3.4 - delay.clip(0) / 15, 0.9)), 1, 5), "Int8")
    csat[rng.random(n) < 0.4] = pd.NA
    gold = t["customer_id"].str[4:].astype(int).to_numpy() % 4 == 0
    return pd.DataFrame(
        {
            "ticket_id": [f"TKT-{i:08d}" for i in range(1, n + 1)],
            "order_id": t["order_id"],
            "customer_id": t["customer_id"],
            "is_gold_member": gold,
            "created_at": created,
            "message": messages,
            "intent": pd.Categorical(intent),
            "resolution": pd.Categorical(resolution),
            "credit_inr": credit.round().astype("float32"),
            "csat": csat,
        }
    )


def is_gold_customer(customer_id: str) -> bool:
    """Gold status used throughout the synthetic package (one customer in four)."""
    return int(customer_id[4:]) % 4 == 0


def enrich(clean: pd.DataFrame, history_end: pd.Timestamp, seed: int = SEED) -> DataPackage:
    """Build the full data package from the cleaned core table.

    Args:
        clean: Output of :func:`orderpulse.data.cleaning.clean_orders`.
        history_end: Start of the validation period; restaurant history stops here.
        seed: Seed for every random draw.

    Returns:
        All generated tables.
    """
    rng = np.random.default_rng(seed)
    orders = add_promised_eta(assign_ids_and_zones(clean))
    restaurants = build_restaurants(orders, rng, history_end)
    orders = add_customers_and_value(orders, restaurants, rng)
    return DataPackage(
        orders=orders,
        restaurants=restaurants,
        prep_logs=build_prep_logs(orders, rng),
        rider_pings=build_rider_pings(orders, rng),
        support_tickets=build_support_tickets(orders, rng),
    )
