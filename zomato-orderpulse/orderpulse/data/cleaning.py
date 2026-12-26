"""Vectorised cleaning of the raw Kaggle table."""

import numpy as np
import pandas as pd

LAT_RANGE = (6.0, 38.0)
LON_RANGE = (68.0, 98.0)
TIMEZONE = "Asia/Kolkata"

# Prefix of Delivery_person_ID -> (city name, city code).
CITIES: dict[str, tuple[str, str]] = {
    "BANG": ("Bengaluru", "BLR"),
    "MUM": ("Mumbai", "MUM"),
    "HYD": ("Hyderabad", "HYD"),
    "PUNE": ("Pune", "PNQ"),
    "CHEN": ("Chennai", "MAA"),
    "KOL": ("Kolkata", "CCU"),
    "JAP": ("Jaipur", "JAI"),
    "DEH": ("Dehradun", "DED"),
    "COIMB": ("Coimbatore", "CJB"),
    "INDO": ("Indore", "IDR"),
    "RANCHI": ("Ranchi", "IXR"),
    "MYS": ("Mysuru", "MYQ"),
    "SUR": ("Surat", "STV"),
    "VAD": ("Vadodara", "BDQ"),
    "LUDH": ("Ludhiana", "LUH"),
    "KNP": ("Kanpur", "KNU"),
    "AGR": ("Agra", "AGR"),
    "ALH": ("Prayagraj", "IXD"),
    "BHP": ("Bhopal", "BHO"),
    "GOA": ("Goa", "GOI"),
    "AURG": ("Aurangabad", "IXU"),
    "KOC": ("Kochi", "COK"),
}

NUMERIC = {
    "Delivery_person_Age": "rider_age",
    "Delivery_person_Ratings": "rider_rating",
    "Vehicle_condition": "vehicle_condition",
    "multiple_deliveries": "multiple_deliveries",
}


def strip_strings(raw: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and turn ``"NaN "``-style strings into real nulls."""
    out = raw.apply(lambda s: s.str.strip())
    cleaned: pd.DataFrame = out.mask(out.isin(["NaN", "nan", "", "conditions NaN"]))
    return cleaned


def repair_coordinates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Take absolute values and drop rows that still fall outside India."""
    cols = ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon"]
    negative = int((df[cols] < 0).any(axis=1).sum())
    fixed = df.copy()
    fixed[cols] = fixed[cols].abs()
    inside = (
        fixed["restaurant_lat"].between(*LAT_RANGE)
        & fixed["restaurant_lon"].between(*LON_RANGE)
        & fixed["drop_lat"].between(*LAT_RANGE)
        & fixed["drop_lon"].between(*LON_RANGE)
    )
    stats = {"negative_coordinate_rows": negative, "dropped_outside_india": int((~inside).sum())}
    return fixed[inside], stats


def clean_orders(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean the raw table.

    Args:
        raw: All-string table from :func:`load_orders_base`.

    Returns:
        The typed table and a count of every issue fixed.
    """
    stats: dict[str, int] = {"raw_rows": len(raw)}
    stats["rows_with_string_nulls"] = int(
        raw.apply(lambda s: s.str.strip().str.endswith("NaN")).any(axis=1).sum()
    )
    s = strip_strings(raw)
    code = s["Delivery_person_ID"].str.extract(r"^(.*?)RES", expand=False)
    df = pd.DataFrame(
        {
            "rider_id": s["Delivery_person_ID"],
            "city": code.map({k: v[0] for k, v in CITIES.items()}).fillna(code),
            "city_code": code.map({k: v[1] for k, v in CITIES.items()}).fillna(code),
            "city_type": s["City"].replace({"Metropolitian": "Metropolitan"}).fillna("unknown"),
            "weather": s["Weatherconditions"].str.replace("conditions ", "").fillna("unknown"),
            "traffic_density": s["Road_traffic_density"].fillna("unknown"),
            "vehicle_type": s["Type_of_vehicle"].fillna("unknown"),
            "is_festival": s["Festival"].eq("Yes").fillna(False).astype(bool),
        }
    )
    for source, target in {
        "Restaurant_latitude": "restaurant_lat",
        "Restaurant_longitude": "restaurant_lon",
        "Delivery_location_latitude": "drop_lat",
        "Delivery_location_longitude": "drop_lon",
        **NUMERIC,
    }.items():
        df[target] = pd.to_numeric(s[source], errors="coerce").astype("float64")
    df["actual_delivery_min"] = pd.to_numeric(
        s["Time_taken(min)"].str.extract(r"(\d+)", expand=False), errors="coerce"
    )

    date = pd.to_datetime(s["Order_Date"], format="%d-%m-%Y", errors="coerce")
    placed = date + pd.to_timedelta(s["Time_Orderd"].astype(object), errors="coerce")
    picked = date + pd.to_timedelta(s["Time_Order_picked"].astype(object), errors="coerce")
    rolled = picked < placed
    picked = picked + pd.to_timedelta(np.where(rolled, 1, 0), unit="D")
    stats["midnight_rollovers_fixed"] = int(rolled.sum())
    df["order_placed_at"] = placed.dt.tz_localize(TIMEZONE)
    df["picked_up_at"] = picked.dt.tz_localize(TIMEZONE)

    required = ["order_placed_at", "picked_up_at", "actual_delivery_min", "city"]
    missing = df[required].isna().any(axis=1)
    stats["dropped_missing_time_or_target"] = int(missing.sum())
    df, coord_stats = repair_coordinates(df[~missing])
    stats.update(coord_stats)
    df = df.sort_values("order_placed_at", kind="stable").reset_index(drop=True)
    stats["clean_rows"] = len(df)
    return df, stats
