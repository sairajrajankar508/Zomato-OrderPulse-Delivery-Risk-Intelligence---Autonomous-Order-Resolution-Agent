import numpy as np
import pandas as pd
from conftest import make_raw

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.enrich import enrich
from orderpulse.data.loaders import iter_ping_chunks
from orderpulse.features.pipeline import DENSE, FeaturePipeline, build_feature_table
from orderpulse.features.rolling import trailing_count


def test_cleaning_handles_the_edge_cases():
    clean, stats = clean_orders(make_raw(200))
    assert stats["midnight_rollovers_fixed"] >= 1
    assert stats["dropped_outside_india"] == 1
    assert stats["negative_coordinate_rows"] == 1
    assert (clean["picked_up_at"] >= clean["order_placed_at"]).all()
    assert clean["rider_age"].isna().sum() == 1
    assert "Metropolitan" in set(clean["city_type"])


def test_enrich_is_reproducible():
    clean, _ = clean_orders(make_raw(200))
    end = clean["order_placed_at"].iloc[140]
    first, second = enrich(clean, end), enrich(clean, end)
    pd.testing.assert_frame_equal(first.orders, second.orders)
    pd.testing.assert_frame_equal(first.support_tickets, second.support_tickets)
    assert first.orders["promised_eta_min"].between(20, 55).all()


def test_trailing_count_excludes_self_and_future():
    t = pd.to_datetime(["2022-01-01 10:00", "2022-01-01 10:10", "2022-01-01 10:50"])
    df = pd.DataFrame({"k": ["a", "a", "a"], "t": t})
    assert trailing_count(df, "k", "t", "30min").tolist() == [0, 1, 0]


def test_no_future_information_leaks_into_features():
    """Features of past orders must not change when the future is deleted."""
    clean, _ = clean_orders(make_raw(500))
    package = enrich(clean, clean["order_placed_at"].iloc[350])
    full, _ = build_feature_table(package)
    cut = package.orders["order_placed_at"].iloc[300]
    past = package.orders[package.orders["order_placed_at"] <= cut]
    package.orders = past
    package.rider_pings = package.rider_pings[package.rider_pings["ping_ts"] < cut]
    package.support_tickets = package.support_tickets[package.support_tickets["created_at"] < cut]
    truncated, _ = build_feature_table(package)
    columns = ["kitchen_load_30m", "zone_density_60m", "rider_speed_roll", "refund_count_30d"]
    np.testing.assert_allclose(
        full.iloc[: len(past)][columns].astype(float), truncated[columns].astype(float)
    )


def test_time_split_has_no_date_overlap(features):
    days = features["order_placed_at"].dt.date
    spans = {
        s: (days[features["split"] == s].min(), days[features["split"] == s].max())
        for s in ("train", "val", "test")
    }
    assert spans["train"][1] < spans["val"][0] <= spans["val"][1] < spans["test"][0]


def test_pipeline_unknown_category_maps_to_zero(features):
    pipeline = FeaturePipeline().fit(features[features["split"] == "train"])
    row = features.head(1).copy()
    row["restaurant_id"] = "RST-NEW"
    encoded = pipeline.transform(row)
    assert encoded.categorical[0, 0] == 0
    assert np.isfinite(encoded.dense).all()


def test_ping_chunks(settings):
    chunks = list(iter_ping_chunks(settings.processed_dir / "rider_pings.parquet", 1000))
    assert len(chunks) > 1
    assert max(c["speed_kmph"].max() for c in chunks) <= 80


def test_column_constant_in_training_is_zeroed(features):
    train = features[features["split"] == "train"].copy()
    train["is_match_window"] = 0
    pipeline = FeaturePipeline().fit(train)
    row = features.head(1).copy()
    row["is_match_window"] = 1
    assert pipeline.transform(row).dense[0, DENSE.index("is_match_window")] == 0
