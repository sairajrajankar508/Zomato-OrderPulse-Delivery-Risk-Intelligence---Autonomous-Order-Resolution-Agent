import shutil

import numpy as np
import pandas as pd
import pytest

from orderpulse.agent.ledger import Ledger
from orderpulse.config import ROOT, Settings
from orderpulse.data.build import build_data
from orderpulse.models.experiments import train_all
from orderpulse.rag.build import build_index
from orderpulse.runtime import build_runtime


def make_raw(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """A small stand-in for the Kaggle file, with the same quirks."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-02-10", "2022-04-05")
    lat = rng.choice([12.91, 12.95, 19.07, 19.12], n) + rng.integers(0, 5, n) * 0.01
    lon = np.where(lat < 15, 77.6, 72.85) + rng.integers(0, 5, n) * 0.01
    minutes = rng.integers(8 * 60, 23 * 60 + 55, n)
    clock = [f"{m // 60:02d}:{m % 60:02d}:00" for m in minutes]
    picked = [f"{(m + 10) % 1440 // 60:02d}:{(m + 10) % 60:02d}:00" for m in minutes]
    raw = pd.DataFrame(
        {
            "ID": [f"0x{i:x} " for i in range(n)],
            "Delivery_person_ID": [
                f"{'BANG' if la < 15 else 'MUM'}RES{i % 9:02d}DEL{i % 3:02d} "
                for i, la in enumerate(lat)
            ],
            "Delivery_person_Age": rng.integers(20, 40, n).astype(str),
            "Delivery_person_Ratings": rng.uniform(3.5, 5, n).round(1).astype(str),
            "Restaurant_latitude": lat.astype(str),
            "Restaurant_longitude": lon.astype(str),
            "Delivery_location_latitude": (lat + rng.uniform(0.02, 0.12, n)).astype(str),
            "Delivery_location_longitude": (lon + rng.uniform(0.02, 0.12, n)).astype(str),
            "Order_Date": rng.choice(dates, n),
            "Time_Orderd": clock,
            "Time_Order_picked": picked,
            "Weatherconditions": "conditions "
            + pd.Series(rng.choice(["Sunny", "Stormy", "Fog"], n)),
            "Road_traffic_density": rng.choice(["Low ", "Medium ", "High ", "Jam "], n),
            "Vehicle_condition": rng.integers(0, 3, n).astype(str),
            "Type_of_order": "Meal ",
            "Type_of_vehicle": rng.choice(["motorcycle ", "scooter "], n),
            "multiple_deliveries": rng.integers(0, 3, n).astype(str),
            "Festival": rng.choice(["No ", "Yes "], n, p=[0.9, 0.1]),
            "City": rng.choice(["Metropolitian ", "Urban ", "Semi-Urban "], n),
            "Time_taken(min)": [f"(min) {v}" for v in rng.integers(15, 75, n)],
        }
    )
    raw["Order_Date"] = pd.to_datetime(raw["Order_Date"]).dt.strftime("%d-%m-%Y")
    raw.loc[0, "Delivery_person_Age"] = "NaN "
    raw.loc[1, ["Restaurant_latitude", "Restaurant_longitude"]] = ["0.0", "0.0"]
    raw.loc[2, ["Time_Orderd", "Time_Order_picked"]] = ["23:55:00", "00:05:00"]
    raw.loc[3, "Restaurant_latitude"] = "-" + raw.loc[3, "Restaurant_latitude"]
    return raw.astype("string")


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("op")
    config = Settings(root=root, embedder="hashing", llm_provider="offline", api_key=None)
    config.raw_dir.mkdir(parents=True)
    config.reports_dir.mkdir()
    make_raw().to_csv(config.raw_dir / "orders_base.csv", index=False)
    shutil.copytree(ROOT / "data" / "policies", config.policy_dir)
    shutil.copytree(ROOT / "eval_sets", config.eval_dir)
    build_data(config)
    train_all(config, quick=True)
    build_index(config)
    return config


@pytest.fixture(scope="session")
def features(settings: Settings) -> pd.DataFrame:
    table = pd.read_parquet(settings.processed_dir / "features.parquet")
    table["order_id"] = table["order_id"].astype(str)
    return table


@pytest.fixture(scope="session")
def runtime(settings: Settings):
    return build_runtime(settings, ledger=Ledger(":memory:"))
