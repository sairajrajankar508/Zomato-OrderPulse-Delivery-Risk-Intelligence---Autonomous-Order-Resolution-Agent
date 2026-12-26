"""Population Stability Index drift check."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

PSI_ALERT = 0.2
DRIFT_FEATURES = [
    "kitchen_load_30m",
    "zone_density_60m",
    "distance_km",
    "traffic_level",
    "bad_weather",
    "promised_eta_min",
    "rider_speed_roll",
]


def psi(expected: ArrayLike, actual: ArrayLike, bins: int = 10) -> float:
    """``sum((a - e) * ln(a / e))`` over quantile bins of the reference sample."""
    ref = np.asarray(expected, dtype=float)
    cur = np.asarray(actual, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges = np.concatenate([[-np.inf], (edges[:-1] + edges[1:]) / 2, [np.inf]])
    e = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    a = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def drift_report(table: pd.DataFrame) -> pd.DataFrame:
    """PSI of the test period and of festival orders against the training period."""
    train = table[table["split"] == "train"]
    others = {"test": table[table["split"] == "test"], "festival": table[table["is_festival"]]}
    rows = []
    for feature in DRIFT_FEATURES:
        row: dict[str, object] = {"feature": feature}
        for name, frame in others.items():
            value = psi(train[feature], frame[feature])
            row[f"psi_{name}"] = round(value, 4)
            row[f"alert_{name}"] = value > PSI_ALERT
        rows.append(row)
    return pd.DataFrame(rows)
