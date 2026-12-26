"""Calendar features derived from the order timestamp."""

import numpy as np
import pandas as pd

# IPL 2022 season; the only season inside the dataset's date range.
IPL_WINDOWS: tuple[tuple[str, str], ...] = (("2022-03-26", "2022-05-29"),)


def temporal_features(placed: pd.Series) -> pd.DataFrame:
    """Build hour, weekday, meal-slot and match-window flags.

    Args:
        placed: Order timestamps in local (IST) time.

    Returns:
        One row of features per timestamp.
    """
    hour = placed.dt.hour + placed.dt.minute / 60
    dow = placed.dt.day_of_week
    day = placed.dt.tz_localize(None).dt.normalize()
    season = np.zeros(len(placed), dtype=bool)
    for start, end in IPL_WINDOWS:
        season |= day.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()
    return pd.DataFrame(
        {
            "hour": hour.astype("float32"),
            "hour_sin": np.sin(2 * np.pi * hour / 24).astype("float32"),
            "hour_cos": np.cos(2 * np.pi * hour / 24).astype("float32"),
            "dow_sin": np.sin(2 * np.pi * dow / 7).astype("float32"),
            "dow_cos": np.cos(2 * np.pi * dow / 7).astype("float32"),
            "is_weekend": (dow >= 5).astype("int8"),
            "is_breakfast": hour.between(7, 10.99).astype("int8"),
            "is_lunch": hour.between(11, 14.99).astype("int8"),
            "is_snack": hour.between(15, 18.99).astype("int8"),
            "is_dinner": hour.between(19, 23.99).astype("int8"),
            "is_match_window": (season & hour.between(19.5, 23.5).to_numpy()).astype("int8"),
        },
        index=placed.index,
    )
