"""Typed readers and chunked generators."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def load_orders_base(path: Path) -> pd.DataFrame:
    """Read the raw Kaggle file with every column as a string.

    Args:
        path: Location of ``orders_base.csv``.

    Returns:
        The untouched raw table.

    Raises:
        FileNotFoundError: If the file is missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m orderpulse download`")
    return pd.read_csv(path, dtype="string", keep_default_na=False)


def load_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a processed Parquet table."""
    return pd.read_parquet(path, columns=columns)


def iter_ping_chunks(path: Path, chunk_size: int = 200_000) -> Iterator[pd.DataFrame]:
    """Yield rider pings in chunks so the full table never has to sit in memory."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_size):
        yield batch.to_pandas()
