"""Downloads the public Kaggle dataset."""

import io
import zipfile

import httpx

from orderpulse.config import get_settings

URL = "https://www.kaggle.com/api/v1/datasets/download/gauravmalik26/food-delivery-dataset"


def download() -> None:
    """Save the dataset's ``train.csv`` as ``data/raw/orders_base.csv``."""
    target = get_settings().raw_dir / "orders_base.csv"
    if target.exists():
        return
    response = httpx.get(URL, follow_redirects=True, timeout=120)
    response.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        target.write_bytes(archive.read("train.csv"))
