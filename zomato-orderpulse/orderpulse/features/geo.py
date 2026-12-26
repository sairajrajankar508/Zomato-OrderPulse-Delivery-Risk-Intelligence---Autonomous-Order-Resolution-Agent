"""Distance and vector maths, implemented with NumPy."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

EARTH_RADIUS_KM = 6371.0
FloatArray = NDArray[np.float64]


def haversine_km(lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike) -> FloatArray:
    """Great-circle distance between coordinate arrays, in kilometres."""
    p1, l1, p2, l2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    result: FloatArray = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    return result


def l2_normalise(vectors: ArrayLike) -> FloatArray:
    """Scale each row to unit L2 length; zero rows stay zero."""
    v = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    norm = np.sqrt((v**2).sum(axis=1, keepdims=True))
    result: FloatArray = v / np.where(norm == 0, 1.0, norm)
    return result


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Pairwise cosine similarity: a dot product once both sides are unit length."""
    result: FloatArray = l2_normalise(a) @ l2_normalise(b).T
    return result
