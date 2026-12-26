"""Sentence embedders. All return L2-normalised 384-dimensional vectors."""

import zlib
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from orderpulse.features.geo import l2_normalise

DIM = 384
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FloatMatrix = NDArray[np.float32]


class Embedder(Protocol):
    """Turns texts into unit vectors."""

    name: str

    def encode(self, texts: list[str]) -> FloatMatrix:
        """Return one row per text."""
        ...


class HashingEmbedder:
    """Character-trigram hashing. Offline and fast; lexical only, used by tests."""

    name = "hashing"

    def encode(self, texts: list[str]) -> FloatMatrix:
        """Return one row per text."""
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            if not text:
                continue
            padded = f"  {text.lower()}  "
            for i in range(len(padded) - 2):
                out[row, zlib.crc32(padded[i : i + 3].encode()) % DIM] += 1
        return l2_normalise(out).astype(np.float32)


class MiniLMEmbedder:
    """Multilingual MiniLM via sentence-transformers, loaded on first use."""

    name = "minilm"

    def __init__(self) -> None:
        """Defer model loading."""
        self._model: Any = None

    def encode(self, texts: list[str]) -> FloatMatrix:
        """Return one row per text."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(MODEL_NAME, device="cpu")
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        result: FloatMatrix = np.asarray(vectors, dtype=np.float32)
        return result


@lru_cache(maxsize=2)
def get_embedder(kind: str) -> Embedder:
    """Return the shared embedder of the given kind (``minilm`` or ``hashing``)."""
    return MiniLMEmbedder() if kind == "minilm" else HashingEmbedder()


class CachedEncoder:
    """Memoises single-text encodings (kitchen notes and policy queries repeat heavily).

    It is itself an ``Embedder``, so the predictor, retriever and agent can share one cache.
    """

    def __init__(self, embedder: Embedder) -> None:
        """Wrap ``embedder``."""
        self.embedder, self.name = embedder, embedder.name
        self._cache: dict[str, NDArray[np.float32]] = {"": np.zeros(DIM, dtype=np.float32)}

    def encode(self, texts: list[str]) -> FloatMatrix:
        """Return one row per text, encoding only unseen strings. Empty text is a zero vector."""
        cache = self._cache  # a reset in another thread must not drop keys mid-call
        missing = sorted({t for t in texts if t not in cache})
        if missing:
            cache.update(zip(missing, self.embedder.encode(missing), strict=True))
        result = np.stack([cache[t] for t in texts])
        if len(cache) > 5000:
            self._cache = {"": cache[""]}
        return result
