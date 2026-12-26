"""FAISS (cosine) plus BM25 index over the policy clauses."""

import pickle
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from orderpulse.rag.chunker import Clause
from orderpulse.rag.embedder import Embedder


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; thousands separators are removed."""
    return re.findall(r"\w+", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))


class PolicyIndex:
    """Inner-product search on unit vectors (= cosine) and keyword search."""

    def __init__(self, clauses: list[Clause], vectors: NDArray[np.float32]) -> None:
        """Build both indexes from clauses and their L2-normalised embeddings."""
        self.clauses = clauses
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.faiss = faiss.IndexFlatIP(self.vectors.shape[1])
        self.faiss.add(self.vectors)
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in clauses])

    @classmethod
    def build(cls, clauses: list[Clause], embedder: Embedder) -> "PolicyIndex":
        """Embed ``clauses`` and index them."""
        return cls(clauses, embedder.encode([f"{c.title}. {c.text}" for c in clauses]))

    def cosine(self, query: NDArray[np.float32]) -> NDArray[np.float64]:
        """Cosine similarity of ``query`` with every clause, in clause order."""
        scores, ids = self.faiss.search(query.reshape(1, -1), len(self.clauses))
        out = np.zeros(len(self.clauses))
        out[ids[0]] = scores[0]
        return out

    def keyword(self, query: str) -> NDArray[np.float64]:
        """BM25 scores, min-max normalised to [0, 1]."""
        raw = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        span = raw.max() - raw.min()
        result: NDArray[np.float64] = (raw - raw.min()) / span if span > 0 else np.zeros_like(raw)
        return result

    def save(self, folder: Path, embedder_name: str) -> None:
        """Write ``faiss.index``, ``bm25.pkl`` and ``chunks.parquet``."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "faiss.index").write_bytes(faiss.serialize_index(self.faiss).tobytes())
        with (folder / "bm25.pkl").open("wb") as handle:
            pickle.dump(self.bm25, handle)
        table = pd.DataFrame([c.model_dump() for c in self.clauses])
        table["embedding"] = list(self.vectors)
        table["embedder"] = embedder_name
        table.to_parquet(folder / "chunks.parquet")

    @classmethod
    def load(cls, folder: Path, embedder_name: str) -> "PolicyIndex":
        """Load a saved index, checking it was built with the same embedder."""
        table = pd.read_parquet(folder / "chunks.parquet")
        if table["embedder"].iloc[0] != embedder_name:
            raise ValueError("index was built with a different embedder; rebuild it")
        fields = list(Clause.model_fields)
        records = table[fields].astype(object).where(table[fields].notna(), None).to_dict("records")
        vectors = np.stack(list(table["embedding"]))
        return cls([Clause.model_validate(r) for r in records], vectors)
