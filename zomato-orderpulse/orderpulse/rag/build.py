"""Builds the policy index on disk."""

from orderpulse.config import Settings
from orderpulse.rag.chunker import chunk_corpus
from orderpulse.rag.embedder import get_embedder
from orderpulse.rag.index import PolicyIndex


def build_index(settings: Settings) -> int:
    """Chunk, embed and save the corpus; returns the number of clauses."""
    embedder = get_embedder(settings.embedder)
    index = PolicyIndex.build(chunk_corpus(settings.policy_dir), embedder)
    index.save(settings.index_dir, embedder.name)
    return len(index.clauses)
