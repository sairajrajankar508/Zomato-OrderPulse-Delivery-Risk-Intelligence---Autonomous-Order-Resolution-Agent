"""Builds the serving objects once, from the artifacts on disk."""

from dataclasses import dataclass

import pandas as pd

from orderpulse.agent.graph import ResolutionAgent
from orderpulse.agent.guardrails import RefundCeilingGuard
from orderpulse.agent.ledger import Ledger
from orderpulse.agent.llm import build_llm
from orderpulse.agent.timeline import TimelineStore
from orderpulse.agent.tools import Toolbox
from orderpulse.config import Settings
from orderpulse.core.protocols import LLMClient
from orderpulse.data.loaders import iter_ping_chunks, load_table
from orderpulse.models.predictor import FeatureStore, TorchPredictor
from orderpulse.models.registry import ModelRegistry
from orderpulse.rag.embedder import CachedEncoder, get_embedder
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever


@dataclass
class Runtime:
    """Long-lived service objects."""

    predictor: TorchPredictor
    retriever: HybridRetriever
    agent: ResolutionAgent
    ledger: Ledger


def last_pings(settings: Settings) -> pd.DataFrame:
    """Latest ping per order, computed chunk by chunk."""
    parts = [
        chunk.groupby("order_id", observed=True).tail(1)
        for chunk in iter_ping_chunks(settings.processed_dir / "rider_pings.parquet")
    ]
    table = pd.concat(parts, ignore_index=True)
    table["order_id"] = table["order_id"].astype(str)
    return table.groupby("order_id").tail(1)


def build_runtime(
    settings: Settings, llm: LLMClient | None = None, ledger: Ledger | None = None
) -> Runtime:
    """Load the model, index and tables and assemble the agent."""
    features = load_table(settings.processed_dir / "features.parquet")
    features["order_id"] = features["order_id"].astype(str)
    embedder = CachedEncoder(get_embedder(settings.embedder))
    store = FeatureStore(features)
    bundle = ModelRegistry(settings.models_dir).load()
    trained_with = bundle.config.get("embedder", settings.embedder)
    encoder = (
        embedder if trained_with == embedder.name else CachedEncoder(get_embedder(trained_with))
    )
    predictor = TorchPredictor(bundle, store, encoder)
    index = PolicyIndex.load(settings.index_dir, embedder.name)
    retriever = HybridRetriever(index, embedder, settings.retrieval_alpha)
    ledger = ledger or Ledger(settings.audit_db)
    timelines = TimelineStore(
        features, load_table(settings.processed_dir / "prep_logs.parquet"), last_pings(settings)
    )
    toolbox = Toolbox(predictor, store.features_from_history, retriever, timelines, ledger)
    agent = ResolutionAgent(
        toolbox,
        llm or build_llm(settings),
        RefundCeilingGuard(retriever.clauses),
        ledger,
        embedder,
        settings.llm_timeout_s,
        settings.max_agent_steps,
    )
    # Warm up so the first request does not pay model-loading cost.
    order = store.features_from_history(str(features["order_id"].iloc[-1]))
    if order is not None:
        predictor.predict_sync(order)
    retriever.search_sync("warm up")
    return Runtime(predictor, retriever, agent, ledger)
