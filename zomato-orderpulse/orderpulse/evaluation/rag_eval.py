"""Recall@3 and MRR for several values of alpha."""

import json
import time

import numpy as np

from orderpulse.config import Settings
from orderpulse.rag.embedder import get_embedder
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever

ALPHAS = (0.0, 0.5, 0.6, 0.7, 0.8, 1.0)


def evaluate_rag(settings: Settings) -> dict[str, object]:
    """Score every alpha on ``rag_queries.jsonl`` and time the searches."""
    lines = (settings.eval_dir / "rag_queries.jsonl").read_text("utf-8").splitlines()
    cases = [json.loads(line) for line in lines]
    embedder = get_embedder(settings.embedder)
    index = PolicyIndex.load(settings.index_dir, embedder.name)
    table, latencies = [], []
    for alpha in ALPHAS:
        retriever = HybridRetriever(index, embedder, alpha)
        ranks = []
        for case in cases:
            start = time.perf_counter()
            ids = [c.clause_id for c in retriever.search_sync(case["query"], k=10)]
            latencies.append((time.perf_counter() - start) * 1000)
            ranks.append(ids.index(case["clause_id"]) + 1 if case["clause_id"] in ids else 0)
        table.append(
            {
                "alpha": alpha,
                "recall_at_3": float(np.mean([0 < r <= 3 for r in ranks])),
                "mrr": float(np.mean([1 / r if r else 0 for r in ranks])),
            }
        )
    best = max(table, key=lambda r: (r["recall_at_3"], r["mrr"]))
    result: dict[str, object] = {
        "queries": len(cases),
        "embedder": embedder.name,
        "table": table,
        "best_alpha": best["alpha"],
        "latency_p95_ms": float(np.percentile(latencies, 95)),
    }
    (settings.reports_dir / "rag_metrics.json").write_text(json.dumps(result, indent=2), "utf-8")
    return result
