"""Evaluation harness for RAG retrieval quality."""

import json
import logging
from pathlib import Path
from typing import Any

from ..core.models import RetrievalResult

logger = logging.getLogger(__name__)


class EvalHarness:
    """Offline evaluation harness for retrieval and answer quality."""

    def __init__(self, retriever: Any = None) -> None:
        self.retriever = retriever
        self.results: list[dict[str, Any]] = []

    def precision_at_k(self, retrieved: list[str], relevant: set[str], k: int) -> float:
        if k <= 0:
            return 0.0
        top = retrieved[:k]
        if not top:
            return 0.0
        hits = len(set(top) & relevant)
        return hits / k

    def recall_at_k(self, retrieved: list[str], relevant: set[str], k: int) -> float:
        if not relevant:
            return 0.0
        top = set(retrieved[:k])
        hits = len(top & relevant)
        return hits / len(relevant)

    def mrr(self, retrieved: list[str], relevant: set[str]) -> float:
        for i, r in enumerate(retrieved, start=1):
            if r in relevant:
                return 1.0 / i
        return 0.0

    def evaluate_retrieval(self, query: str, relevant_ids: set[str], k: int = 5) -> dict[str, float]:
        if self.retriever is None:
            raise ValueError("No retriever configured")
        docs = self.retriever.retrieve(query) if hasattr(self.retriever, "retrieve") else []
        retrieved_ids = [
            (d.chunk_id or "") if isinstance(d, RetrievalResult) else str(d)
            for d in docs
        ]
        return {
            "precision_at_k": self.precision_at_k(retrieved_ids, relevant_ids, k),
            "recall_at_k": self.recall_at_k(retrieved_ids, relevant_ids, k),
            "mrr": self.mrr(retrieved_ids, relevant_ids),
        }

    def load_dataset(self, path: Path) -> list[dict[str, Any]]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("cases", [])
        return list(data)

    def run(self, dataset: list[dict[str, Any]], k: int = 5) -> dict[str, float | int]:
        self.results = []
        precisions, recalls, mrrs = [], [], []
        for case in dataset:
            query = case["query"]
            relevant = set(case.get("relevant", []))
            metrics = self.evaluate_retrieval(query, relevant, k)
            self.results.append({"query": query, **metrics})
            precisions.append(metrics["precision_at_k"])
            recalls.append(metrics["recall_at_k"])
            mrrs.append(metrics["mrr"])
        n = len(dataset) or 1
        return {
            "mean_precision_at_k": sum(precisions) / n,
            "mean_recall_at_k": sum(recalls) / n,
            "mean_mrr": sum(mrrs) / n,
            "num_cases": len(dataset),
        }

    def save_results(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2)
