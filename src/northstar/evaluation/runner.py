"""Automated evaluation runner."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from northstar.evaluation.metrics import EvalMetricScores, Evaluator
from northstar.rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class EvalRunner:
    """Executes automated evaluation on a golden QA dataset."""

    def __init__(self, dataset_path: Path | str | None = None) -> None:
        if dataset_path is None:
            dataset_path = Path(__file__).parents[3] / "tests" / "eval" / "golden_qa.jsonl"
        self._dataset_path = Path(dataset_path)
        self._pipeline = RAGPipeline()
        self._evaluator = Evaluator()

    def run(self, top_k: int = 5) -> dict:
        """Run evaluation over all samples in the dataset."""
        if not self._dataset_path.exists():
            raise FileNotFoundError(f"Golden dataset not found at: {self._dataset_path}")

        samples = []
        with open(self._dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

        results: list[EvalMetricScores] = []

        for sample in samples:
            sid = sample.get("id", "sample")
            query = sample["query"]
            ground_truth = sample["ground_truth"]

            # Run RAG answer
            response = self._pipeline.answer(query=query, top_k=top_k)

            # Extract retrieved chunk contents
            # HybridRetriever retrieval for evaluation context
            retrieved = self._pipeline._retriever.retrieve(query=query, top_k=top_k)
            context_texts = [r.chunk.content for r in retrieved]

            # Convert citations
            citations_data = [
                {"ref": c.ref, "source": c.source, "snippet": c.snippet}
                for c in response.citations
            ]

            faithfulness = self._evaluator.compute_faithfulness(response.answer, context_texts)
            relevancy = self._evaluator.compute_answer_relevancy(query, response.answer)
            precision = self._evaluator.compute_context_precision(query, context_texts)
            recall = self._evaluator.compute_context_recall(ground_truth, context_texts)
            cit_acc = self._evaluator.compute_citation_accuracy(citations_data, context_texts)

            results.append(
                EvalMetricScores(
                    sample_id=sid,
                    faithfulness=faithfulness,
                    answer_relevancy=relevancy,
                    context_precision=precision,
                    context_recall=recall,
                    citation_accuracy=cit_acc,
                    latency_ms=response.latency_ms,
                )
            )

        # Aggregate averages
        n = len(results) or 1
        summary = {
            "total_samples": len(results),
            "avg_faithfulness": round(sum(r.faithfulness for r in results) / n, 4),
            "avg_answer_relevancy": round(sum(r.answer_relevancy for r in results) / n, 4),
            "avg_context_precision": round(sum(r.context_precision for r in results) / n, 4),
            "avg_context_recall": round(sum(r.context_recall for r in results) / n, 4),
            "avg_citation_accuracy": round(sum(r.citation_accuracy for r in results) / n, 4),
            "avg_latency_ms": round(sum(r.latency_ms for r in results) / n, 1),
            "details": [
                {
                    "id": r.sample_id,
                    "faithfulness": r.faithfulness,
                    "relevancy": r.answer_relevancy,
                    "precision": r.context_precision,
                    "recall": r.context_recall,
                    "citation_acc": r.citation_accuracy,
                    "latency_ms": r.latency_ms,
                }
                for r in results
            ],
        }
        return summary
