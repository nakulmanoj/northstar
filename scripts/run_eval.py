"""CLI runner for automated RAG evaluation."""

import sys
from pathlib import Path

# Add src to pythonpath
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from northstar.evaluation.runner import EvalRunner
from northstar.ingestion.pipeline import IngestPipeline


def main():
    print("=" * 60)
    print("NorthStar RAG Evaluation Suite")
    print("=" * 60)

    # 1. Ingest sample documents first to ensure KB is populated
    samples_dir = Path(__file__).parents[1] / "samples"
    if samples_dir.exists():
        print("\n[1/2] Ingesting sample knowledge base...")
        pipeline = IngestPipeline()
        pipeline.ingest_directory(samples_dir)

    # 2. Run evaluation
    print("\n[2/2] Running automated evaluation against golden QA dataset...")
    runner = EvalRunner()
    summary = runner.run()

    print("\n" + "=" * 60)
    print("Evaluation Results Summary")
    print("=" * 60)
    print(f"Total Test Cases:       {summary['total_samples']}")
    print(f"Avg Faithfulness:       {summary['avg_faithfulness']:.2%}  (Target: >= 85%)")
    print(f"Avg Answer Relevancy:   {summary['avg_answer_relevancy']:.2%}  (Target: >= 80%)")
    print(f"Avg Context Precision:  {summary['avg_context_precision']:.2%}  (Target: >= 75%)")
    print(f"Avg Context Recall:     {summary['avg_context_recall']:.2%}  (Target: >= 70%)")
    print(f"Avg Citation Accuracy:  {summary['avg_citation_accuracy']:.2%}  (Target: >= 90%)")
    print(f"Avg Latency:            {summary['avg_latency_ms']:.1f} ms  (Target: <= 3000ms)")
    print("=" * 60)

    # Output detailed per-sample breakdown
    print("\nPer-Sample Scores:")
    for d in summary["details"]:
        print(
            f" - {d['id']}: Faithfulness={d['faithfulness']:.2f}, "
            f"Relevancy={d['relevancy']:.2f}, Precision={d['precision']:.2f}, "
            f"Recall={d['recall']:.2f}, Latency={d['latency_ms']}ms"
        )


if __name__ == "__main__":
    main()
