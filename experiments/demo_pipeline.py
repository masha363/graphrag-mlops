import json
from pathlib import Path

from graphrag_mlops.dataset import load_processed
from graphrag_mlops.pipeline import GraphRAGPipeline
from graphrag_mlops.metrics import retrieval_metrics


def main():
    pipeline = GraphRAGPipeline()
    questions = load_processed("validation")

    examples = []

    for question_type in (
        "inference_query",
        "comparison_query",
        "temporal_query",
        "null_query",
    ):
        question = next(
            q for q in questions
            if q["question_type"] == question_type
        )

        print("\n" + "=" * 70)
        print("TYPE:", question_type)
        print("QUESTION:", question["query"])
        print("EXPECTED:", question["answer"])

        for method in (
            "vector",
            "optimized_graphrag",
        ):
            result = pipeline.answer(
                question["query"],
                method=method,
                k=5,
            )

            retrieved_ids = [
                r["doc_id"]
                for r in result["results"]
            ]

            metrics = retrieval_metrics(
                retrieved_ids,
                question["gold_doc_ids"],
                k=5,
            )

            print("\nMETHOD:", method)
            print("ANSWER:", result["answer"])
            print("REJECTED:", result["rejected"])
            print("CONFIDENCE:", result["confidence"])
            print("RETRIEVAL:", metrics)
            print("CONTEXT TOKENS:", result["context_tokens"])
            print("API PROMPT TOKENS:", result["prompt_tokens"])
            print("API TOTAL TOKENS:", result["total_tokens"])
            print("TOTAL MS:", round(result["total_ms"], 2))

            examples.append({
                "question_type": question_type,
                "expected_answer": question["answer"],
                "gold_doc_ids": question["gold_doc_ids"],
                "metrics": metrics,
                **result,
            })

    output = Path("reports/results/demo_results.json")

    output.write_text(
        json.dumps(
            examples,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
