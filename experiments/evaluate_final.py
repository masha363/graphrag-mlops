import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

from graphrag_mlops.dataset import load_processed
from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.metrics import (
    count_tokens,
    retrieval_metrics,
)
from graphrag_mlops.compression import compress_text
from graphrag_mlops.knowledge_graph import load_graph
from graphrag_mlops.retrieval.bm25 import BM25Retriever
from graphrag_mlops.retrieval.vector import VectorRetriever
from graphrag_mlops.retrieval.graph import GraphRetriever
from graphrag_mlops.retrieval.hybrid import (
    reciprocal_rank_fusion,
)
from graphrag_mlops.null_detection import NullDetector

from evaluate_compression import fact_coverage


K_VALUES = (1, 3, 5, 10, 20)


def compress_results(query, results, budget):
    return [
        {
            **result,
            "text": compress_text(
                query, result["text"], budget
            ),
        }
        for result in results
    ]


def main():
    documents = load_processed("documents")
    questions = load_processed("test")
    chunks = create_chunks(documents)

    url_to_id = {
        doc["url"]: doc["doc_id"]
        for doc in documents
    }

    hybrid_config = json.loads(
        Path("configs/best_hybrid.json").read_text()
    )

    null_config = json.loads(
        Path("configs/null_detection.json").read_text()
    )

    detector = NullDetector(
        null_config["selected_threshold"]
    )

    budget = null_config["compression_budget"]

    retrievers = {
        "bm25": BM25Retriever(chunks),
        "vector": VectorRetriever(chunks),
        "graph": GraphRetriever(chunks, load_graph()),
    }

    rows = []
    null_rows = []

    for question in tqdm(
        questions,
        desc="Final test evaluation",
    ):
        query = question["query"]
        rankings = {}
        timings = {}

        for name, retriever in retrievers.items():
            started = perf_counter()
            rankings[name] = retriever.search(query, k=50)
            timings[name] = (
                perf_counter() - started
            ) * 1000

        methods = {
            name: (results, timings[name])
            for name, results in rankings.items()
        }

        configs = {
            "hybrid_rag": hybrid_config[
                "best_no_graph_hybrid"
            ]["weights"],
            "hybrid_graph": hybrid_config[
                "best_graph_hybrid"
            ]["weights"],
        }

        for name, weights in configs.items():
            started = perf_counter()

            results = reciprocal_rank_fusion(
                rankings, weights
            )

            latency = (
                perf_counter() - started
            ) * 1000

            latency += sum(
                timings[m]
                for m, w in weights.items()
                if w > 0
            )

            methods[name] = (results, latency)

        graph_results, graph_latency = methods[
            "hybrid_graph"
        ]

        for compression_budget in (64, 96, 128, 192):
            started = perf_counter()

            compressed = compress_results(
                query,
                graph_results[:20],
                compression_budget,
            )

            compression_ms = (
                perf_counter() - started
            ) * 1000

            methods[
                f"hybrid_graph_c{compression_budget}"
            ] = (
                compressed,
                graph_latency + compression_ms,
            )

        started = perf_counter()

        predicted_null = detector.is_null(
            rankings["vector"]
        )

        detection_ms = (
            perf_counter() - started
        ) * 1000

        expected_null = (
            question["question_type"] == "null_query"
        )

        null_rows.append({
            "query_id": question["query_id"],
            "expected_null": expected_null,
            "predicted_null": predicted_null,
            "top_score": (
                rankings["vector"][0]["score"]
                if rankings["vector"] else None
            ),
        })

        compressed, compressed_latency = methods[
            f"hybrid_graph_c{budget}"
        ]

        methods["optimized_graphrag"] = (
            [] if predicted_null else compressed,
            (
                timings["vector"] + detection_ms
                if predicted_null
                else compressed_latency + detection_ms
            ),
        )

        for method, (results, latency) in methods.items():
            for k in K_VALUES:
                selected = results[:k]

                metrics = retrieval_metrics(
                    [r["doc_id"] for r in selected],
                    question["gold_doc_ids"],
                    k=k,
                )

                context = "\n\n".join(
                    r["title"] + "\n" + r["text"]
                    for r in selected
                )

                rows.append({
                    "method": method,
                    "query_id": question["query_id"],
                    "question_type": question["question_type"],
                    "k": k,
                    "context_tokens": count_tokens(context),
                    "fact_coverage": fact_coverage(
                        question, selected, url_to_id
                    ),
                    "latency_ms": latency,
                    "retrieved_ids": [
                        r["doc_id"] for r in selected
                    ],
                    **(metrics or {
                        "recall": None,
                        "hit": None,
                        "mrr": None,
                        "all_evidence": None,
                    }),
                })

    frame = pd.DataFrame(rows)
    null_frame = pd.DataFrame(null_rows)

    columns = [
        "recall",
        "hit",
        "mrr",
        "all_evidence",
        "fact_coverage",
        "context_tokens",
        "latency_ms",
    ]

    summary = (
        frame.groupby(["method", "k"])[columns]
        .mean()
        .reset_index()
    )

    by_type = (
        frame.groupby(
            ["method", "question_type", "k"]
        )[columns]
        .mean()
        .reset_index()
    )

    expected = null_frame["expected_null"]
    predicted = null_frame["predicted_null"]

    tn, fp, fn, tp = confusion_matrix(
        expected,
        predicted,
        labels=[False, True],
    ).ravel()

    null_stats = {
        "threshold": detector.threshold,
        "precision": precision_score(
            expected, predicted, zero_division=0
        ),
        "recall": recall_score(
            expected, predicted, zero_division=0
        ),
        "f1": f1_score(
            expected, predicted, zero_division=0
        ),
        "accuracy": accuracy_score(
            expected, predicted
        ),
        "false_rejection_rate": float(
            fp / max(fp + tn, 1)
        ),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

    output = Path("reports/results")
    output.mkdir(parents=True, exist_ok=True)

    frame.to_csv(
        output / "final_test_details.csv",
        index=False,
    )

    summary.to_csv(
        output / "final_test_summary.csv",
        index=False,
    )

    by_type.to_csv(
        output / "final_test_by_type.csv",
        index=False,
    )

    null_frame.to_csv(
        output / "final_null_predictions.csv",
        index=False,
    )

    (output / "final_null_metrics.json").write_text(
        json.dumps(null_stats, indent=2)
    )

    print("\nFINAL TEST RESULTS (k=5)")
    print(
        summary[summary["k"] == 5]
        .sort_values("recall", ascending=False)
        .round(4)
        .to_string(index=False)
    )

    print("\nNULL DETECTION TEST RESULTS")
    print(json.dumps(null_stats, indent=2))

    print("\nAll results saved to reports/results/")


if __name__ == "__main__":
    main()
