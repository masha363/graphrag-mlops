import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from tqdm import tqdm

from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.dataset import load_processed
from graphrag_mlops.knowledge_graph import load_graph
from graphrag_mlops.metrics import (
    count_tokens,
    retrieval_metrics,
)
from graphrag_mlops.retrieval.bm25 import BM25Retriever
from graphrag_mlops.retrieval.vector import VectorRetriever
from graphrag_mlops.retrieval.graph import GraphRetriever
from graphrag_mlops.retrieval.hybrid import (
    reciprocal_rank_fusion,
)

CONFIGS = {
    "lexical_semantic": (1, 1, 0),
    "lexical_strong": (2, 1, 0),
    "semantic_strong": (1, 2, 0),
    "graph_light": (1, 1, 0.25),
    "graph_medium": (1, 1, 0.5),
    "graph_equal": (1, 1, 1),
    "graph_strong": (1, 1, 2),
    "lexical_graph": (1, 0, 0.5),
    "semantic_graph": (0, 1, 0.5),
}

K_VALUES = (1, 3, 5, 10, 20)


def main():
    documents = load_processed("documents")
    questions = load_processed("validation")
    chunks = create_chunks(documents)

    retrievers = {
        "bm25": BM25Retriever(chunks),
        "vector": VectorRetriever(chunks),
        "graph": GraphRetriever(chunks, load_graph()),
    }

    rows = []

    for question in tqdm(
        questions,
        desc="Tuning hybrid retrieval",
    ):
        rankings = {}
        timings = {}

        for method, retriever in retrievers.items():
            started = perf_counter()

            rankings[method] = retriever.search(
                question["query"],
                k=50,
            )

            timings[method] = (
                perf_counter() - started
            ) * 1000

        for name, values in CONFIGS.items():
            weights = dict(zip(
                ["bm25", "vector", "graph"],
                values,
            ))

            started = perf_counter()

            results = reciprocal_rank_fusion(
                rankings,
                weights,
            )

            fusion_ms = (
                perf_counter() - started
            ) * 1000

            latency = fusion_ms + sum(
                timings[m]
                for m, w in weights.items()
                if w > 0
            )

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
                    "method": name,
                    "query_id": question["query_id"],
                    "question_type": question["question_type"],
                    "k": k,
                    "context_tokens": count_tokens(context),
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

    columns = [
        "recall", "hit", "mrr", "all_evidence",
        "context_tokens", "latency_ms",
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

    output = Path("reports/results")
    output.mkdir(parents=True, exist_ok=True)

    frame.to_csv(
        output / "hybrid_tuning_details.csv",
        index=False,
    )

    summary.to_csv(
        output / "hybrid_tuning_summary.csv",
        index=False,
    )

    by_type.to_csv(
        output / "hybrid_tuning_by_type.csv",
        index=False,
    )

    top5 = summary[summary["k"] == 5].sort_values(
        ["recall", "all_evidence", "context_tokens"],
        ascending=[False, False, True],
    )

    print("\nHYBRID TUNING RESULTS (k=5)")
    print(top5.round(4).to_string(index=False))

    graph_methods = [
        name for name, values in CONFIGS.items()
        if values[2] > 0
    ]

    no_graph_methods = [
        name for name, values in CONFIGS.items()
        if values[2] == 0
    ]

    best_graph = top5[
        top5["method"].isin(graph_methods)
    ].iloc[0]

    best_no_graph = top5[
        top5["method"].isin(no_graph_methods)
    ].iloc[0]

    selected = {}

    for label, row in [
        ("best_graph_hybrid", best_graph),
        ("best_no_graph_hybrid", best_no_graph),
    ]:
        name = row["method"]

        selected[label] = {
            "name": name,
            "weights": dict(zip(
                ["bm25", "vector", "graph"],
                CONFIGS[name],
            )),
            "recall_at_5": float(row["recall"]),
        }

    Path("configs").mkdir(exist_ok=True)

    with open("configs/best_hybrid.json", "w") as f:
        json.dump(selected, f, indent=2)

    print("\nSELECTED CONFIGURATIONS")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
