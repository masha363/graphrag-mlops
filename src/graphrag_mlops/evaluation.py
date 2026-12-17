from time import perf_counter

import pandas as pd
from tqdm import tqdm

from graphrag_mlops.metrics import (
    count_tokens,
    retrieval_metrics,
)

K_VALUES = (1, 3, 5, 10, 20)


def evaluate_retriever(retriever, questions, k_values=K_VALUES):
    rows = []
    max_k = max(k_values)

    for question in tqdm(
        questions,
        desc=f"Evaluating {retriever.name}",
    ):
        started = perf_counter()

        results = retriever.search(
            question["query"],
            k=max_k,
        )

        latency_ms = (perf_counter() - started) * 1000

        for k in k_values:
            selected = results[:k]

            retrieved_ids = [
                result["doc_id"]
                for result in selected
            ]

            context = "\n\n".join(
                result["title"] + "\n" + result["text"]
                for result in selected
            )

            metrics = retrieval_metrics(
                retrieved_ids,
                question["gold_doc_ids"],
                k=k,
            )

            rows.append({
                "method": retriever.name,
                "query_id": question["query_id"],
                "question_type": question["question_type"],
                "k": k,
                "context_tokens": count_tokens(context),
                "latency_ms": latency_ms,
                "top_score": (
                    results[0]["score"] if results else None
                ),
                "retrieved_ids": retrieved_ids,
                **(metrics or {
                    "recall": None,
                    "hit": None,
                    "mrr": None,
                    "all_evidence": None,
                }),
            })

    return pd.DataFrame(rows)


def summarize(results):
    columns = [
        "recall",
        "hit",
        "mrr",
        "all_evidence",
        "context_tokens",
        "latency_ms",
    ]

    return (
        results.groupby(["method", "k"])[columns]
        .mean()
        .reset_index()
    )


def summarize_by_type(results):
    columns = [
        "recall",
        "hit",
        "mrr",
        "all_evidence",
        "context_tokens",
        "latency_ms",
    ]

    return (
        results.groupby(
            ["method", "question_type", "k"]
        )[columns]
        .mean()
        .reset_index()
    )
