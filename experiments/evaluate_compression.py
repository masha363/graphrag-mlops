import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from graphrag_mlops.dataset import load_processed
from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.metrics import (
    count_tokens,
    retrieval_metrics,
)
from graphrag_mlops.compression import (
    compress_text,
    STOP_WORDS,
)
from graphrag_mlops.knowledge_graph import load_graph
from graphrag_mlops.retrieval.bm25 import (
    BM25Retriever,
    tokenize,
)
from graphrag_mlops.retrieval.vector import VectorRetriever
from graphrag_mlops.retrieval.graph import GraphRetriever
from graphrag_mlops.retrieval.hybrid import HybridRetriever


BUDGETS = (64, 96, 128, 192, 256)


def fact_coverage(question, results, url_to_id):
    evidence = question["evidence_list"] or []

    if not evidence:
        return None

    contexts = {
        result["doc_id"]: set(tokenize(
            result["title"] + " " + result["text"]
        )) - STOP_WORDS
        for result in results
    }

    matches = []

    for item in evidence:
        fact = item.get("fact") or ""
        words = set(tokenize(fact)) - STOP_WORDS

        if not words:
            continue

        doc_id = url_to_id.get(item["url"])
        context = contexts.get(doc_id, set())

        overlap = len(words & context) / len(words)

        matches.append(float(overlap >= 0.7))

    return sum(matches) / len(matches) if matches else None


def main():
    documents = load_processed("documents")
    questions = load_processed("validation")
    chunks = create_chunks(documents)

    url_to_id = {
        doc["url"]: doc["doc_id"]
        for doc in documents
    }

    with open("configs/best_hybrid.json") as f:
        configs = json.load(f)

    retrievers = {
        "bm25": BM25Retriever(chunks),
        "vector": VectorRetriever(chunks),
        "graph": GraphRetriever(chunks, load_graph()),
    }

    config = configs["best_graph_hybrid"]

    hybrid = HybridRetriever(
        retrievers,
        config["weights"],
        name="hybrid_graph",
    )

    rows = []

    for question in tqdm(
        questions,
        desc="Context compression",
    ):
        original = hybrid.search(question["query"], k=5)

        for budget in (None, *BUDGETS):
            results = [
                {
                    **result,
                    "text": (
                        compress_text(
                            question["query"],
                            result["text"],
                            budget,
                        )
                        if budget is not None
                        else result["text"]
                    ),
                }
                for result in original
            ]

            context = "\n\n".join(
                result["title"] + "\n" + result["text"]
                for result in results
            )

            metrics = retrieval_metrics(
                [r["doc_id"] for r in results],
                question["gold_doc_ids"],
                k=5,
            )

            rows.append({
                "query_id": question["query_id"],
                "question_type": question["question_type"],
                "budget": str(budget) if budget else "full",
                "context_tokens": count_tokens(context),
                "fact_coverage": fact_coverage(
                    question, results, url_to_id
                ),
                **(metrics or {
                    "recall": None,
                    "hit": None,
                    "mrr": None,
                    "all_evidence": None,
                }),
            })

    frame = pd.DataFrame(rows)

    summary = (
        frame.groupby("budget")[
            [
                "recall",
                "hit",
                "mrr",
                "all_evidence",
                "context_tokens",
                "fact_coverage",
            ]
        ]
        .mean()
        .reset_index()
    )

    full_tokens = summary.loc[
        summary["budget"] == "full",
        "context_tokens",
    ].iloc[0]

    summary["token_savings_pct"] = (
        100 * (1 - summary["context_tokens"] / full_tokens)
    )

    summary = summary.sort_values("context_tokens")

    output = Path("reports/results")
    output.mkdir(parents=True, exist_ok=True)

    frame.to_csv(
        output / "compression_details.csv",
        index=False,
    )

    summary.to_csv(
        output / "compression_summary.csv",
        index=False,
    )

    print("\nCONTEXT COMPRESSION RESULTS")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
