import argparse
from pathlib import Path
from time import perf_counter

from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.dataset import load_processed
from graphrag_mlops.evaluation import (
    evaluate_retriever,
    summarize,
    summarize_by_type,
)
from graphrag_mlops.knowledge_graph import load_graph
from graphrag_mlops.retrieval.graph import GraphRetriever


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    args = parser.parse_args()

    documents = load_processed("documents")
    questions = load_processed(args.split)
    chunks = create_chunks(documents)

    graph = load_graph()

    started = perf_counter()
    retriever = GraphRetriever(chunks, graph)

    print("Graph nodes:", graph.number_of_nodes())
    print("Graph edges:", graph.number_of_edges())
    print("Questions:", len(questions))

    print(
        "Initialization time:",
        round(perf_counter() - started, 2),
        "seconds",
    )

    results = evaluate_retriever(
        retriever,
        questions,
    )

    summary = summarize(results)
    by_type = summarize_by_type(results)

    output = Path("reports/results")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / f"graph_{args.split}.csv",
        index=False,
    )

    summary.to_csv(
        output / f"graph_{args.split}_summary.csv",
        index=False,
    )

    by_type.to_csv(
        output / f"graph_{args.split}_by_type.csv",
        index=False,
    )

    print("\nOVERALL RESULTS")
    print(summary.round(4).to_string(index=False))

    print("\nRESULTS BY QUESTION TYPE (k=5)")
    print(
        by_type[by_type["k"] == 5]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
