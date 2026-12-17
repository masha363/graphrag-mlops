import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.dataset import load_processed
from graphrag_mlops.evaluation import (
    evaluate_retriever,
    summarize,
    summarize_by_type,
)
from graphrag_mlops.retrieval.bm25 import BM25Retriever
from graphrag_mlops.retrieval.vector import VectorRetriever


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

    output = Path("reports/results")
    output.mkdir(parents=True, exist_ok=True)

    print("Split:", args.split)
    print("Documents:", len(documents))
    print("Questions:", len(questions))
    print("Chunks:", len(chunks))

    frames = []

    for retriever_class in [
        BM25Retriever,
        VectorRetriever,
    ]:
        started = perf_counter()
        retriever = retriever_class(chunks)

        print(
            "Initialization time:",
            round(perf_counter() - started, 2),
            "seconds",
        )

        frame = evaluate_retriever(
            retriever,
            questions,
        )

        frames.append(frame)

        frame.to_csv(
            output / f"{retriever.name}_{args.split}.csv",
            index=False,
        )

        del retriever

    results = pd.concat(frames, ignore_index=True)

    summary = summarize(results)
    by_type = summarize_by_type(results)

    summary.to_csv(
        output / f"baselines_{args.split}_summary.csv",
        index=False,
    )

    by_type.to_csv(
        output / f"baselines_{args.split}_by_type.csv",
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
