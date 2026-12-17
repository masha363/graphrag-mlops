from graphrag_mlops.dataset import load_processed
from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.metrics import retrieval_metrics
from graphrag_mlops.retrieval.bm25 import BM25Retriever
from graphrag_mlops.retrieval.vector import VectorRetriever


def main():
    documents = load_processed("documents")
    questions = load_processed("validation")

    chunks = create_chunks(documents)

    print("Documents:", len(documents))
    print("Chunks:", len(chunks))

    question = next(
        q for q in questions
        if q["question_type"] == "inference_query"
    )

    print("\nQUERY:", question["query"])
    print("GOLD:", question["gold_doc_ids"])

    retrievers = [
        BM25Retriever(chunks),
        VectorRetriever(chunks),
    ]

    for retriever in retrievers:
        print("\n" + "=" * 60)
        print("METHOD:", retriever.name)

        results = retriever.search(question["query"], k=5)

        for rank, result in enumerate(results, 1):
            print(
                rank,
                result["doc_id"],
                round(result["score"], 4),
                result["title"],
            )

        metrics = retrieval_metrics(
            [r["doc_id"] for r in results],
            question["gold_doc_ids"],
            k=5,
        )

        print("METRICS:", metrics)


if __name__ == "__main__":
    main()
