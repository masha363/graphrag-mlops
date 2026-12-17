import json
from pathlib import Path
from time import perf_counter

from graphrag_mlops.dataset import load_processed
from graphrag_mlops.chunking import create_chunks
from graphrag_mlops.knowledge_graph import load_graph
from graphrag_mlops.metrics import count_tokens
from graphrag_mlops.compression import compress_text
from graphrag_mlops.null_detection import NullDetector
from graphrag_mlops.llm import LLMClient

from graphrag_mlops.retrieval.bm25 import BM25Retriever
from graphrag_mlops.retrieval.vector import VectorRetriever
from graphrag_mlops.retrieval.graph import GraphRetriever
from graphrag_mlops.retrieval.hybrid import reciprocal_rank_fusion


ROOT = Path(__file__).resolve().parents[2]

METHODS = (
    "vector",
    "bm25",
    "graph",
    "hybrid_rag",
    "hybrid_graph",
    "optimized_graphrag",
)


class GraphRAGPipeline:
    def __init__(self):
        self.documents = load_processed("documents")
        self.documents_by_id = {
            doc["doc_id"]: doc
            for doc in self.documents
        }
        self.chunks = create_chunks(self.documents)
        self.graph = load_graph()

        self.retrievers = {
            "vector": VectorRetriever(self.chunks),
            "bm25": BM25Retriever(self.chunks),
            "graph": GraphRetriever(
                self.chunks, self.graph
            ),
        }

        self.hybrid_config = json.loads(
            (ROOT / "configs/best_hybrid.json").read_text()
        )

        self.null_config = json.loads(
            (ROOT / "configs/null_detection.json").read_text()
        )

        self.detector = NullDetector(
            self.null_config["selected_threshold"]
        )

        self.budget = self.null_config["compression_budget"]
        self.llm = None

    def retrieve(
        self,
        query,
        method="optimized_graphrag",
        k=5,
    ):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")

        if not query.strip():
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        started = perf_counter()

        rankings = {}
        rejected = False
        confidence = None

        if method in self.retrievers:
            results = self.retrievers[method].search(
                query, k=k
            )

            if method == "vector" and results:
                confidence = float(results[0]["score"])

        else:
            rankings["vector"] = (
                self.retrievers["vector"].search(
                    query, k=max(50, k)
                )
            )

            if rankings["vector"]:
                confidence = float(
                    rankings["vector"][0]["score"]
                )

            rejected = (
                method == "optimized_graphrag"
                and self.detector.is_null(rankings["vector"])
            )

            if rejected:
                results = []

            else:
                config_name = (
                    "best_no_graph_hybrid"
                    if method == "hybrid_rag"
                    else "best_graph_hybrid"
                )

                weights = self.hybrid_config[
                    config_name
                ]["weights"]

                for name, weight in weights.items():
                    if weight > 0 and name not in rankings:
                        rankings[name] = (
                            self.retrievers[name].search(
                                query, k=max(50, k)
                            )
                        )

                results = reciprocal_rank_fusion(
                    rankings, weights
                )[:k]

                if method == "optimized_graphrag":
                    results = [
                        {
                            **result,
                            "original_text": result["text"],
                            "text": compress_text(
                                query,
                                result["text"],
                                self.budget,
                            ),
                        }
                        for result in results
                    ]

        results = [
            {
                **result,
                "source": self.documents_by_id[
                    result["doc_id"]
                ].get("source", ""),
                "published_at": self.documents_by_id[
                    result["doc_id"]
                ].get("published_at", ""),
                "url": self.documents_by_id[
                    result["doc_id"]
                ].get("url", ""),
            }
            for result in results
        ]

        context = "\n\n".join(
            r["title"] + "\n" + r["text"]
            for r in results
        )

        return {
            "query": query,
            "method": method,
            "results": results,
            "rejected": rejected,
            "confidence": confidence,
            "context_tokens": count_tokens(context),
            "retrieval_ms": (
                perf_counter() - started
            ) * 1000,
        }

    def answer(
        self,
        query,
        method="optimized_graphrag",
        k=5,
    ):
        started = perf_counter()

        output = self.retrieve(query, method, k)

        if not output["results"]:
            generated = {
                "answer": "Insufficient evidence.",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

        else:
            if self.llm is None:
                self.llm = LLMClient()

            generated = self.llm.generate(
                query, output["results"]
            )

        return {
            **output,
            **generated,
            "total_ms": (
                perf_counter() - started
            ) * 1000,
        }
