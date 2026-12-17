from collections import defaultdict


def reciprocal_rank_fusion(
    rankings,
    weights,
    rrf_constant=20,
):
    scores = defaultdict(float)
    candidates = {}

    for method, results in rankings.items():
        weight = weights.get(method, 0.0)

        if weight <= 0:
            continue

        seen = set()

        for rank, result in enumerate(results, 1):
            doc_id = result["doc_id"]

            if doc_id in seen:
                continue

            seen.add(doc_id)

            scores[doc_id] += (
                weight / (rrf_constant + rank)
            )

            candidates.setdefault(doc_id, []).append({
                "method": method,
                "rank": rank,
                "result": result,
            })

    ranked = sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], doc_id),
    )

    output = []

    for doc_id in ranked:
        sources = candidates[doc_id]

        best = min(
            sources,
            key=lambda item: (
                (rrf_constant + item["rank"])
                / weights[item["method"]]
            ),
        )

        output.append({
            **best["result"],
            "score": scores[doc_id],
            "retrieval_sources": [
                item["method"] for item in sources
            ],
            "source_ranks": {
                item["method"]: item["rank"]
                for item in sources
            },
        })

    return output


class HybridRetriever:
    def __init__(
        self,
        retrievers,
        weights,
        name="hybrid",
        candidate_k=50,
        rrf_constant=20,
    ):
        self.retrievers = retrievers
        self.weights = weights
        self.name = name
        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant

    def search(self, query, k=5):
        if k <= 0:
            return []

        rankings = {
            method: retriever.search(
                query,
                k=max(k, self.candidate_k),
            )
            for method, retriever in self.retrievers.items()
            if self.weights.get(method, 0) > 0
        }

        return reciprocal_rank_fusion(
            rankings,
            self.weights,
            self.rrf_constant,
        )[:k]
