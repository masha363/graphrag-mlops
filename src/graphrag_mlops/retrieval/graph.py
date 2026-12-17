import math
from collections import defaultdict

import spacy

from graphrag_mlops.knowledge_graph import normalize_entity
from graphrag_mlops.retrieval.bm25 import BM25Retriever, tokenize


STOP_ENTITIES = {
    "today", "yesterday", "tomorrow",
    "last week", "this week", "next week",
    "last year", "this year", "next year",
    "last month", "this month", "next month",
    "tonight", "now",
}


class GraphRetriever:
    name = "graph"

    def __init__(
        self,
        chunks,
        graph,
        expansion_weight=0.35,
        max_neighbors=20,
        hub_penalty=0.5,
    ):
        self.chunks = chunks
        self.graph = graph
        self.expansion_weight = expansion_weight
        self.max_neighbors = max_neighbors
        self.hub_penalty = hub_penalty

        self.nlp = spacy.load(
            "en_core_web_sm",
            disable=["parser", "lemmatizer"],
        )

        self.bm25 = BM25Retriever(chunks)

        self.entity_index = defaultdict(list)
        self.document_chunks = defaultdict(list)
        self.entity_documents = {}

        for node, data in graph.nodes(data=True):
            if not node.startswith("entity:"):
                continue

            normalized = data.get("normalized", "")

            if normalized in STOP_ENTITIES:
                continue

            self.entity_index[normalized].append(node)

            self.entity_documents[node] = [
                neighbor
                for neighbor in graph.neighbors(node)
                if graph[node][neighbor]["relation"] == "MENTIONS"
            ]

        for idx, chunk in enumerate(chunks):
            self.document_chunks[chunk["doc_id"]].append(idx)

    def specificity(self, node):
        degree = self.graph.degree(node)

        return 1.0 / (
            math.log2(degree + 2) ** self.hub_penalty
        )

    def extract_seeds(self, query):
        parsed = self.nlp(query)

        seeds = set()

        for entity in parsed.ents:
            normalized = normalize_entity(entity.text)
            seeds.update(
                self.entity_index.get(normalized, [])
            )

        words = tokenize(normalize_entity(query))

        for size in range(1, min(5, len(words)) + 1):
            for start in range(len(words) - size + 1):
                phrase = " ".join(
                    words[start:start + size]
                )

                if len(phrase) < 3:
                    continue

                seeds.update(
                    self.entity_index.get(phrase, [])
                )

        return sorted(seeds)

    def expand_entities(self, seeds):
        weights = defaultdict(float)

        for seed in seeds:
            seed_weight = self.specificity(seed)
            weights[seed] += seed_weight

            neighbors = []

            for neighbor in self.graph.neighbors(seed):
                if neighbor not in self.entity_documents:
                    continue

                edge = self.graph[seed][neighbor]

                if edge["relation"] != "CO_OCCURS":
                    continue

                score = (
                    math.log1p(edge["weight"])
                    * self.specificity(neighbor)
                )

                neighbors.append((neighbor, score))

            neighbors.sort(
                key=lambda item: (-item[1], item[0])
            )

            selected = neighbors[:self.max_neighbors]

            max_score = max(
                (score for _, score in selected),
                default=1.0,
            )

            for neighbor, score in selected:
                weights[neighbor] += (
                    self.expansion_weight
                    * seed_weight
                    * score / max_score
                )

        return weights

    def score_documents(self, entity_weights):
        scores = defaultdict(float)

        for entity, entity_weight in entity_weights.items():
            documents = self.entity_documents.get(entity, [])

            if not documents:
                continue

            idf = math.log(
                1 + len(self.document_chunks)
                / (1 + len(documents))
            )

            for doc_id in documents:
                edge = self.graph[entity][doc_id]

                scores[doc_id] += (
                    entity_weight
                    * idf
                    * math.log1p(edge["weight"])
                )

        return scores

    def search(self, query, k=5):
        if k <= 0:
            return []

        seeds = self.extract_seeds(query)
        entity_weights = self.expand_entities(seeds)
        scores = self.score_documents(entity_weights)

        if not scores:
            return []

        ranked = sorted(
            scores,
            key=lambda doc_id: (-scores[doc_id], doc_id),
        )

        chunk_scores = self.bm25.index.get_scores(
            tokenize(query)
        )

        results = []

        for doc_id in ranked[:k]:
            indices = self.document_chunks.get(doc_id, [])

            if not indices:
                continue

            best_idx = max(
                indices,
                key=lambda idx: chunk_scores[idx],
            )

            results.append({
                **self.chunks[best_idx],
                "score": float(scores[doc_id]),
                "matched_entities": [
                    self.graph.nodes[node]["label"]
                    for node in seeds
                    if self.graph.has_edge(doc_id, node)
                ],
            })

        return results
