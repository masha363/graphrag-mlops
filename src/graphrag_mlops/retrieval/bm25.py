import re

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks):
        self.chunks = chunks

        corpus = [
            tokenize(c["title"] + " " + c["text"])
            for c in chunks
        ]

        self.index = BM25Okapi(corpus)

    def search(self, query, k=5):
        scores = self.index.get_scores(tokenize(query))
        indices = np.argsort(-scores, kind="stable")

        results = []
        seen = set()

        for idx in indices:
            chunk = self.chunks[int(idx)]

            if chunk["doc_id"] in seen:
                continue

            seen.add(chunk["doc_id"])

            results.append({
                **chunk,
                "score": float(scores[idx]),
            })

            if len(results) >= k:
                break

        return results
