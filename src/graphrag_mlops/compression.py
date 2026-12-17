import re
from collections import Counter

from graphrag_mlops.metrics import count_tokens
from graphrag_mlops.retrieval.bm25 import tokenize


STOP_WORDS = {
    "the", "a", "an", "is", "was", "were",
    "of", "to", "in", "on", "and", "or",
    "for", "by", "with", "that", "this",
    "which", "what", "who", "how", "has",
    "have", "had", "be", "been", "as",
    "at", "from", "it", "its", "their",
}


def compress_text(query, text, budget=96):
    if count_tokens(text) <= budget:
        return text

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+|\n+", text
        )
        if sentence.strip()
    ]

    query_words = set(tokenize(query)) - STOP_WORDS

    ranked = []

    for idx, sentence in enumerate(sentences):
        words = Counter(tokenize(sentence))

        overlap = sum(
            min(words[word], 2)
            for word in query_words
        )

        length = max(count_tokens(sentence), 1)

        score = overlap / length ** 0.5

        ranked.append((idx, score))

    ranked.sort(key=lambda item: (-item[1], item[0]))

    selected = []

    for idx, score in ranked:
        candidate = sorted(selected + [idx])

        context = " ".join(
            sentences[i] for i in candidate
        )

        if count_tokens(context) <= budget:
            selected = candidate

    if selected:
        return " ".join(
            sentences[i] for i in selected
        )

    # Fallback for unusually long sentences.
    best = sentences[ranked[0][0]] if ranked else text
    words = best.split()

    while words and count_tokens(" ".join(words)) > budget:
        words.pop()

    return " ".join(words)


class CompressedRetriever:
    def __init__(self, retriever, budget=96):
        self.retriever = retriever
        self.budget = budget
        self.name = f"{retriever.name}_compressed_{budget}"

    def search(self, query, k=5):
        results = self.retriever.search(query, k=k)

        return [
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
