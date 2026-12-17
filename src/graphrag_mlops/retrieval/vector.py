import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

ROOT = Path(__file__).resolve().parents[3]
INDEX_DIR = ROOT / "artifacts" / "indexes"


class VectorRetriever:
    name = "vector"

    def __init__(self, chunks):
        self.chunks = chunks

        device = (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        print(f"Embedding device: {device}")

        self.model = SentenceTransformer(
            MODEL_NAME,
            device=device,
        )

        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        fingerprint = hashlib.sha256(
            json.dumps(
                [MODEL_NAME, chunks],
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]

        cache_path = INDEX_DIR / f"vector_{fingerprint}.npy"

        if cache_path.exists():
            print("Loading cached embeddings")
            self.embeddings = np.load(cache_path)
        else:
            print("Building vector index")

            texts = [
                c["title"] + "\n" + c["text"]
                for c in chunks
            ]

            self.embeddings = self.model.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

            np.save(cache_path, self.embeddings)

        print("Index shape:", self.embeddings.shape)

    def search(self, query, k=5):
        query_vector = self.model.encode(
            QUERY_PREFIX + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        scores = self.embeddings @ query_vector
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
