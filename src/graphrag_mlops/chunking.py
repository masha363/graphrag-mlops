from graphrag_mlops.metrics import ENCODING


def create_chunks(documents, chunk_size=256, overlap=48):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []
    step = chunk_size - overlap

    for doc in documents:
        body = doc["body"] or ""
        tokens = ENCODING.encode(
            body, disallowed_special=()
        )

        for idx, start in enumerate(range(0, len(tokens), step)):
            end = min(start + chunk_size, len(tokens))
            text = ENCODING.decode(tokens[start:end])

            chunks.append({
                "chunk_id": f"{doc['doc_id']}_c{idx:04d}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "text": text,
                "token_count": end - start,
            })

            if end == len(tokens):
                break

    return chunks
