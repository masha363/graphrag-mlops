from statistics import mean

import tiktoken

ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text, disallowed_special=()))


def retrieval_metrics(retrieved_ids, gold_ids, k=5):
    if k <= 0:
        raise ValueError("k must be positive")

    gold = set(gold_ids)

    if not gold:
        return None

    retrieved = list(dict.fromkeys(retrieved_ids))[:k]
    relevant = set(retrieved) & gold

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, doc_id in enumerate(retrieved, start=1)
            if doc_id in gold
        ),
        0.0,
    )

    return {
        "recall": len(relevant) / len(gold),
        "hit": float(bool(relevant)),
        "mrr": reciprocal_rank,
        "all_evidence": float(gold.issubset(retrieved)),
    }


def aggregate_metrics(results):
    valid = [result for result in results if result is not None]

    if not valid:
        return {}

    return {
        key: mean(result[key] for result in valid)
        for key in valid[0]
    }


def null_metrics(expected_null, predicted_null):
    if len(expected_null) != len(predicted_null):
        raise ValueError("Length mismatch")

    tp = sum(a and b for a, b in zip(expected_null, predicted_null))
    fp = sum(not a and b for a, b in zip(expected_null, predicted_null))
    fn = sum(a and not b for a, b in zip(expected_null, predicted_null))
    tn = sum(not a and not b for a, b in zip(expected_null, predicted_null))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "null_precision": precision,
        "null_recall": recall,
        "null_f1": f1,
        "accuracy": (tp + tn) / max(len(expected_null), 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
