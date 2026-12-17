import pytest

from graphrag_mlops.metrics import (
    aggregate_metrics,
    count_tokens,
    null_metrics,
    retrieval_metrics,
)


def test_perfect_retrieval():
    result = retrieval_metrics(["a", "b"], ["a", "b"])
    assert result["recall"] == 1.0
    assert result["hit"] == 1.0
    assert result["mrr"] == 1.0
    assert result["all_evidence"] == 1.0


def test_partial_retrieval():
    result = retrieval_metrics(
        ["x", "a", "y", "c", "z"],
        ["a", "b", "c"],
    )
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["hit"] == 1.0
    assert result["mrr"] == 0.5
    assert result["all_evidence"] == 0.0


def test_no_relevant_documents():
    result = retrieval_metrics(["x", "y"], ["a"])
    assert all(value == 0 for value in result.values())


def test_empty_retrieval():
    result = retrieval_metrics([], ["a"])
    assert result["recall"] == 0.0


def test_null_query():
    assert retrieval_metrics(["a"], []) is None


def test_duplicates():
    result = retrieval_metrics(["a", "a", "b"], ["a", "b"])
    assert result["recall"] == 1.0


def test_top_k():
    result = retrieval_metrics(["x", "a"], ["a"], k=1)
    assert result["hit"] == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], ["a"], k=0)


def test_aggregation():
    results = [
        retrieval_metrics(["a"], ["a"]),
        retrieval_metrics(["x"], ["a"]),
        None,
    ]
    assert aggregate_metrics(results)["recall"] == 0.5


def test_null_detection():
    result = null_metrics(
        [True, True, False, False],
        [True, False, True, False],
    )
    assert result["null_f1"] == 0.5
    assert result["accuracy"] == 0.5


def test_token_count():
    assert count_tokens("Hello world") > 0
    assert count_tokens("") == 0
