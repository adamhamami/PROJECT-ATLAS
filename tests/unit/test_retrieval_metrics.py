import pytest

from atlas.evaluation.retrieval_metrics import evaluate_retrieval


def test_retrieval_metrics_compute_hit_mrr_precision_recall_and_ndcg():
    result = evaluate_retrieval(
        {"Q1": ["a", "b"], "Q2": ["z"], "Q3": []},
        {"Q1": ["x", "b", "a"], "Q2": ["z"], "Q3": ["x"]},
        k=3,
    )
    assert result.query_count == 3
    assert result.answerable_count == 2
    assert result.hit_at_k == 1.0
    assert result.mrr_at_k == pytest.approx((0.5 + 1.0) / 2)
    assert result.recall_at_k == 1.0
    assert result.precision_at_k == pytest.approx((2 / 3 + 1 / 3) / 2)
    assert result.ndcg_at_k > 0
    assert result.per_query[2].answerable is False


def test_retrieval_metrics_reject_query_mismatch():
    with pytest.raises(ValueError, match="Query ID mismatch"):
        evaluate_retrieval({"Q1": ["a"]}, {}, k=7)


def test_retrieval_metrics_reject_non_positive_k():
    with pytest.raises(ValueError, match="positive"):
        evaluate_retrieval({"Q1": ["a"]}, {"Q1": ["a"]}, k=0)
