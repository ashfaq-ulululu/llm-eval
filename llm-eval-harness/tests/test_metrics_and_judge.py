"""Unit tests for retrieval metrics, answer metrics, and LLM-as-judge parsing."""

from types import SimpleNamespace

import pytest

from eval_harness.judge import LLMJudge, parse_judge_json
from eval_harness.metrics import (
    exact_match,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    rubric_score,
    token_f1,
)


def test_retrieval_metrics_hit_mrr_recall():
    retrieved = ["doc_x", "doc_a", "doc_y", "doc_b"]
    relevant = ["doc_a", "doc_b"]

    assert hit_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_at_k(retrieved, relevant, k=2) == 1.0
    assert hit_at_k(retrieved, relevant, k=5) == 1.0

    # First relevant doc is at rank 2 -> MRR = 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5

    assert recall_at_k(retrieved, relevant, k=2) == 0.5
    assert recall_at_k(retrieved, relevant, k=4) == 1.0


def test_retrieval_metrics_edge_cases():
    assert hit_at_k([], ["doc_a"], k=3) == 0.0
    assert hit_at_k(["doc_a"], [], k=3) == 0.0
    assert reciprocal_rank(["doc_x", "doc_y"], ["doc_a"]) == 0.0
    assert recall_at_k(["doc_a"], ["doc_a"], k=0) == 0.0


def test_answer_exact_match_and_token_f1():
    assert exact_match("The 30-day guarantee!", "30-day guarantee") == 1.0
    assert exact_match("15-day guarantee", "30-day guarantee") == 0.0
    assert token_f1("PostgreSQL uses pgvector HNSW index", "pgvector HNSW index") > 0.7
    assert token_f1("", "non-empty") == 0.0


def test_rubric_score_rewards_required_and_penalizes_forbidden():
    score_perfect = rubric_score(
        predicted="Enterprise SLA guarantees 99.95% uptime with 15-minute P1 response.",
        expected="99.95% uptime and 15-minute response",
        required_keywords=["99.95%", "15-minute"],
        forbidden_keywords=["24 hours"],
    )
    assert score_perfect == 1.0

    score_penalized = rubric_score(
        predicted="Enterprise SLA guarantees 99.95% uptime and 24 hours response.",
        expected="99.95% uptime and 15-minute response",
        required_keywords=["99.95%", "15-minute"],
        forbidden_keywords=["24 hours"],
    )
    assert score_penalized == 0.0


def test_parse_judge_json_handles_markdown_fences():
    raw = """```json
    {
      "correctness": 5,
      "faithfulness": 4,
      "completeness": 5,
      "rationale": "Accurate and well-grounded in retrieved context."
    }
    ```"""
    parsed = parse_judge_json(raw)
    assert parsed.correctness == 5
    assert parsed.faithfulness == 4
    assert parsed.completeness == 5
    assert parsed.overall == 4.67
    assert "grounded" in parsed.rationale


def test_llm_judge_with_mocked_openai_client():
    mock_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"correctness": 4, "faithfulness": 5, "completeness": 4, '
                        '"rationale": "Solid answer."}'
                    )
                )
            )
        ]
    )

    class MockCompletions:
        def create(self, **kwargs):
            return mock_response

    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions()))
    judge = LLMJudge(
        base_url="https://api.example.com/v1",
        api_key="fake",
        model="mock-judge",
        client=mock_client,
    )
    result = judge.score(
        question="What is the SLA?",
        expected_answer="99.95% uptime",
        predicted_answer="The SLA guarantees 99.95% monthly uptime.",
        retrieved_passages=["Enterprise SLA guarantees 99.95% monthly uptime."],
    )
    assert result.overall == 4.33
    assert result.faithfulness == 5


def test_parse_judge_json_rejects_invalid_output():
    with pytest.raises(ValueError, match="valid JSON"):
        parse_judge_json("I think this answer is pretty good.")
