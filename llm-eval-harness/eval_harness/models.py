"""Pydantic data models for evaluation datasets, outputs, and scores."""

from typing import Any

from pydantic import BaseModel, Field


class EvalExample(BaseModel):
    """Single evaluation question with ground-truth retrieval and answer expectations."""

    id: str
    question: str
    expected_answer: str
    relevant_doc_ids: list[str] = Field(default_factory=list)
    required_keywords: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    category: str = "general"


class CorpusDocument(BaseModel):
    """Document used by the offline retriever or seeded into a live RAG API."""

    doc_id: str
    filename: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SystemOutput(BaseModel):
    """Captured output from either the offline baseline or a live RAG API."""

    answer: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_passages: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None


class JudgeScore(BaseModel):
    """Structured rubric result from optional LLM-as-judge evaluation."""

    correctness: int = Field(..., ge=1, le=5)
    faithfulness: int = Field(..., ge=1, le=5)
    completeness: int = Field(..., ge=1, le=5)
    overall: float = Field(..., ge=1.0, le=5.0)
    rationale: str = ""


class ExampleEvaluation(BaseModel):
    """Scored evaluation record for a single dataset example."""

    id: str
    category: str
    question: str
    expected_answer: str
    predicted_answer: str
    relevant_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    recall_at_k: float
    exact_match: float
    token_f1: float
    rubric_score: float
    latency_ms: float
    judge_overall: float | None = None
    judge_correctness: int | None = None
    judge_faithfulness: int | None = None
    judge_completeness: int | None = None
    judge_rationale: str | None = None
    error: str | None = None
