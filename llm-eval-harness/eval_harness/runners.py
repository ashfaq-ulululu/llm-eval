"""Evaluation runners: offline TF-IDF baseline and live RAG API adapter."""

import math
import re
import time
from collections import Counter
from typing import Protocol

import httpx

from eval_harness.models import CorpusDocument, EvalExample, SystemOutput


class EvaluationRunner(Protocol):
    """Protocol implemented by any retrieval/RAG backend under evaluation."""

    name: str

    def evaluate_example(self, example: EvalExample, top_k: int = 5) -> SystemOutput: ...


class OfflineTfidfRunner:
    """Self-contained TF-IDF cosine retriever + extractive sentence answerer.

    Allows running the complete evaluation pipeline and generating reports/charts
    with zero API keys or running external services.
    """

    TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(self, corpus: list[CorpusDocument], name: str = "offline-tfidf-baseline"):
        self.name = name
        self.corpus = corpus
        self._doc_tokens: dict[str, list[str]] = {}
        self._idf: dict[str, float] = {}
        self._doc_vectors: dict[str, dict[str, float]] = {}
        self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        return self.TOKEN_RE.findall(text.lower())

    def _build_index(self) -> None:
        num_docs = max(len(self.corpus), 1)
        doc_freq: Counter[str] = Counter()

        for doc in self.corpus:
            tokens = self._tokenize(f"{doc.filename} {doc.content}")
            self._doc_tokens[doc.doc_id] = tokens
            for tok in set(tokens):
                doc_freq[tok] += 1

        for tok, df in doc_freq.items():
            self._idf[tok] = math.log((1 + num_docs) / (1 + df)) + 1.0

        for doc in self.corpus:
            self._doc_vectors[doc.doc_id] = self._tfidf_vector(self._doc_tokens[doc.doc_id])

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {tok: (cnt / len(tokens)) * self._idf.get(tok, 1.0) for tok, cnt in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {tok: val / norm for tok, val in vec.items()}
        return vec

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
        return sum(val * larger.get(tok, 0.0) for tok, val in smaller.items())

    def _extract_best_sentences(
        self,
        query_tokens: set[str],
        passage: str,
        max_sentences: int = 2,
    ) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage.strip()) if s.strip()]
        if not sentences:
            return passage.strip()

        scored = []
        for idx, sent in enumerate(sentences):
            sent_tokens = set(self._tokenize(sent))
            overlap = len(query_tokens & sent_tokens)
            scored.append((overlap, -idx, sent))
        scored.sort(reverse=True)
        top = [s for _, _, s in scored[:max_sentences]]
        return " ".join(top)

    def evaluate_example(self, example: EvalExample, top_k: int = 5) -> SystemOutput:
        start = time.perf_counter()
        q_tokens = self._tokenize(example.question)
        q_vec = self._tfidf_vector(q_tokens)

        ranked: list[tuple[float, CorpusDocument]] = []
        for doc in self.corpus:
            score = self._cosine(q_vec, self._doc_vectors[doc.doc_id])
            ranked.append((score, doc))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        top_docs = [doc for score, doc in ranked[:top_k] if score > 0.0]

        if not top_docs:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            return SystemOutput(
                answer="No relevant passages found in the corpus.",
                retrieved_doc_ids=[],
                retrieved_passages=[],
                latency_ms=elapsed,
            )

        answer = self._extract_best_sentences(set(q_tokens), top_docs[0].content, max_sentences=2)
        elapsed = round((time.perf_counter() - start) * 1000.0, 2)

        return SystemOutput(
            answer=answer,
            retrieved_doc_ids=[d.doc_id for d in top_docs],
            retrieved_passages=[d.content for d in top_docs],
            latency_ms=elapsed,
        )


class RagApiRunner:
    """Evaluates a live `rag-service` FastAPI deployment over HTTP."""

    def __init__(
        self,
        api_url: str,
        timeout_seconds: float = 45.0,
        retrieval_only: bool = False,
        name: str = "rag-service-api",
    ):
        self.api_url = api_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.retrieval_only = retrieval_only
        self.name = name

    def seed_corpus(self, corpus: list[CorpusDocument]) -> int:
        """Ingest corpus documents into the RAG API with doc_id preserved in metadata."""
        ingested = 0
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for doc in corpus:
                resp = client.post(
                    f"{self.api_url}/api/v1/documents/ingest",
                    json={
                        "filename": doc.filename,
                        "content": doc.content,
                        "metadata": {**doc.metadata, "doc_id": doc.doc_id},
                    },
                )
                resp.raise_for_status()
                ingested += 1
        return ingested

    @staticmethod
    def _extract_doc_ids(sources: list[dict]) -> list[str]:
        seen: list[str] = []
        for src in sources:
            meta = src.get("metadata") or {}
            doc_id = meta.get("doc_id") or src.get("filename") or src.get("document_id")
            if doc_id and doc_id not in seen:
                seen.append(str(doc_id))
        return seen

    def evaluate_example(self, example: EvalExample, top_k: int = 5) -> SystemOutput:
        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                if self.retrieval_only:
                    resp = client.post(
                        f"{self.api_url}/api/v1/retrieve",
                        json={"query": example.question, "top_k": top_k},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    sources = data.get("results", [])
                    answer = sources[0]["content"] if sources else ""
                else:
                    resp = client.post(
                        f"{self.api_url}/api/v1/query",
                        json={"question": example.question, "top_k": top_k},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    sources = data.get("sources", [])
                    answer = data.get("answer", "")
        except Exception as exc:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            return SystemOutput(
                answer="",
                retrieved_doc_ids=[],
                retrieved_passages=[],
                latency_ms=elapsed,
                error=str(exc),
            )

        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        return SystemOutput(
            answer=answer,
            retrieved_doc_ids=self._extract_doc_ids(sources),
            retrieved_passages=[s.get("content", "") for s in sources],
            latency_ms=elapsed,
        )
