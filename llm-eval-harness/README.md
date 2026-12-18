# LLM & RAG Evaluation Harness

[![CI](https://github.com/ashfaq-ulululu/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/ashfaq-ulululu/llm-eval-harness/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Typer CLI](https://img.shields.io/badge/CLI-Typer-009688.svg)
![pandas](https://img.shields.io/badge/Analytics-pandas%20%2B%20matplotlib-150458.svg)

A reproducible command-line evaluation harness that measures **retrieval quality** (`Hit@k`, `MRR`, `Recall@k`) and **answer quality** (`Exact Match`, `Token F1`, deterministic keyword `Rubric Score`, plus optional `LLM-as-Judge`) across offline baselines or live RAG APIs (such as the companion `rag-service`), outputting **Markdown reports**, **styled HTML reports**, **CSV/JSON artifacts**, and **matplotlib charts**.

> **Live Demo / Sample Report:** Open [`docs/sample_report/report.html`](docs/sample_report/report.html) or [`docs/sample_report/report.md`](docs/sample_report/report.md)  
> **2-Minute Walkthrough Video:** _Add your Loom / YouTube demo link here_

---

## Architecture

```mermaid
flowchart LR
    Data["Evaluation Dataset<br/>(JSON / CSV)"] --> CLI["Typer CLI<br/>(eval-harness)"]
    Corpus["Corpus JSON"] --> Runner
    CLI --> Runner{"Evaluation Runner"}
    Runner -->|offline| TFIDF["Offline TF-IDF +<br/>Extractive Baseline"]
    Runner -->|rag-api| RAG["Live FastAPI RAG Service<br/>(/api/v1/query & /retrieve)"]
    TFIDF --> Metrics["Deterministic Metrics<br/>(Hit@k, MRR, Recall@k,<br/>Exact Match, F1, Rubric)"]
    RAG --> Metrics
    Metrics --> Judge["Optional LLM-as-Judge<br/>(1-5 Rubric JSON)"]
    Judge --> Report["pandas + matplotlib<br/>(report.md, report.html,<br/>charts/*.png, results.csv)"]
    Metrics --> Report
```

---

## Sample Output Charts

Generated automatically by running `eval-harness run` on `data/sample_qa.json`:

![Metrics Overview](docs/sample_report/charts/metrics_overview.png)
![Category Breakdown](docs/sample_report/charts/category_breakdown.png)

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run immediately offline (no API keys required)
eval-harness run \
  --dataset data/sample_qa.json \
  --corpus data/sample_corpus.json \
  --mode offline \
  --output-dir reports/baseline

# 2. Evaluate the companion FastAPI RAG service (rag-service)
eval-harness run \
  --dataset data/sample_qa.json \
  --corpus data/sample_corpus.json \
  --mode rag-api \
  --api-url http://localhost:8000 \
  --ingest-corpus \
  --output-dir reports/rag_api

# 3. Enable optional LLM-as-judge grading (Groq / OpenRouter / Ollama / OpenAI)
cp .env.example .env
# Set JUDGE_API_KEY, JUDGE_BASE_URL, JUDGE_MODEL in .env
eval-harness run --dataset data/sample_qa.json --use-llm-judge --output-dir reports/with_judge

# 4. Compare two runs side-by-side (delta table + grouped bar chart)
eval-harness compare \
  reports/baseline/summary.json \
  reports/rag_api/summary.json \
  --output-dir reports/comparison
```

---

## Metrics Implemented

| Category | Metric | What It Measures |
| :--- | :--- | :--- |
| **Retrieval** | `Hit@1`, `Hit@3`, `Hit@5` | Whether at least one ground-truth relevant document appears in the top-*k* results |
| **Retrieval** | `MRR` | Mean Reciprocal Rank (`1 / rank` of the first relevant document) |
| **Retrieval** | `Recall@k` | Fraction of all relevant documents retrieved within top-*k* |
| **Answer** | `Exact Match` | Strict match after lowercasing, punctuation stripping, and article removal |
| **Answer** | `Token F1` | SQuAD-style precision/recall harmonic mean over normalized tokens |
| **Answer** | `Rubric Score` | Fraction of required factual keywords present minus penalty for forbidden/hallucinated keywords |
| **Answer (Opt.)** | `LLM-as-Judge` | Structured 1–5 grading across `correctness`, `faithfulness`, and `completeness` |
| **Performance** | `Avg / P95 Latency` | Per-query wall-clock latency distribution in milliseconds |

---

## Limitations of LLM-as-Judge & Evaluation

While `--use-llm-judge` helps evaluate paraphrased and open-ended answers that deterministic string matching misses, it has well-documented limitations:

1. **Verbosity Bias**: Judge models often prefer longer, more detailed responses even when concise answers are equally accurate.
2. **Self-Preference Bias**: Models tend to rate outputs from their own model family higher than equally good outputs from other models.
3. **Prompt & Rubric Sensitivity**: Small phrasing tweaks in the judge prompt can shift scores by 0.5–1.0 points.
4. **Non-Determinism & Cost**: Even at `temperature=0.0`, hosted inference endpoints can vary slightly across runs and incur API latency/cost.

**Best practice implemented here:** Always pair LLM-as-judge scores with deterministic retrieval metrics (`Hit@k`, `MRR`), deterministic rubric keyword checks, and periodic human spot-checks.

---

## Running Tests & Linting

```bash
ruff check eval_harness tests
pytest --cov=eval_harness --cov-report=term-missing
```
