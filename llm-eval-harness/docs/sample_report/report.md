# LLM & RAG Evaluation Report — `offline-tfidf-baseline`

- **Dataset:** `sample_qa.json` (12 examples)
- **Top-K:** `5`
- **LLM-as-Judge:** `Disabled`
- **Generated (UTC):** `2026-12-18T14:04:04.163423+00:00`

## Summary Metrics

| Metric | Value |
| :--- | :---: |
| Hit@1 | 0.9167 |
| Hit@3 | 1.0000 |
| Hit@5 | 1.0000 |
| MRR (Mean Reciprocal Rank) | 0.9444 |
| Recall@5 | 1.0000 |
| Rubric Score | 0.8750 |
| Token F1 | 0.4896 |
| Exact Match | 0.0000 |
| Avg Latency (ms) | 0.04 |
| P95 Latency (ms) | 0.06 |

## Charts

### Metrics Overview
![Metrics Overview](charts/metrics_overview.png)

### Category Breakdown
![Category Breakdown](charts/category_breakdown.png)

### Latency Distribution
![Latency Distribution](charts/latency_distribution.png)

## Category Breakdown

| Category | Count | Hit@3 | MRR | Token F1 | Rubric Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| architecture | 3 | 1.00 | 0.78 | 0.32 | 0.67 |
| billing | 3 | 1.00 | 1.00 | 0.55 | 1.00 |
| operations | 3 | 1.00 | 1.00 | 0.54 | 1.00 |
| security | 3 | 1.00 | 1.00 | 0.55 | 0.83 |

## Per-Question Results

| ID | Category | Question | Hit@3 | MRR | Rubric | Token F1 | Latency (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `q01` | operations | What monthly uptime does the enterprise SLA guarantee and what is the P1 response time? | 1.00 | 1.00 | 1.00 | 0.56 | 0.1 |
| `q02` | billing | How long is the money-back guarantee for annual subscriptions? | 1.00 | 1.00 | 1.00 | 0.51 | 0.0 |
| `q03` | architecture | Which embedding model and vector index type are used in PostgreSQL? | 1.00 | 1.00 | 1.00 | 0.36 | 0.0 |
| `q04` | architecture | What chunk size and overlap are used when splitting ingested documents? | 1.00 | 0.33 | 0.00 | 0.09 | 0.0 |
| `q05` | security | How are user passwords hashed and how long do JWT access tokens last? | 1.00 | 1.00 | 0.50 | 0.61 | 0.0 |
| `q06` | operations | What HTTP status code is returned when a workspace exceeds its API rate limit? | 1.00 | 1.00 | 1.00 | 0.52 | 0.0 |
| `q07` | operations | What are the RPO and RTO targets for disaster recovery? | 1.00 | 1.00 | 1.00 | 0.53 | 0.0 |
| `q08` | architecture | Which OpenAI-compatible LLM providers are supported for generation? | 1.00 | 1.00 | 1.00 | 0.50 | 0.0 |
| `q09` | security | Are uploaded customer documents used to train foundation models, and what happens on delete? | 1.00 | 1.00 | 1.00 | 0.52 | 0.0 |
| `q10` | billing | How much does the Pro plan cost and how many documents does it support? | 1.00 | 1.00 | 1.00 | 0.62 | 0.0 |
| `q11` | billing | What payment terms apply to enterprise invoices? | 1.00 | 1.00 | 1.00 | 0.53 | 0.0 |
| `q12` | security | Which transport encryption protocol protects API network traffic? | 1.00 | 1.00 | 1.00 | 0.51 | 0.0 |

## Methodological Note

> Note on LLM-as-Judge Limitations: Automated LLM grading is useful for rapid iteration on open-ended answers, but suffers from known biases including verbosity bias (favoring longer answers), self-preference bias (favoring outputs from the same model family), sensitivity to rubric wording, and run-to-run non-determinism. Always pair LLM-as-judge scores with deterministic retrieval metrics (Hit@k, MRR), exact/rubric checks, and periodic human audits.
