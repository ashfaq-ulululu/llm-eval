"""Typer command-line interface for running and comparing LLM/RAG evaluations."""

import json
import os
from pathlib import Path

import typer
from dotenv import load_dotenv

from eval_harness.dataset import load_corpus, load_dataset
from eval_harness.judge import LLMJudge
from eval_harness.metrics import (
    exact_match,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    rubric_score,
    token_f1,
)
from eval_harness.models import EvalExample, ExampleEvaluation
from eval_harness.reporting import compare_summaries, write_report_bundle
from eval_harness.runners import EvaluationRunner, OfflineTfidfRunner, RagApiRunner

app = typer.Typer(
    name="eval-harness",
    help=(
        "Evaluate retrieval (Hit@k, MRR) and LLM answer quality with Markdown/HTML reports "
        "and charts."
    ),
    no_args_is_help=True,
)


def evaluate_dataset(
    examples: list[EvalExample],
    runner: EvaluationRunner,
    top_k: int = 5,
    judge: LLMJudge | None = None,
) -> list[ExampleEvaluation]:
    """Run an evaluation runner over all examples and compute all metrics."""
    results: list[ExampleEvaluation] = []
    for ex in examples:
        out = runner.evaluate_example(ex, top_k=top_k)

        judge_overall = None
        judge_correctness = None
        judge_faithfulness = None
        judge_completeness = None
        judge_rationale = None

        if judge is not None and not out.error and out.answer:
            j_score = judge.score(
                question=ex.question,
                expected_answer=ex.expected_answer,
                predicted_answer=out.answer,
                retrieved_passages=out.retrieved_passages,
            )
            judge_overall = j_score.overall
            judge_correctness = j_score.correctness
            judge_faithfulness = j_score.faithfulness
            judge_completeness = j_score.completeness
            judge_rationale = j_score.rationale

        results.append(
            ExampleEvaluation(
                id=ex.id,
                category=ex.category,
                question=ex.question,
                expected_answer=ex.expected_answer,
                predicted_answer=out.answer,
                relevant_doc_ids=ex.relevant_doc_ids,
                retrieved_doc_ids=out.retrieved_doc_ids,
                hit_at_1=hit_at_k(out.retrieved_doc_ids, ex.relevant_doc_ids, k=1),
                hit_at_3=hit_at_k(out.retrieved_doc_ids, ex.relevant_doc_ids, k=3),
                hit_at_5=hit_at_k(out.retrieved_doc_ids, ex.relevant_doc_ids, k=5),
                mrr=reciprocal_rank(out.retrieved_doc_ids, ex.relevant_doc_ids),
                recall_at_k=recall_at_k(out.retrieved_doc_ids, ex.relevant_doc_ids, k=top_k),
                exact_match=exact_match(out.answer, ex.expected_answer),
                token_f1=token_f1(out.answer, ex.expected_answer),
                rubric_score=rubric_score(
                    predicted=out.answer,
                    expected=ex.expected_answer,
                    required_keywords=ex.required_keywords,
                    forbidden_keywords=ex.forbidden_keywords,
                ),
                latency_ms=out.latency_ms,
                judge_overall=judge_overall,
                judge_correctness=judge_correctness,
                judge_faithfulness=judge_faithfulness,
                judge_completeness=judge_completeness,
                judge_rationale=judge_rationale,
                error=out.error,
            )
        )
    return results


@app.command()
def run(
    dataset: Path = typer.Option(
        Path("data/sample_qa.json"),
        "--dataset",
        "-d",
        help="Path to JSON or CSV evaluation dataset.",
    ),
    corpus: Path = typer.Option(
        Path("data/sample_corpus.json"),
        "--corpus",
        "-c",
        help="Path to corpus JSON (required for offline mode or --ingest-corpus).",
    ),
    mode: str = typer.Option(
        "offline",
        "--mode",
        "-m",
        help=(
            "Evaluation target: 'offline' (local TF-IDF baseline) or "
            "'rag-api' (live FastAPI RAG service)."
        ),
    ),
    api_url: str = typer.Option(
        "http://localhost:8000",
        "--api-url",
        help="Base URL of the rag-service API when --mode=rag-api.",
    ),
    ingest_corpus: bool = typer.Option(
        False,
        "--ingest-corpus",
        help="When --mode=rag-api, seed the corpus into the RAG API before evaluating.",
    ),
    retrieval_only: bool = typer.Option(
        False,
        "--retrieval-only",
        help="When --mode=rag-api, call /api/v1/retrieve instead of /api/v1/query.",
    ),
    top_k: int = typer.Option(5, "--top-k", min=1, max=25, help="Number of chunks to retrieve."),
    use_llm_judge: bool = typer.Option(
        False,
        "--use-llm-judge",
        help="Enable optional LLM-as-judge rubric scoring (requires JUDGE_API_KEY).",
    ),
    run_name: str = typer.Option(
        "",
        "--run-name",
        help="Custom label for this evaluation run.",
    ),
    output_dir: Path = typer.Option(
        Path("reports/latest"),
        "--output-dir",
        "-o",
        help="Directory where reports, CSV, JSON, and charts will be written.",
    ),
    report_format: str = typer.Option(
        "both",
        "--format",
        help="Output report format: 'markdown', 'html', or 'both'.",
    ),
) -> None:
    """Run an evaluation suite and produce Markdown/HTML reports and matplotlib charts."""
    load_dotenv()
    examples = load_dataset(dataset)

    mode_norm = mode.lower().strip()
    runner: EvaluationRunner
    if mode_norm == "offline":
        docs = load_corpus(corpus)
        runner = OfflineTfidfRunner(corpus=docs, name=run_name or "offline-tfidf-baseline")
    elif mode_norm == "rag-api":
        api_runner = RagApiRunner(
            api_url=os.getenv("RAG_API_URL", api_url),
            retrieval_only=retrieval_only,
            name=run_name or "rag-service-api",
        )
        if ingest_corpus:
            docs = load_corpus(corpus)
            count = api_runner.seed_corpus(docs)
            typer.echo(f"Ingested {count} corpus documents into {api_runner.api_url}.")
        runner = api_runner
    else:
        raise typer.BadParameter("mode must be 'offline' or 'rag-api'.")

    judge: LLMJudge | None = None
    if use_llm_judge:
        judge = LLMJudge(
            base_url=os.getenv("JUDGE_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=os.getenv("JUDGE_API_KEY", ""),
            model=os.getenv("JUDGE_MODEL", "llama-3.1-8b-instant"),
        )

    typer.echo(f"Evaluating {len(examples)} questions with '{runner.name}' (top_k={top_k})...")
    results = evaluate_dataset(examples=examples, runner=runner, top_k=top_k, judge=judge)

    summary = write_report_bundle(
        results=results,
        run_name=runner.name,
        dataset_name=dataset.name,
        top_k=top_k,
        used_llm_judge=use_llm_judge,
        output_dir=output_dir,
        report_format=report_format,
    )

    m = summary["metrics"]
    typer.echo("\n=== Evaluation Summary ===")
    typer.echo(
        f"Hit@1: {m['hit_at_1']:.3f} | Hit@3: {m['hit_at_3']:.3f} | Hit@5: {m['hit_at_5']:.3f} | "
        f"MRR: {m['mrr']:.3f}"
    )
    typer.echo(
        f"Rubric: {m['rubric_score']:.3f} | Token F1: {m['token_f1']:.3f} | "
        f"Exact Match: {m['exact_match']:.3f} | Avg Latency: {m['avg_latency_ms']:.1f} ms"
    )
    typer.echo(f"\nReport bundle written to: {output_dir.resolve()}")


@app.command()
def compare(
    run_a: Path = typer.Argument(..., help="Path to baseline summary.json."),
    run_b: Path = typer.Argument(..., help="Path to candidate summary.json."),
    output_dir: Path = typer.Option(
        Path("reports/comparison"),
        "--output-dir",
        "-o",
        help="Directory for comparison Markdown report and chart.",
    ),
) -> None:
    """Compare two evaluation runs (summary.json files) side-by-side."""
    summary_a = json.loads(run_a.read_text(encoding="utf-8"))
    summary_b = json.loads(run_b.read_text(encoding="utf-8"))
    report_path = compare_summaries(summary_a=summary_a, summary_b=summary_b, output_dir=output_dir)
    typer.echo(f"Comparison report written to: {report_path.resolve()}")


if __name__ == "__main__":
    app()
