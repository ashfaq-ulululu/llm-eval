"""End-to-end tests for dataset loaders, offline runner, report/chart generation, and CLI."""

import json
from pathlib import Path

from typer.testing import CliRunner

from eval_harness.cli import app
from eval_harness.dataset import load_corpus, load_dataset
from eval_harness.runners import OfflineTfidfRunner

cli_runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_json_and_csv_datasets():
    json_examples = load_dataset(REPO_ROOT / "data" / "sample_qa.json")
    csv_examples = load_dataset(REPO_ROOT / "data" / "sample_qa.csv")

    assert len(json_examples) == 12
    assert len(csv_examples) == 4
    assert csv_examples[0].relevant_doc_ids == ["doc_sla"]
    assert "99.95%" in csv_examples[0].required_keywords


def test_offline_tfidf_runner_retrieves_relevant_docs():
    corpus = load_corpus(REPO_ROOT / "data" / "sample_corpus.json")
    examples = load_dataset(REPO_ROOT / "data" / "sample_qa.json")
    runner = OfflineTfidfRunner(corpus=corpus)

    out = runner.evaluate_example(examples[0], top_k=3)
    assert out.retrieved_doc_ids[0] == "doc_sla"
    assert "99.95%" in out.answer


def test_cli_run_and_compare_end_to_end(tmp_path: Path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    comp_dir = tmp_path / "comparison"

    res_a = cli_runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(REPO_ROOT / "data" / "sample_qa.json"),
            "--corpus",
            str(REPO_ROOT / "data" / "sample_corpus.json"),
            "--mode",
            "offline",
            "--run-name",
            "baseline-k3",
            "--top-k",
            "3",
            "--output-dir",
            str(out_a),
            "--format",
            "both",
        ],
    )
    assert res_a.exit_code == 0, res_a.output
    assert (out_a / "report.md").exists()
    assert (out_a / "report.html").exists()
    assert (out_a / "results.csv").exists()
    assert (out_a / "summary.json").exists()
    assert (out_a / "charts" / "metrics_overview.png").exists()
    assert (out_a / "charts" / "category_breakdown.png").exists()
    assert (out_a / "charts" / "latency_distribution.png").exists()

    summary = json.loads((out_a / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_examples"] == 12
    assert summary["metrics"]["hit_at_3"] >= 0.8
    assert summary["metrics"]["mrr"] >= 0.7

    # Also test CSV dataset input on run B
    res_b = cli_runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(REPO_ROOT / "data" / "sample_qa.csv"),
            "--corpus",
            str(REPO_ROOT / "data" / "sample_corpus.json"),
            "--mode",
            "offline",
            "--run-name",
            "csv-k5",
            "--top-k",
            "5",
            "--output-dir",
            str(out_b),
        ],
    )
    assert res_b.exit_code == 0, res_b.output

    # Compare the two runs
    res_cmp = cli_runner.invoke(
        app,
        [
            "compare",
            str(out_a / "summary.json"),
            str(out_b / "summary.json"),
            "--output-dir",
            str(comp_dir),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert (comp_dir / "comparison.md").exists()
    assert (comp_dir / "comparison.png").exists()
