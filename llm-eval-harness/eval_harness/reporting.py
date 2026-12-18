"""Aggregation with pandas, matplotlib charts, and Markdown / HTML report generation."""

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless rendering for CLI & CI environments
import matplotlib.pyplot as plt
import pandas as pd

from eval_harness.judge import JUDGE_LIMITATIONS_NOTE
from eval_harness.models import ExampleEvaluation


def evaluations_to_dataframe(results: list[ExampleEvaluation]) -> pd.DataFrame:
    """Convert scored evaluation items into a tidy pandas DataFrame."""
    rows = [item.model_dump() for item in results]
    return pd.DataFrame(rows)


def compute_summary(
    df: pd.DataFrame,
    run_name: str,
    dataset_name: str,
    top_k: int,
    used_llm_judge: bool,
) -> dict[str, Any]:
    """Compute aggregate metrics and per-category breakdown."""
    if df.empty:
        return {
            "run_name": run_name,
            "dataset": dataset_name,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "num_examples": 0,
            "top_k": top_k,
            "used_llm_judge": used_llm_judge,
            "metrics": {},
            "by_category": {},
        }

    metrics: dict[str, float] = {
        "hit_at_1": round(float(df["hit_at_1"].mean()), 4),
        "hit_at_3": round(float(df["hit_at_3"].mean()), 4),
        "hit_at_5": round(float(df["hit_at_5"].mean()), 4),
        "mrr": round(float(df["mrr"].mean()), 4),
        "recall_at_k": round(float(df["recall_at_k"].mean()), 4),
        "exact_match": round(float(df["exact_match"].mean()), 4),
        "token_f1": round(float(df["token_f1"].mean()), 4),
        "rubric_score": round(float(df["rubric_score"].mean()), 4),
        "avg_latency_ms": round(float(df["latency_ms"].mean()), 2),
        "p95_latency_ms": round(float(df["latency_ms"].quantile(0.95)), 2),
    }

    if used_llm_judge and "judge_overall" in df.columns and df["judge_overall"].notna().any():
        metrics["judge_overall_5"] = round(float(df["judge_overall"].dropna().mean()), 2)
        metrics["judge_correctness_5"] = round(float(df["judge_correctness"].dropna().mean()), 2)
        metrics["judge_faithfulness_5"] = round(float(df["judge_faithfulness"].dropna().mean()), 2)
        metrics["judge_completeness_5"] = round(float(df["judge_completeness"].dropna().mean()), 2)

    by_category: dict[str, dict[str, float]] = {}
    for cat, group in df.groupby("category"):
        by_category[str(cat)] = {
            "count": int(len(group)),
            "hit_at_3": round(float(group["hit_at_3"].mean()), 4),
            "mrr": round(float(group["mrr"].mean()), 4),
            "token_f1": round(float(group["token_f1"].mean()), 4),
            "rubric_score": round(float(group["rubric_score"].mean()), 4),
        }

    return {
        "run_name": run_name,
        "dataset": dataset_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "num_examples": int(len(df)),
        "top_k": top_k,
        "used_llm_judge": used_llm_judge,
        "metrics": metrics,
        "by_category": by_category,
    }


def generate_charts(
    df: pd.DataFrame,
    summary: dict[str, Any],
    charts_dir: Path,
) -> dict[str, Path]:
    """Generate publication-quality matplotlib charts and return their file paths."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    metrics = summary.get("metrics", {})
    if df.empty or not metrics:
        return generated

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Core metrics overview bar chart
    overview_keys = [
        ("Hit@1", metrics.get("hit_at_1", 0.0)),
        ("Hit@3", metrics.get("hit_at_3", 0.0)),
        ("Hit@5", metrics.get("hit_at_5", 0.0)),
        ("MRR", metrics.get("mrr", 0.0)),
        ("Token F1", metrics.get("token_f1", 0.0)),
        ("Rubric", metrics.get("rubric_score", 0.0)),
        ("Exact Match", metrics.get("exact_match", 0.0)),
    ]
    labels = [k for k, _ in overview_keys]
    values = [v for _, v in overview_keys]
    colors = ["#2563eb", "#3b82f6", "#60a5fa", "#0d9488", "#8b5cf6", "#10b981", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    bars = ax.bar(labels, values, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title(f"Evaluation Metrics Overview — {summary['run_name']}", fontweight="bold")
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    fig.tight_layout()
    overview_path = charts_dir / "metrics_overview.png"
    fig.savefig(overview_path)
    plt.close(fig)
    generated["overview"] = overview_path

    # 2. Category breakdown grouped bar chart
    by_cat = summary.get("by_category", {})
    if by_cat:
        categories = list(by_cat.keys())
        mrr_vals = [by_cat[c]["mrr"] for c in categories]
        rubric_vals = [by_cat[c]["rubric_score"] for c in categories]
        f1_vals = [by_cat[c]["token_f1"] for c in categories]

        x = range(len(categories))
        width = 0.25
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
        ax.bar([i - width for i in x], mrr_vals, width=width, label="MRR", color="#0d9488")
        ax.bar(x, rubric_vals, width=width, label="Rubric Score", color="#10b981")
        ax.bar([i + width for i in x], f1_vals, width=width, label="Token F1", color="#8b5cf6")
        ax.set_xticks(list(x))
        ax.set_xticklabels(categories, rotation=15, ha="right")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score (0.0 – 1.0)")
        ax.set_title("Performance by Question Category", fontweight="bold")
        ax.legend(frameon=True)
        fig.tight_layout()
        cat_path = charts_dir / "category_breakdown.png"
        fig.savefig(cat_path)
        plt.close(fig)
        generated["category"] = cat_path

    # 3. Latency distribution histogram
    fig, ax = plt.subplots(figsize=(8, 4.0), dpi=150)
    ax.hist(
        df["latency_ms"],
        bins=min(12, max(4, len(df))),
        color="#2563eb",
        alpha=0.85,
        edgecolor="white",
    )
    ax.axvline(
        metrics["avg_latency_ms"],
        color="#ef4444",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean: {metrics['avg_latency_ms']:.1f} ms",
    )
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("Per-Query Latency Distribution", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    latency_path = charts_dir / "latency_distribution.png"
    fig.savefig(latency_path)
    plt.close(fig)
    generated["latency"] = latency_path

    return generated


def render_markdown_report(
    df: pd.DataFrame,
    summary: dict[str, Any],
    charts: dict[str, Path],
    output_dir: Path,
) -> str:
    """Build a GitHub-flavored Markdown report with summary tables and embedded charts."""
    m = summary["metrics"]
    lines = [
        f"# LLM & RAG Evaluation Report — `{summary['run_name']}`",
        "",
        f"- **Dataset:** `{summary['dataset']}` ({summary['num_examples']} examples)",
        f"- **Top-K:** `{summary['top_k']}`",
        f"- **LLM-as-Judge:** `{'Enabled' if summary['used_llm_judge'] else 'Disabled'}`",
        f"- **Generated (UTC):** `{summary['timestamp_utc']}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Hit@1 | {m.get('hit_at_1', 0.0):.4f} |",
        f"| Hit@3 | {m.get('hit_at_3', 0.0):.4f} |",
        f"| Hit@5 | {m.get('hit_at_5', 0.0):.4f} |",
        f"| MRR (Mean Reciprocal Rank) | {m.get('mrr', 0.0):.4f} |",
        f"| Recall@{summary['top_k']} | {m.get('recall_at_k', 0.0):.4f} |",
        f"| Rubric Score | {m.get('rubric_score', 0.0):.4f} |",
        f"| Token F1 | {m.get('token_f1', 0.0):.4f} |",
        f"| Exact Match | {m.get('exact_match', 0.0):.4f} |",
        f"| Avg Latency (ms) | {m.get('avg_latency_ms', 0.0):.2f} |",
        f"| P95 Latency (ms) | {m.get('p95_latency_ms', 0.0):.2f} |",
    ]

    if "judge_overall_5" in m:
        lines.extend(
            [
                f"| LLM Judge Overall (1–5) | {m['judge_overall_5']:.2f} |",
                f"| LLM Judge Correctness (1–5) | {m['judge_correctness_5']:.2f} |",
                f"| LLM Judge Faithfulness (1–5) | {m['judge_faithfulness_5']:.2f} |",
                f"| LLM Judge Completeness (1–5) | {m['judge_completeness_5']:.2f} |",
            ]
        )

    if charts:
        lines.extend(["", "## Charts", ""])
        for title, key in [
            ("Metrics Overview", "overview"),
            ("Category Breakdown", "category"),
            ("Latency Distribution", "latency"),
        ]:
            if key in charts:
                rel = charts[key].relative_to(output_dir).as_posix()
                lines.append(f"### {title}")
                lines.append(f"![{title}]({rel})")
                lines.append("")

    if summary.get("by_category"):
        lines.extend(
            [
                "## Category Breakdown",
                "",
                "| Category | Count | Hit@3 | MRR | Token F1 | Rubric Score |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cat, stats in summary["by_category"].items():
            lines.append(
                f"| {cat} | {stats['count']} | {stats['hit_at_3']:.2f} | "
                f"{stats['mrr']:.2f} | {stats['token_f1']:.2f} | {stats['rubric_score']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Per-Question Results",
            "",
            "| ID | Category | Question | Hit@3 | MRR | Rubric | Token F1 | Latency (ms) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in df.iterrows():
        q_short = str(row["question"]).replace("|", "\\|")
        lines.append(
            f"| `{row['id']}` | {row['category']} | {q_short} | "
            f"{row['hit_at_3']:.2f} | {row['mrr']:.2f} | {row['rubric_score']:.2f} | "
            f"{row['token_f1']:.2f} | {row['latency_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Methodological Note",
            "",
            f"> {JUDGE_LIMITATIONS_NOTE}",
            "",
        ]
    )
    return "\n".join(lines)


def render_html_report(
    df: pd.DataFrame,
    summary: dict[str, Any],
    charts: dict[str, Path],
    output_dir: Path,
) -> str:
    """Build a self-contained styled HTML report with metric cards, charts, and results table."""
    m = summary["metrics"]
    kpi_items = [
        ("Hit@1", f"{m.get('hit_at_1', 0.0):.2%}"),
        ("Hit@3", f"{m.get('hit_at_3', 0.0):.2%}"),
        ("MRR", f"{m.get('mrr', 0.0):.3f}"),
        ("Rubric Score", f"{m.get('rubric_score', 0.0):.2%}"),
        ("Token F1", f"{m.get('token_f1', 0.0):.3f}"),
        ("Avg Latency", f"{m.get('avg_latency_ms', 0.0):.1f} ms"),
    ]
    if "judge_overall_5" in m:
        kpi_items.append(("LLM Judge", f"{m['judge_overall_5']:.2f} / 5"))

    cards_html = "\n".join(
        f'<div class="card"><div class="card-label">{html.escape(k)}</div>'
        f'<div class="card-val">{html.escape(v)}</div></div>'
        for k, v in kpi_items
    )

    chart_blocks = []
    for key in ("overview", "category", "latency"):
        if key in charts:
            rel = charts[key].relative_to(output_dir).as_posix()
            chart_blocks.append(
                f'<div class="chart"><img src="{html.escape(rel)}" alt="{key}"/></div>'
            )

    table_rows = []
    for _, row in df.iterrows():
        table_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(row['id']))}</code></td>"
            f"<td>{html.escape(str(row['category']))}</td>"
            f"<td>{html.escape(str(row['question']))}</td>"
            f"<td>{html.escape(str(row['predicted_answer'])[:140])}</td>"
            f"<td>{row['hit_at_3']:.2f}</td>"
            f"<td>{row['mrr']:.2f}</td>"
            f"<td>{row['rubric_score']:.2f}</td>"
            f"<td>{row['token_f1']:.2f}</td>"
            f"<td>{row['latency_ms']:.1f}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Evaluation Report — {html.escape(summary['run_name'])}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0; padding: 32px; background: #f8fafc; color: #0f172a;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{ color: #475569; margin-bottom: 24px; font-size: 14px; }}
  .cards {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 14px; margin-bottom: 28px;
  }}
  .card {{
    background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .card-label {{
    font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b;
  }}
  .card-val {{ font-size: 24px; font-weight: 700; margin-top: 6px; color: #0f172a; }}
  .charts {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 18px; margin-bottom: 28px;
  }}
  .chart {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; }}
  .chart img {{ width: 100%; height: auto; display: block; }}
  table {{
    width: 100%; border-collapse: collapse; background: #fff;
    border-radius: 10px; overflow: hidden; border: 1px solid #e2e8f0; font-size: 13px;
  }}
  th, td {{
    padding: 10px 12px; border-bottom: 1px solid #e2e8f0;
    text-align: left; vertical-align: top;
  }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .note {{
    margin-top: 24px; background: #eff6ff; border-left: 4px solid #2563eb;
    padding: 14px 16px; border-radius: 6px; font-size: 13px; color: #1e3a8a;
  }}
</style>
</head>
<body>
<div class="container">
  <h1>LLM &amp; RAG Evaluation Report — {html.escape(summary['run_name'])}</h1>
  <div class="meta">
    Dataset: <strong>{html.escape(summary['dataset'])}</strong> •
    Examples: <strong>{summary['num_examples']}</strong> •
    Top-K: <strong>{summary['top_k']}</strong> •
    Generated: {html.escape(summary['timestamp_utc'])}
  </div>
  <div class="cards">{cards_html}</div>
  <div class="charts">{"".join(chart_blocks)}</div>
  <h2>Per-Question Breakdown</h2>
  <table>
    <thead>
      <tr>
        <th>ID</th><th>Category</th><th>Question</th>
        <th>Predicted Answer (snippet)</th><th>Hit@3</th>
        <th>MRR</th><th>Rubric</th><th>F1</th><th>Latency (ms)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_rows)}
    </tbody>
  </table>
  <div class="note">{html.escape(JUDGE_LIMITATIONS_NOTE)}</div>
</div>
</body>
</html>
"""


def write_report_bundle(
    results: list[ExampleEvaluation],
    run_name: str,
    dataset_name: str,
    top_k: int,
    used_llm_judge: bool,
    output_dir: Path,
    report_format: str = "both",
) -> dict[str, Any]:
    """Persist summary.json, results.csv, charts, and Markdown/HTML reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = evaluations_to_dataframe(results)
    summary = compute_summary(
        df=df,
        run_name=run_name,
        dataset_name=dataset_name,
        top_k=top_k,
        used_llm_judge=used_llm_judge,
    )

    df.to_csv(output_dir / "results.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    charts = generate_charts(df=df, summary=summary, charts_dir=output_dir / "charts")

    if report_format in ("markdown", "both"):
        md = render_markdown_report(df=df, summary=summary, charts=charts, output_dir=output_dir)
        (output_dir / "report.md").write_text(md, encoding="utf-8")

    if report_format in ("html", "both"):
        html_doc = render_html_report(df=df, summary=summary, charts=charts, output_dir=output_dir)
        (output_dir / "report.html").write_text(html_doc, encoding="utf-8")

    return summary


def compare_summaries(
    summary_a: dict[str, Any],
    summary_b: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Generate a side-by-side comparison Markdown report and grouped bar chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    name_a = summary_a.get("run_name", "Run A")
    name_b = summary_b.get("run_name", "Run B")
    ma = summary_a.get("metrics", {})
    mb = summary_b.get("metrics", {})

    compare_keys = [
        "hit_at_1",
        "hit_at_3",
        "hit_at_5",
        "mrr",
        "token_f1",
        "rubric_score",
        "exact_match",
    ]

    # Plot grouped bar comparison
    plt.style.use("seaborn-v0_8-whitegrid")
    x = range(len(compare_keys))
    width = 0.36
    vals_a = [float(ma.get(k, 0.0)) for k in compare_keys]
    vals_b = [float(mb.get(k, 0.0)) for k in compare_keys]

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
    ax.bar([i - width / 2 for i in x], vals_a, width=width, label=name_a, color="#64748b")
    ax.bar([i + width / 2 for i in x], vals_b, width=width, label=name_b, color="#2563eb")
    ax.set_xticks(list(x))
    ax.set_xticklabels(compare_keys, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title(f"Experiment Comparison: {name_a} vs {name_b}", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    chart_path = output_dir / "comparison.png"
    fig.savefig(chart_path)
    plt.close(fig)

    lines = [
        f"# Experiment Comparison: `{name_a}` vs `{name_b}`",
        "",
        f"| Metric | `{name_a}` | `{name_b}` | Delta (B - A) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for key in compare_keys:
        va = float(ma.get(key, 0.0))
        vb = float(mb.get(key, 0.0))
        delta = vb - va
        sign = "+" if delta >= 0 else ""
        lines.append(f"| `{key}` | {va:.4f} | {vb:.4f} | {sign}{delta:.4f} |")

    lines.extend(["", "![Comparison Chart](comparison.png)", ""])
    md_path = output_dir / "comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
