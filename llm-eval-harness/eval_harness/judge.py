"""Optional LLM-as-judge evaluator with an explicit rubric and documented limitations."""

import json
import re
from typing import Any

from openai import OpenAI

from eval_harness.models import JudgeScore

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial evaluation judge for RAG answers.
Score the candidate answer on a 1-5 integer scale across three criteria:
1. correctness (1-5): Does the candidate match the factual content of the expected answer?
2. faithfulness (1-5): Is the candidate supported by the retrieved context without fabrication?
3. completeness (1-5): Does the candidate cover the key facts needed to fully answer the question?

Return ONLY valid JSON matching this schema:
{
  "correctness": <int 1..5>,
  "faithfulness": <int 1..5>,
  "completeness": <int 1..5>,
  "rationale": "<one concise sentence explaining the scores>"
}"""

JUDGE_LIMITATIONS_NOTE = (
    "Note on LLM-as-Judge Limitations: Automated LLM grading is useful for rapid iteration on "
    "open-ended answers, but suffers from known biases including verbosity bias (favoring longer "
    "answers), self-preference bias (favoring outputs from the same model family), sensitivity to "
    "rubric wording, and run-to-run non-determinism. Always pair LLM-as-judge scores with "
    "deterministic retrieval metrics (Hit@k, MRR), exact/rubric checks, and periodic human audits."
)


class LLMJudge:
    """Evaluates generated answers using an OpenAI-compatible chat model and structured rubric."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        client: Any | None = None,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key or self.api_key == "your_api_key_here":
                raise RuntimeError(
                    "JUDGE_API_KEY is not configured. Set JUDGE_API_KEY in .env "
                    "or omit --use-llm-judge."
                )
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_seconds,
            )
        return self._client

    def score(
        self,
        question: str,
        expected_answer: str,
        predicted_answer: str,
        retrieved_passages: list[str],
    ) -> JudgeScore:
        context_block = "\n---\n".join(retrieved_passages[:5]) if retrieved_passages else "(none)"
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Expected Reference Answer:\n{expected_answer}\n\n"
            f"Retrieved Context:\n{context_block}\n\n"
            f"Candidate Answer:\n{predicted_answer}\n"
        )

        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=256,
        )
        raw_content = (response.choices[0].message.content or "").strip()
        return parse_judge_json(raw_content)


def parse_judge_json(raw_text: str) -> JudgeScore:
    """Extract and validate a JudgeScore JSON object from LLM output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Judge response did not contain a valid JSON object: {raw_text!r}")

    data = json.loads(cleaned[start : end + 1])
    correctness = int(data["correctness"])
    faithfulness = int(data["faithfulness"])
    completeness = int(data["completeness"])
    overall = round((correctness + faithfulness + completeness) / 3.0, 2)
    rationale = str(data.get("rationale", "")).strip()

    return JudgeScore(
        correctness=correctness,
        faithfulness=faithfulness,
        completeness=completeness,
        overall=overall,
        rationale=rationale,
    )
