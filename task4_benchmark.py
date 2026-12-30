"""Task 4: measure local and hosted models on a fixed, reproducible 20-prompt set."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from open_models import ModelClient, ModelError, TraceWriter

PROMPTS = [
    ("What is 2 + 2?", ["4", "four"]),
    ("Name the planet known as the Red Planet.", ["mars"]),
    ("What gas do plants absorb from the atmosphere?", ["carbon dioxide"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("How many sides does a hexagon have?", ["six", "6"]),
    ("What is H2O commonly called?", ["water"]),
    ("Which ocean is the largest?", ["pacific"]),
    ("What is the opposite of hot?", ["cold"]),
    ("What language is primarily used to write CPython?", ["c"]),
    ("How many minutes are in one hour?", ["60", "sixty"]),
    ("What is the square root of 81?", ["9", "nine"]),
    ("Which star is closest to Earth?", ["sun"]),
    ("What is the process of liquid water becoming vapor called?", ["evaporation"]),
    ("What is 10 percent of 200?", ["20", "twenty"]),
    ("What is the largest mammal?", ["blue whale"]),
    ("What do bees produce from nectar?", ["honey"]),
    ("Which file format is commonly used for structured data with key-value pairs?", ["json"]),
    ("What is the freezing point of water in Celsius?", ["0", "zero"]),
    ("How many bytes are in a kilobyte in the decimal convention?", ["1000"]),
    ("What is the name of Earth's natural satellite?", ["moon"]),
]


def quality_score(answer: str, expected: list[str]) -> float:
    normalized = answer.casefold()
    return float(any(
        re.search(r"(?<!\w)" + re.escape(item.casefold()) + r"(?!\w)", normalized) is not None
        for item in expected
    ))


def _optional_rate(variable: str) -> float | None:
    value = os.getenv(variable, "").strip()
    return float(value) if value else None


def _cost(prompt_tokens: int, completion_tokens: int, input_rate: float | None, output_rate: float | None) -> float | None:
    if input_rate is None or output_rate is None:
        return None
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


def benchmark(
    local_client: ModelClient | None = None,
    hosted_client: ModelClient | None = None,
) -> dict[str, Any]:
    local = local_client or ModelClient(trace=TraceWriter("benchmark"))
    hosted = hosted_client or ModelClient(hosted=True, trace=TraceWriter("benchmark"))
    input_rate = _optional_rate("HOSTED_INPUT_USD_PER_1M")
    output_rate = _optional_rate("HOSTED_OUTPUT_USD_PER_1M")
    rows: list[dict[str, Any]] = []
    for index, (prompt, expected) in enumerate(PROMPTS, start=1):
        for provider, client in (("local", local), ("hosted", hosted)):
            try:
                reply = client.complete(
                    [{"role": "user", "content": prompt}],
                    task="benchmark",
                    max_tokens=64,
                )
                rows.append({
                    "prompt_id": index,
                    "provider": provider,
                    "latency_seconds": round(reply.duration_seconds, 6),
                    "completion_tokens": reply.completion_tokens,
                    "tokens_per_second": round(reply.tokens_per_second, 3),
                    "quality": quality_score(reply.content, expected),
                    "estimated_cost_usd": (
                        _cost(reply.prompt_tokens, reply.completion_tokens, input_rate, output_rate)
                        if provider == "hosted" else 0.0
                    ),
                    "status": "ok",
                })
            except ModelError as error:
                rows.append({
                    "prompt_id": index,
                    "provider": provider,
                    "status": "error",
                    "error_type": type(error).__name__,
                })
    report: dict[str, Any] = {"prompt_count": len(PROMPTS), "rows": rows, "summary": {}}
    for provider in ("local", "hosted"):
        successful = [row for row in rows if row["provider"] == provider and row["status"] == "ok"]
        report["summary"][provider] = {
            "successes": len(successful),
            "mean_latency_seconds": (
                round(sum(row["latency_seconds"] for row in successful) / len(successful), 6)
                if successful else None
            ),
            "mean_tokens_per_second": (
                round(sum(row["tokens_per_second"] for row in successful) / len(successful), 3)
                if successful else None
            ),
            "quality_rate": (
                round(sum(row["quality"] for row in successful) / len(successful), 3)
                if successful else None
            ),
            "estimated_cost_usd": (
                round(sum(row["estimated_cost_usd"] or 0 for row in successful), 8)
                if provider == "local" or (input_rate is not None and output_rate is not None)
                else None
            ),
        }
    return report


if __name__ == "__main__":
    result = benchmark()
    destination = Path("benchmark_results.json")
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved {len(result['rows'])} measurements to {destination}.")
