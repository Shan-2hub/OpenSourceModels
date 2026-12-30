"""Task 2: prompt for a JSON grammar, then strictly parse and validate the result."""

from __future__ import annotations

from typing import Any

from open_models import (
    InvalidModelOutput,
    ModelClient,
    TraceWriter,
    parse_json_object,
    quarantine,
    retry_message,
)

SYSTEM_PROMPT = (
    "Return exactly one JSON object matching this grammar, with no markdown or extra text: "
    '{"answer": string, "confidence": number between 0 and 1}. '
    "Do not include any other keys."
)


def _validate_json_output(raw: str) -> dict[str, Any]:
    result = parse_json_object(raw, required={"answer", "confidence"}, allowed={"answer", "confidence"})
    if not isinstance(result["answer"], str) or not result["answer"].strip():
        raise InvalidModelOutput("answer must be a non-empty string.")
    if isinstance(result["confidence"], bool) or not isinstance(result["confidence"], (int, float)):
        raise InvalidModelOutput("confidence must be a number.")
    if not 0 <= result["confidence"] <= 1:
        raise InvalidModelOutput("confidence must be between 0 and 1.")
    return result


def generate_json(prompt: str, client: ModelClient | None = None) -> dict[str, Any]:
    trace = client.trace if client else TraceWriter("json")
    model = client or ModelClient(trace=trace)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for step in range(1, 3):
        reply = model.complete(messages, task="json_generation")
        try:
            return _validate_json_output(reply.content)
        except InvalidModelOutput as error:
            quarantine(trace, "json_generation", str(error))
            if step == 2:
                trace.write({
                    "event": "step_limit",
                    "task_name": "json_generation",
                    "limit": 2,
                    "message": "JSON validation retry limit reached.",
                })
                raise
            messages = retry_message(messages, str(error))
    raise InvalidModelOutput("JSON generation exhausted its step limit.")


if __name__ == "__main__":
    print(generate_json("Explain local model quantisation in one sentence."))
